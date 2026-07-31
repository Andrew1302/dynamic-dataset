"""Random graph factories for benchmark tasks.

Each task has its own size preset: the maze and map disguises have very
different visual budgets, and a legible maze tolerates more nodes than a
legible map.

**Lattice invariant.** Graphs produced by :func:`directed_connectivity_graph`
are always subgraphs of a 2D lattice — every node carries
``G.nodes[n]["lattice"] = (lr, lc)`` and every edge joins lattice-adjacent
positions. This is what lets the maze disguise render faithfully by
construction: each graph edge becomes a straight corridor between two block
centres, with no routing search that could silently drop an edge.
"""

from __future__ import annotations

import collections
import math

import networkx as nx
import numpy as np
from scipy.spatial import Delaunay, Voronoi

_CONNECTIVITY_LATTICE: dict[str, tuple[int, int]] = {
    "easy": (3, 3),
    "medium": (4, 4),
    "hard": (5, 5),
}

_CONNECTIVITY_FILL: dict[str, tuple[float, float]] = {
    "easy": (0.7, 0.9),
    "medium": (0.55, 0.8),
    "hard": (0.5, 0.75),
}

# Fraction of non-spanning-tree lattice edges kept (0 = tree, 1 = full lattice).
_CONNECTIVITY_EXTRA_EDGES: tuple[float, float] = (0.25, 0.6)

_COLORING_SIZES: dict[str, tuple[int, int]] = {
    "easy": (5, 7),
    "medium": (8, 10),
    "hard": (11, 14),
}

_SHORTEST_PATH_SIZES: dict[str, tuple[int, int]] = {
    "easy": (3, 5),
    "medium": (6, 8),
    "hard": (9, 12),
}
_SHORTEST_PATH_P = 0.18
_SHORTEST_PATH_WEIGHT = (1, 10)
_SHORTEST_PATH_MAX_ATTEMPTS = 200


_NBRS = ((-1, 0), (1, 0), (0, -1), (0, 1))


def _lattice_for_node_count(node_count: int) -> tuple[int, int]:
    """Square-ish lattice sized with headroom, since blob growth picks from a
    connected subset and may miss ``node_count`` exactly in a tight lattice."""
    side = max(2, int(math.ceil(math.sqrt(max(node_count, 1) * 1.8))))
    return side, side


def directed_connectivity_graph(
    rng: np.random.Generator,
    difficulty: str,
    node_count: int | None = None,
) -> tuple[nx.DiGraph, int, int]:
    """Return ``(D, entrance, exit)`` for the directed connectivity task.

    A connected lattice blob is grown, sparsified, and randomly oriented.
    Endpoints are chosen so the answer is balanced 50/50 between reachable and
    unreachable under directed reachability — no two-blob hack needed.
    """
    H, W = _CONNECTIVITY_LATTICE[difficulty]
    fill_lo, fill_hi = _CONNECTIVITY_FILL[difficulty]
    if node_count is not None:
        H, W = _lattice_for_node_count(node_count)
    want_yes = bool(rng.integers(0, 2))
    allowed = [(r, c) for r in range(H) for c in range(W)]

    D: nx.DiGraph | None = None
    for _ in range(32):
        if node_count is not None:
            n_target = max(3, min(node_count, H * W))
        else:
            fill = float(rng.uniform(fill_lo, fill_hi))
            n_target = max(3, min(int(round(H * W * fill)), H * W))
        blob = _grow_lattice_blob(rng, allowed, n_target)
        U = _sparsify_lattice(_lattice_subgraph(blob), rng)
        D = _orient_edges(U, rng)
        pick = _pick_directed_endpoints(D, rng, want_yes)
        if pick is not None:
            return D, pick[0], pick[1]

    # Fallback: with a connected blob of size ≥ 3 a graph almost always has
    # at least one directed pair on each side, but flipping want_yes lets
    # us return the last sample without retrying graph generation again.
    assert D is not None
    pick = _pick_directed_endpoints(D, rng, not want_yes)
    assert pick is not None
    return D, pick[0], pick[1]


def _orient_edges(U: nx.Graph, rng: np.random.Generator) -> nx.DiGraph:
    """One random direction per undirected edge. Carries node attrs over."""
    D = nx.DiGraph()
    for n, data in U.nodes(data=True):
        D.add_node(n, **data)
    for u, v in U.edges():
        if int(rng.integers(0, 2)):
            D.add_edge(u, v)
        else:
            D.add_edge(v, u)
    return D


def _pick_directed_endpoints(
    D: nx.DiGraph, rng: np.random.Generator, want_yes: bool
) -> tuple[int, int] | None:
    """Pick a balanced (entrance, exit) pair, excluding adjacent pairs so the
    puzzle isn't trivialised by the two sitting one room apart.

    Walks every ``u`` before giving up, so ``None`` means no valid pair exists
    for this polarity rather than bad luck. Candidates are filtered by
    iterating ``nodes`` rather than the descendants set, keeping the pick
    independent of Python's set iteration order.
    """
    nodes = list(D.nodes())
    order = rng.permutation(len(nodes))
    for i in order:
        u = nodes[int(i)]
        reach = nx.descendants(D, u)
        if want_yes:
            cand = [n for n in nodes if n in reach]
        else:
            cand = [n for n in nodes if n != u and n not in reach]
        cand = [n for n in cand if not (D.has_edge(u, n) or D.has_edge(n, u))]
        if cand:
            v = cand[int(rng.integers(0, len(cand)))]
            return int(u), int(v)
    return None


def _grow_lattice_blob(
    rng: np.random.Generator,
    allowed: list[tuple[int, int]],
    n_target: int,
) -> list[tuple[int, int]]:
    """Grow a connected blob of ``n_target`` cells inside ``allowed`` — a BFS
    flood from a random seed, picking frontier cells uniformly at random so
    the shape comes out organic rather than rectangular."""
    allowed_set = set(allowed)
    start = allowed[int(rng.integers(0, len(allowed)))]
    selected: set[tuple[int, int]] = {start}
    frontier: list[tuple[int, int]] = []
    for dr, dc in _NBRS:
        nb = (start[0] + dr, start[1] + dc)
        if nb in allowed_set and nb not in selected:
            frontier.append(nb)

    while len(selected) < n_target and frontier:
        idx = int(rng.integers(0, len(frontier)))
        pick = frontier.pop(idx)
        if pick in selected:
            continue
        selected.add(pick)
        for dr, dc in _NBRS:
            nb = (pick[0] + dr, pick[1] + dc)
            if nb in allowed_set and nb not in selected:
                frontier.append(nb)
    return list(selected)


def _lattice_subgraph(positions: list[tuple[int, int]]) -> nx.Graph:
    """Build a graph whose edges are all lattice-adjacent pairs in ``positions``."""
    G = nx.Graph()
    pos_to_id: dict[tuple[int, int], int] = {}
    for i, pos in enumerate(positions):
        G.add_node(i, lattice=pos)
        pos_to_id[pos] = i
    for (r, c), node_id in pos_to_id.items():
        for dr, dc in ((1, 0), (0, 1)):
            nb = (r + dr, c + dc)
            if nb in pos_to_id:
                G.add_edge(node_id, pos_to_id[nb])
    return G


def _sparsify_lattice(G_full: nx.Graph, rng: np.random.Generator) -> nx.Graph:
    """Keep a random spanning tree per component plus a fraction of extras —
    preserves component structure (the Yes/No invariant) while breaking the
    perfectly-rectangular grid look in the direct rendering."""
    extra_lo, extra_hi = _CONNECTIVITY_EXTRA_EDGES
    extra_keep = float(rng.uniform(extra_lo, extra_hi))

    result = nx.Graph()
    for n, data in G_full.nodes(data=True):
        result.add_node(n, **data)

    for comp in nx.connected_components(G_full):
        sub = G_full.subgraph(comp)
        tree_edges, extra_edges = _random_spanning_tree(sub, rng)
        result.add_edges_from(tree_edges)
        n_keep = int(round(len(extra_edges) * extra_keep))
        idx = rng.permutation(len(extra_edges))
        for i in idx[:n_keep]:
            result.add_edge(*extra_edges[int(i)])
    return result


def _random_spanning_tree(
    G: nx.Graph, rng: np.random.Generator
) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """Kruskal with random edge weights. Returns (tree_edges, non_tree_edges)."""
    all_edges = list(G.edges())
    order = rng.permutation(len(all_edges))
    parent = {n: n for n in G.nodes()}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    tree: list[tuple[int, int]] = []
    extras: list[tuple[int, int]] = []
    for i in order:
        u, v = all_edges[int(i)]
        pu, pv = find(u), find(v)
        if pu == pv:
            extras.append((u, v))
        else:
            parent[pu] = pv
            tree.append((u, v))
    return tree, extras


def shortest_path_graph(
    rng: np.random.Generator,
    difficulty: str,
    node_count: int | None = None,
) -> nx.DiGraph:
    """Return a weighted DAG for the shortest-path task.

    Edges only run i→j with i<j, so acyclicity is automatic. Vertex 0 is the
    unique source and n-1 the unique sink, forced by an orphan-fix step rather
    than rejection sampling — the accept rate of the pure ER recipe collapses
    at n ≥ 15. At least two distinct simple s→t paths keeps the task
    non-trivial. Endpoints land in ``G.graph["source"]`` / ``["sink"]``.
    """
    lo, hi = _SHORTEST_PATH_SIZES[difficulty]
    if node_count is not None:
        if node_count < 3:
            raise ValueError(
                f"shortest_path_graph: node_count must be ≥ 3, got {node_count}"
            )
        lo = hi = node_count
    w_lo, w_hi = _SHORTEST_PATH_WEIGHT

    for _ in range(_SHORTEST_PATH_MAX_ATTEMPTS):
        n = int(rng.integers(lo, hi + 1))
        edge_set: set[tuple[int, int]] = set()

        for i in range(n):
            for j in range(i + 1, n):
                if rng.random() < _SHORTEST_PATH_P:
                    edge_set.add((i, j))

        # Force vertex 0 to be the only source.
        for v in range(1, n):
            if not any((u, v) in edge_set for u in range(v)):
                edge_set.add((int(rng.integers(0, v)), v))

        # Force vertex n-1 to be the only sink.
        for v in range(n - 1):
            if not any((v, w) in edge_set for w in range(v + 1, n)):
                edge_set.add((v, int(rng.integers(v + 1, n))))

        G = nx.DiGraph()
        G.add_nodes_from(range(n))
        for u, v in edge_set:
            G.add_edge(u, v, weight=int(rng.integers(w_lo, w_hi + 1)))

        s, t = 0, n - 1

        # By construction; assert as a tripwire.
        if any(G.in_degree(v) == 0 for v in range(1, n)):
            continue
        if any(G.out_degree(v) == 0 for v in range(n - 1)):
            continue

        try:
            nx.shortest_path_length(G, s, t, weight="weight")
        except nx.NetworkXNoPath:
            continue

        paths = nx.all_simple_paths(G, s, t)
        if next(paths, None) is None or next(paths, None) is None:
            continue

        G.graph["source"] = s
        G.graph["sink"] = t
        return G

    raise RuntimeError(
        f"shortest_path_graph: no valid instance after "
        f"{_SHORTEST_PATH_MAX_ATTEMPTS} attempts for difficulty={difficulty!r}"
    )


def coloring_graph(
    rng: np.random.Generator,
    difficulty: str,
    node_count: int | None = None,
    target_chromatic: int | None = None,
) -> nx.Graph:
    """Graph for the coloring task.

    Default (``target_chromatic=None``): a full Delaunay triangulation over
    random points. Keeping every edge lets the map disguise use Voronoi cells
    directly — Voronoi adjacency equals Delaunay adjacency by duality — but χ
    then concentrates on 3–4, so the answer carries little signal.

    Balanced mode (``target_chromatic=k``, ``k ∈ {2,3,4}``): a *subgraph* of a
    triangulation with χ exactly ``k``, built by construction rather than by
    rejection-sampling until χ matches. Kept edges are a subset of the
    triangulation, so the Voronoi cells are unchanged and the map stays
    faithful. ``node_count`` is independent of ``target_chromatic``, so node
    count does not leak χ. There is no k=5: by the four-colour theorem no
    faithful planar map ever needs it.
    """
    lo, hi = _COLORING_SIZES[difficulty]
    if node_count is not None:
        if node_count < 3:
            raise ValueError(
                f"coloring_graph: node_count must be ≥ 3, got {node_count}"
            )
        target = node_count
    else:
        target = int(rng.integers(lo, hi + 1))

    if target_chromatic is None:
        full, _triangles = _sample_coloring_triangulation(rng, target)
        return full if full is not None else _coloring_fallback(target)

    if target_chromatic not in (2, 3, 4):
        raise ValueError(
            "coloring_graph: target_chromatic must be one of {2, 3, 4} "
            "(a faithful planar map never needs 5 colors — four-color "
            f"theorem), got {target_chromatic}"
        )
    return _controlled_coloring_graph(rng, target, target_chromatic)


def _sample_coloring_triangulation(
    rng: np.random.Generator, target: int
) -> tuple[nx.Graph | None, list[tuple[int, int, int]] | None]:
    """Sample one connected, well-behaved Delaunay triangulation on ``target``
    random points. Returns ``(G, triangles)`` with positions stamped on every
    node, or ``(None, None)`` if no clean point set is found in 80 attempts."""
    for _ in range(80):
        pts = rng.random((target, 2))
        if not _voronoi_well_behaved(pts):
            continue
        try:
            tri = Delaunay(pts)
        except Exception:
            continue
        edges: set[tuple[int, int]] = set()
        triangles: list[tuple[int, int, int]] = []
        for simplex in tri.simplices:
            a, b, c = int(simplex[0]), int(simplex[1]), int(simplex[2])
            triangles.append((a, b, c))
            for u, v in ((a, b), (b, c), (c, a)):
                edges.add((min(u, v), max(u, v)))

        G = nx.Graph()
        G.add_nodes_from(range(target))
        G.add_edges_from(sorted(edges))
        for i in range(target):
            G.nodes[i]["pos"] = (float(pts[i, 0]), float(pts[i, 1]))

        if nx.is_connected(G):
            assert nx.check_planarity(G)[0], "Delaunay triangulation must be planar"
            return G, triangles
    return None, None


def _coloring_fallback(target: int) -> nx.Graph:
    """Deterministic cycle fallback when point sampling fails. The map
    disguise reads ``G.nodes[n]["pos"]`` unconditionally, so coordinates are
    stamped on each node (evenly spaced on a unit circle)."""
    fallback = nx.cycle_graph(target)
    for i in range(target):
        angle = 2.0 * float(np.pi) * i / max(target, 1)
        fallback.nodes[i]["pos"] = (
            0.5 + 0.4 * float(np.cos(angle)),
            0.5 + 0.4 * float(np.sin(angle)),
        )
    return fallback


def _controlled_coloring_graph(
    rng: np.random.Generator, target: int, k: int
) -> nx.Graph:
    """Build a subgraph of a Delaunay triangulation T with χ *exactly* ``k``.

    * **k = 4** — keep all of T. A planar triangulation is 3-colourable iff
      every vertex has even degree, and random Delaunay triangulations are
      non-Eulerian almost always, so χ(T) = 4 is the dominant outcome;
      resampling for it is construction, not answer-hunting.
    * **k ∈ {2, 3}** — keep the T-edges whose endpoints differ under a proper
      k-labelling derived from a BFS spanning tree. Tree edges always survive
      ⇒ G connected; only k labels ⇒ χ(G) ≤ k. For k = 3 one triangle vertex
      is recoloured to the third label, so an odd cycle survives and forces
      χ(G) ≥ 3.

    Every kept edge is a real triangulation edge, so the Voronoi map stays
    faithful. The final :func:`chromatic_number` assert confirms the build; it
    never filters random graphs.
    """
    full: nx.Graph | None = None
    triangles: list[tuple[int, int, int]] | None = None
    for _ in range(60):
        full, triangles = _sample_coloring_triangulation(rng, target)
        if full is None:
            continue
        if k != 4 or chromatic_number(full) == 4:
            break
        full = None
    if full is None or triangles is None:
        return _coloring_gadget(target, k)

    if k == 4:
        G = full
    else:
        labels = _bipartition_labels(full, rng)
        if k == 3:
            _plant_triangle(labels, triangles, rng)
        G = nx.Graph()
        G.add_nodes_from(full.nodes())
        G.add_edges_from(
            (u, v) for u, v in full.edges() if labels[u] != labels[v]
        )
        for n in full.nodes():
            G.nodes[n]["pos"] = full.nodes[n]["pos"]
        assert nx.is_connected(G), "controlled coloring graph must be connected"

    G.graph["chromatic_target"] = k
    got = chromatic_number(G)
    assert got == k, f"planted χ={k} but built χ={got}"
    return G


def _bipartition_labels(G: nx.Graph, rng: np.random.Generator) -> dict[int, int]:
    """Proper 2-colouring (labels 0/1) of a BFS spanning tree of ``G``.

    Tree edges always join differing labels, so the kept cross-label subgraph
    stays connected. The root and neighbour visit order are rng-drawn: a fixed
    node-0 root collapsed every small hub triangulation to the same labelled
    star, duplicating samples across seeds.
    """
    nodes = sorted(G.nodes())
    labels: dict[int, int] = {}
    for si in rng.permutation(len(nodes)):
        start = nodes[si]
        if start in labels:
            continue
        labels[start] = 0
        dq = collections.deque([start])
        while dq:
            u = dq.popleft()
            nbrs = sorted(G.neighbors(u))
            for ni in rng.permutation(len(nbrs)):
                v = nbrs[ni]
                if v not in labels:
                    labels[v] = labels[u] ^ 1
                    dq.append(v)
    return labels


def _plant_triangle(
    labels: dict[int, int], triangles: list[tuple[int, int, int]],
    rng: np.random.Generator,
) -> None:
    """Recolour one vertex of a random triangle to label 2, so all three edges
    become cross-label — a surviving odd cycle forcing χ ≥ 3. By pigeonhole
    some pair of the triangle shares a label under the 2-colouring; recolouring
    one of that pair keeps label 2 non-adjacent to itself, so every
    spanning-tree edge stays cross-label."""
    a, b, c = triangles[int(rng.integers(len(triangles)))]
    for u, v in ((a, b), (b, c), (c, a)):
        if labels[u] == labels[v]:
            labels[u] = 2
            return


def _coloring_gadget(target: int, k: int) -> nx.Graph:
    """Deterministic exact-χ fallback (used only if triangulation sampling
    fails). Positions sit on a unit circle. The Voronoi map is not guaranteed
    faithful for this rare gadget, but χ is exact."""
    G = nx.Graph()
    G.add_nodes_from(range(target))
    if k == 2:
        G.add_edges_from((i, i + 1) for i in range(target - 1))  # path → χ=2
    elif k == 3:
        G.add_edges_from((i, (i + 1) % target) for i in range(target))  # cycle
        if target % 2 == 0:
            G.add_edge(0, 2)  # chord → triangle → χ=3
    else:  # k == 4
        for i in range(4):
            for j in range(i + 1, 4):
                G.add_edge(i, j)  # K4 → χ=4
        for i in range(4, target):
            G.add_edge(i, i - 1)  # tail path keeps it 4-colorable
    for i in range(target):
        angle = 2.0 * float(np.pi) * i / max(target, 1)
        G.nodes[i]["pos"] = (
            0.5 + 0.4 * float(np.cos(angle)),
            0.5 + 0.4 * float(np.sin(angle)),
        )
    G.graph["chromatic_target"] = k
    return G


def chromatic_number(G: nx.Graph) -> int:
    """Exact chromatic number by backtracking over k = 1, 2, … — fast enough
    at the benchmark's graph sizes (n ≤ 14)."""
    if G.number_of_nodes() == 0:
        return 0
    if G.number_of_edges() == 0:
        return 1

    nodes = sorted(G.nodes(), key=lambda v: -G.degree(v))
    adj = {v: set(G.neighbors(v)) for v in G.nodes()}

    for k in range(1, len(nodes) + 1):
        color: dict[int, int] = {}
        if _try_color(nodes, adj, color, k, 0):
            return k
    return len(nodes)


def _try_color(
    nodes: list,
    adj: dict,
    color: dict,
    k: int,
    idx: int,
) -> bool:
    if idx == len(nodes):
        return True
    v = nodes[idx]
    used = {color[u] for u in adj[v] if u in color}
    for c in range(k):
        if c in used:
            continue
        color[v] = c
        if _try_color(nodes, adj, color, k, idx + 1):
            return True
        del color[v]
    return False


def _voronoi_well_behaved(pts: np.ndarray, max_ratio: float = 1.2) -> bool:
    """Reject point sets whose Voronoi diagram has vertices far outside the
    point cloud. Near-collinear triples produce distant circumcenters that
    stretch the map beyond recognition in the disguise renderer."""
    try:
        vor = Voronoi(pts)
    except Exception:
        return False
    center = pts.mean(axis=0)
    pt_radius = float(np.linalg.norm(pts - center, axis=1).max())
    if pt_radius < 1e-9:
        return False
    vor_radius = float(np.linalg.norm(vor.vertices - center, axis=1).max())
    return vor_radius <= max_ratio * pt_radius

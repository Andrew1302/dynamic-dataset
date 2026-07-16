"""Plain graph rendering (direct view of the underlying task graph)."""

from __future__ import annotations

from io import BytesIO

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from PIL import Image

from .config import DEFAULT_NODE_COLOR, RenderConfig, node_label


# Node visual size. Kept small enough that a 15-node component fits in
# the default figure without label overlap.
_NODE_SIZE = 360
_FONT_SIZE = 9

# Minimum centre-to-centre distance between any two nodes after layout,
# in unit-cube coords (layouts are normalised to roughly [-1, 1]). A
# direct repel pass enforces this — bumping ``k`` in the spring layout
# is ineffective because networkx rescales the result to a fixed box,
# which collapses any extra spacing earned during iteration.
#
# Weighted graphs need extra room because each edge carries a label
# whose bounding box would collide with neighbours at the default
# spacing.
_MIN_NODE_DIST = 0.18
_MIN_NODE_DIST_WEIGHTED = 0.34
_REPEL_ITERATIONS = 60

# Per-mode figure size. Weighted graphs use a larger canvas so the
# extra inter-node room translates into actual on-screen pixels rather
# than being scaled away.
_FIGSIZE = (6, 6)
_FIGSIZE_WEIGHTED = (9, 9)

# Two distinct curvatures (different sign AND magnitude) so fan-in /
# fan-out edges with shared endpoints stop sharing a single arc and
# their weight labels separate vertically. Only used when
# ``RenderConfig.edge_style == "curved"``.
_EDGE_RADS: tuple[float, float] = (0.18, -0.10)

# --- Occlusion-aware routing (straight style) --------------------------------
# A straight edge whose segment passes within this many node radii of a
# NON-endpoint node is visually absorbed by it (worst case: layered DAG
# layouts put chains in one column, so a "skip" edge u->v spanning >1
# layer vanishes into the chain and its weight label lands between other
# node pairs). Such an edge is re-routed onto the mildest arc3 curve
# that clears every node; unobstructed edges keep the plain straight
# rendering, pixel-identical to the pre-fix output.
_CLEARANCE_NODE_RADII = 2.2
# HARD occlusion: the drawn path enters the node disc itself (small margin) —
# the edge is visually absorbed and the image stops being faithful. Routing
# must always eliminate these; the softer _CLEARANCE_NODE_RADII passes are
# cleared best-effort (readability, not validity).
_HARD_OCCLUSION_RADII = 1.15
# Candidate curvatures, mildest first; sign = which side of the segment.
_CANDIDATE_RADS = (0.22, -0.22, 0.35, -0.35, 0.5, -0.5, 0.7, -0.7, 0.9, -0.9)
_BEZIER_SAMPLES = 33
# Candidate positions along an edge for its weight label (0.5 = midpoint),
# used to pull colliding label boxes apart. Mid-biased order; the outer
# candidates matter for same-endpoint near-parallel edge pairs, whose paths
# only diverge away from the shared endpoint.
_LABEL_POS_CANDIDATES = (0.5, 0.38, 0.62, 0.3, 0.7, 0.22, 0.78,
                         0.44, 0.56, 0.15, 0.85, 0.34, 0.66, 0.26, 0.74)


def render_graph(
    G: nx.Graph,
    highlights: dict[int, str] | None = None,
    with_labels: bool = True,
    arrowsize: int = 10,
    weighted: bool = False,
    config: RenderConfig | None = None,
    pdf_path: str | None = None,
) -> Image.Image:
    """Render *G* to a square PIL image.

    Single-component graphs use Kamada–Kawai with a repel pass that
    enforces a minimum pairwise node distance; disconnected graphs are
    laid out per-component and packed side-by-side (see ``_layout``).

    Parameters
    ----------
    G
        NetworkX graph. ``DiGraph`` instances are drawn with arrowheads.
    highlights
        Optional ``{node: color}`` mapping. Highlighted nodes are drawn in
        the given color; unhighlighted nodes use ``config.node_color``.
    with_labels
        Whether to draw node labels. Combined with
        ``config.label_style="none"`` to suppress labels.
    arrowsize
        Arrowhead size for directed graphs. Ignored for undirected.
    weighted
        If ``True``, draw the integer ``weight`` attribute as a label on
        each edge. Edges without a ``weight`` attribute are skipped.
    config
        Visualization configuration (label style, node color, edge
        curvature). Defaults to :class:`RenderConfig()` — numeric
        labels, light-blue palette, straight edges.
    """
    cfg = config if config is not None else RenderConfig()
    highlights = highlights or {}

    show_labels = with_labels and cfg.label_style != "none"
    label_map: dict | None = None
    if show_labels:
        label_map = {n: node_label(n, cfg.label_style) for n in G.nodes()}

    base_color = cfg.node_color or DEFAULT_NODE_COLOR

    min_dist = _MIN_NODE_DIST_WEIGHTED if weighted else _MIN_NODE_DIST
    figsize = _FIGSIZE_WEIGHTED if weighted else _FIGSIZE

    pos = _layout(G, min_dist=min_dist)
    node_colors = [highlights.get(n, base_color) for n in G.nodes()]

    fig, ax = plt.subplots(figsize=figsize)
    if weighted:
        nx.draw_networkx_nodes(
            G, pos, ax=ax,
            node_color=node_colors, node_size=_NODE_SIZE,
        )
        if show_labels:
            nx.draw_networkx_labels(
                G, pos, ax=ax, labels=label_map,
                font_size=_FONT_SIZE, font_weight="bold",
            )
        edge_labels = {
            (u, v): str(d["weight"])
            for u, v, d in G.edges(data=True)
            if "weight" in d
        }
        if cfg.edge_style == "curved":
            # Two curvature buckets: edges fanning into or out of a shared
            # node land on visibly different arcs, and their weight labels
            # stop piling on top of each other.
            for bucket, rad in enumerate(_EDGE_RADS):
                bucket_edges = [
                    (u, v) for u, v in G.edges()
                    if (u + v) % len(_EDGE_RADS) == bucket
                ]
                if not bucket_edges:
                    continue
                connectionstyle = f"arc3,rad={rad}"
                nx.draw_networkx_edges(
                    G, pos, ax=ax, edgelist=bucket_edges,
                    edge_color="#2C3E50", width=1.4,
                    arrowsize=arrowsize,
                    connectionstyle=connectionstyle,
                    node_size=_NODE_SIZE,
                )
                bucket_labels = {
                    e: edge_labels[e] for e in bucket_edges if e in edge_labels
                }
                if bucket_labels:
                    nx.draw_networkx_edge_labels(
                        G, pos, edge_labels=bucket_labels, ax=ax,
                        font_size=_FONT_SIZE, font_color="#1f1a4e",
                        connectionstyle=connectionstyle,
                        rotate=False,
                        bbox=dict(boxstyle="round,pad=0.18", fc="white",
                                  ec="#2C3E50", alpha=0.85, lw=0.6),
                    )
        else:
            # Straight style with occlusion-aware routing (F1 render fix):
            # edges whose straight segment would pass through/behind another
            # node get the mildest clearing arc; everything else renders
            # exactly as before. Weight labels follow their edge's path and
            # colliding label boxes are pulled apart along their edges.
            rads = _route_edges(G, pos, figsize)
            node_r = _node_radius_data(pos, figsize)
            label_t = _spread_edge_labels(
                rads, pos, min_dist=4.0 * node_r, node_clear=2.4 * node_r,
                edge_clear=1.8 * node_r)
            rad_groups: dict[float, list] = {}
            for e, r in rads.items():
                rad_groups.setdefault(r, []).append(e)
            for r, elist in sorted(rad_groups.items()):
                style_kw = {} if r == 0.0 else {"connectionstyle": f"arc3,rad={r}"}
                nx.draw_networkx_edges(
                    G, pos, ax=ax, edgelist=elist,
                    edge_color="#2C3E50", width=1.4,
                    arrowsize=arrowsize,
                    node_size=_NODE_SIZE,
                    **style_kw,
                )
            label_groups: dict[tuple[float, float], dict] = {}
            for e, text in edge_labels.items():
                key = (rads.get(e, 0.0), label_t.get(e, 0.5))
                label_groups.setdefault(key, {})[e] = text
            for (r, t), lbls in sorted(label_groups.items()):
                style_kw = {} if r == 0.0 else {"connectionstyle": f"arc3,rad={r}"}
                nx.draw_networkx_edge_labels(
                    G, pos, edge_labels=lbls, ax=ax,
                    font_size=_FONT_SIZE, font_color="#1f1a4e",
                    rotate=False, label_pos=t,
                    bbox=dict(boxstyle="round,pad=0.18", fc="white",
                              ec="#2C3E50", alpha=0.85, lw=0.6),
                    **style_kw,
                )
    else:
        nx.draw_networkx_nodes(
            G, pos, ax=ax,
            node_color=node_colors, node_size=_NODE_SIZE,
        )
        # Same occlusion-aware routing for unweighted direct renders
        # (connectivity / coloring): straight edges stay straight unless the
        # segment would be absorbed by a non-endpoint node.
        rads = _route_edges(G, pos, figsize)
        rad_groups: dict[float, list] = {}
        for e, r in rads.items():
            rad_groups.setdefault(r, []).append(e)
        for r, elist in sorted(rad_groups.items()):
            style_kw: dict = {}
            if r != 0.0:
                style_kw["connectionstyle"] = f"arc3,rad={r}"
                if not G.is_directed():
                    # Undirected edges default to a LineCollection, which
                    # silently IGNORES connectionstyle — force per-edge
                    # FancyArrowPatches with a headless style so the curve
                    # actually renders.
                    style_kw["arrows"] = True
                    style_kw["arrowstyle"] = "-"
            nx.draw_networkx_edges(
                G, pos, ax=ax, edgelist=elist,
                edge_color="#2C3E50", width=1.4,
                arrowsize=arrowsize,
                node_size=_NODE_SIZE,
                **style_kw,
            )
        if show_labels:
            nx.draw_networkx_labels(
                G, pos, ax=ax, labels=label_map,
                font_size=_FONT_SIZE, font_weight="bold",
            )
    ax.margins(0.12 if weighted else 0.08)
    ax.set_axis_off()

    if pdf_path is not None:
        fig.savefig(pdf_path, format="pdf", bbox_inches="tight", facecolor="white")
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=120, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).copy()


def _layout(
    G: nx.Graph,
    seed: int = 42,
    gap: float = 0.6,
    min_dist: float = _MIN_NODE_DIST,
) -> dict:
    """Layout for the direct view.

    Single-component graphs use Kamada-Kawai, which spreads nodes more
    uniformly than spring layout for small tree-ish graphs. Disconnected
    graphs lay out each component independently and pack them side by
    side with a fixed gap. Edges may cross between components, which is
    fine — the goal is to keep components visually close so the viewer
    can compare them at once.
    """
    components = list(
        nx.weakly_connected_components(G) if G.is_directed()
        else nx.connected_components(G)
    )
    if len(components) <= 1:
        return _component_layout(G, seed, min_dist)

    components.sort(key=len, reverse=True)
    sublayouts: list[tuple[dict, float, float]] = []
    for comp in components:
        H = G.subgraph(comp)
        sub = _component_layout(H, seed, min_dist)
        xs = np.array([p[0] for p in sub.values()])
        ys = np.array([p[1] for p in sub.values()])
        cx, cy = float(xs.mean()), float(ys.mean())
        # Floor on width/height keeps singleton and 2-node components from
        # stacking on top of their neighbours when packed side-by-side.
        width = max(float(xs.max() - xs.min()), 0.8)
        height = max(float(ys.max() - ys.min()), 0.8)
        sub = {n: (float(p[0]) - cx, float(p[1]) - cy) for n, p in sub.items()}
        sublayouts.append((sub, width, height))

    pos: dict = {}
    x_cursor = 0.0
    for sub, width, _height in sublayouts:
        half_w = width / 2
        x_cursor += half_w
        for n, (x, y) in sub.items():
            pos[n] = np.array([x_cursor + x, y])
        x_cursor += half_w + gap
    return pos


def _component_layout(H: nx.Graph, seed: int, min_dist: float) -> dict:
    """Per-component layout. DAGs use a longest-path layered layout so
    sources sit at the top and sinks at the bottom, matching the visual
    flow of edges. Everything else uses Kamada-Kawai for uniform spacing.
    A repel pass enforces a minimum pairwise distance after layout."""
    if len(H) < 2:
        return nx.spring_layout(H, seed=seed)
    if H.is_directed() and nx.is_directed_acyclic_graph(H):
        pos = _layered_dag_layout(H)
    else:
        try:
            pos = nx.kamada_kawai_layout(H)
        except (nx.NetworkXError, ValueError):
            pos = nx.spring_layout(H, seed=seed)
    return _repel_overlaps(pos, min_dist)


def _layered_dag_layout(H: nx.DiGraph) -> dict:
    """Longest-path layering: layer[v] = max(layer[u]+1) over predecessors.

    Stamps the layer onto a shallow copy (so the caller's graph is
    untouched) and hands it to ``multipartite_layout`` with horizontal
    align — sources end up on the top row, sinks on the bottom.
    """
    layers: dict = {}
    for v in nx.topological_sort(H):
        preds = list(H.predecessors(v))
        layers[v] = max((layers[u] + 1 for u in preds), default=0)
    # Negate so multipartite_layout places the source (layer 0, now the
    # largest key) at the top and the sink (most negative key) at the
    # bottom — matplotlib's y axis points up.
    H_copy = H.copy()
    for v, layer in layers.items():
        H_copy.nodes[v]["_layer"] = -layer
    pos = nx.multipartite_layout(H_copy, subset_key="_layer", align="horizontal")
    # De-collinearize (F1 render fix): multipartite centres every layer, so
    # single-node layers stack in one exact vertical column and any "skip"
    # edge spanning >1 layer is drawn straight through the intermediate
    # nodes — invisible. A small deterministic horizontal stagger per layer
    # breaks the collinearity while keeping the top-down layered look; the
    # occlusion-aware edge routing then only has to handle real crowding.
    stagger = 0.16
    for v, layer in layers.items():
        pos[v] = np.asarray(pos[v], dtype=float) + np.array(
            [stagger * ((layer % 3) - 1), 0.0]
        )
    return pos


def _node_radius_data(pos: dict, figsize: tuple[float, float]) -> float:
    """Approximate node disc radius in data coordinates.

    Node size is fixed in points (matplotlib scatter area), so its data-space
    footprint depends on how the layout span maps onto the axes. The estimate
    assumes ~80% of the figure width is usable axes — precision is not
    critical because the clearance threshold carries its own safety factor.
    """
    arr = np.array([np.asarray(p, dtype=float) for p in pos.values()])
    span = float(
        max(arr[:, 0].max() - arr[:, 0].min(), arr[:, 1].max() - arr[:, 1].min(), 0.1)
    )
    radius_pt = float(np.sqrt(_NODE_SIZE / np.pi))
    data_per_pt = span / (figsize[0] * 72.0 * 0.8)
    return radius_pt * data_per_pt


def _arc3_points(p0: np.ndarray, p2: np.ndarray, rad: float) -> np.ndarray:
    """Sample matplotlib's ``arc3,rad=r`` connection path.

    arc3 is a quadratic Bezier whose control point sits at ``rad * |p2-p0|``
    from the segment midpoint, perpendicular to the segment.
    """
    d = p2 - p0
    mid = (p0 + p2) / 2.0
    # Matplotlib's Arc3: control point = midpoint + rad * (dy, -dx) — NOT
    # normalised, and this exact sign. Mirroring it would validate clearance
    # on the wrong side of the segment.
    ctrl = mid + rad * np.array([d[1], -d[0]])
    t = np.linspace(0.0, 1.0, _BEZIER_SAMPLES)[:, None]
    return (1 - t) ** 2 * p0 + 2 * t * (1 - t) * ctrl + t**2 * p2


def _path_clearance(path: np.ndarray, others: np.ndarray) -> float:
    """Minimum distance from any sampled path point to any other node."""
    if len(others) == 0:
        return float("inf")
    diffs = path[:, None, :] - others[None, :, :]
    return float(np.sqrt((diffs**2).sum(axis=2)).min())


def _route_edges(
    G: nx.Graph, pos: dict, figsize: tuple[float, float]
) -> dict[tuple, float]:
    """Per-edge arc3 curvature: 0.0 wherever the straight segment clears every
    non-endpoint node, else the mildest candidate curve that clears them (or,
    if none fully clears, the candidate with the best clearance). Deterministic
    in (G, pos)."""
    radius = _node_radius_data(pos, figsize)
    soft = _CLEARANCE_NODE_RADII * radius
    hard = _HARD_OCCLUSION_RADII * radius
    pts = {n: np.asarray(pos[n], dtype=float) for n in G.nodes()}
    rads: dict[tuple, float] = {}
    for u, v in G.edges():
        others = np.array([p for n, p in pts.items() if n not in (u, v)])
        clear0 = _path_clearance(_arc3_points(pts[u], pts[v], 0.0), others)
        if clear0 >= soft:
            rads[(u, v)] = 0.0
            continue
        # Straight segment is obstructed. Prefer the mildest curve that gives
        # full (soft) clearance; failing that, the mildest that at least
        # escapes the node disc (hard); failing that, the max-clearance one.
        clears = [(rad, _path_clearance(_arc3_points(pts[u], pts[v], rad), others))
                  for rad in _CANDIDATE_RADS]
        chosen = next((r for r, c in clears if c >= soft), None)
        if chosen is None:
            chosen = next((r for r, c in clears if c >= hard), None)
        if chosen is None:
            chosen, best = 0.0, clear0
            for r, c in clears:
                if c > best:
                    chosen, best = r, c
        rads[(u, v)] = chosen
    return rads


def _spread_edge_labels(
    edge_rads: dict[tuple, float], pos: dict, min_dist: float,
    node_clear: float = 0.0, edge_clear: float = 0.0,
) -> dict[tuple, float]:
    """Pick a label position t along each edge so label anchors don't pile up
    (collinear/parallel edges otherwise stack their weight boxes and become
    unattributable), don't sit on top of nodes, and don't land on a FOREIGN
    edge's path (a weight box at an edge crossing reads as that edge's
    weight). Greedy over edges in insertion order; anchors approximated on
    the arc3 path. The candidate score is the worst of the three normalised
    constraints."""
    pts = {n: np.asarray(pos[n], dtype=float) for n in pos}
    node_arr = np.array(list(pts.values()))
    paths = {
        e: _arc3_points(pts[e[0]], pts[e[1]], r) for e, r in edge_rads.items()
    }

    def anchor(edge: tuple, t: float) -> np.ndarray:
        return paths[edge][int(round(t * (_BEZIER_SAMPLES - 1)))]

    placed: list[np.ndarray] = []
    out: dict[tuple, float] = {}
    for edge in edge_rads:
        best_t, best_score = _LABEL_POS_CANDIDATES[0], -1.0
        for t in _LABEL_POS_CANDIDATES:
            a = anchor(edge, t)
            label_gap = min(
                (float(np.linalg.norm(a - p)) for p in placed), default=float("inf")
            )
            node_gap = float(np.sqrt(((node_arr - a) ** 2).sum(axis=1)).min())
            edge_gap = min(
                (
                    float(np.sqrt(((path - a) ** 2).sum(axis=1)).min())
                    for e, path in paths.items()
                    if e != edge
                ),
                default=float("inf"),
            )
            # Normalise all constraints to "1.0 = satisfied".
            score = min(
                label_gap / min_dist if min_dist > 0 else float("inf"),
                node_gap / node_clear if node_clear > 0 else float("inf"),
                edge_gap / edge_clear if edge_clear > 0 else float("inf"),
            )
            if score >= 1.0:
                best_t = t
                break
            if score > best_score:
                best_t, best_score = t, score
        out[edge] = best_t
        placed.append(anchor(edge, best_t))
    return out


def _repel_overlaps(pos: dict, min_dist: float) -> dict:
    """Iteratively push pairs of nodes apart until every pair sits at
    least ``min_dist`` apart. Coordinates are 2D numpy arrays."""
    if not pos:
        return pos
    nodes = list(pos.keys())
    arr = np.array([pos[n] for n in nodes], dtype=float)
    rng = np.random.default_rng(0)
    for _ in range(_REPEL_ITERATIONS):
        moved = False
        for i in range(len(nodes)):
            for j in range(i + 1, len(nodes)):
                delta = arr[j] - arr[i]
                dist = float(np.linalg.norm(delta))
                if dist >= min_dist:
                    continue
                if dist < 1e-9:
                    # Same point: pick a deterministic-ish random axis.
                    delta = rng.normal(size=2)
                    dist = float(np.linalg.norm(delta))
                direction = delta / dist
                push = (min_dist - dist) / 2 + 1e-3
                arr[i] -= direction * push
                arr[j] += direction * push
                moved = True
        if not moved:
            break
    return {n: arr[i] for i, n in enumerate(nodes)}

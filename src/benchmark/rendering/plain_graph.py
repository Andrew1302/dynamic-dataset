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

_NODE_SIZE = 360
_FONT_SIZE = 9

# Minimum centre-to-centre node distance, enforced by a direct repel pass.
# Raising the spring layout's ``k`` does not work: networkx rescales the result
# to a fixed box, collapsing any spacing earned during iteration. Weighted
# graphs need more room because every edge carries a label box.
_MIN_NODE_DIST = 0.18
_MIN_NODE_DIST_WEIGHTED = 0.34
_REPEL_ITERATIONS = 60

# Weighted graphs get a larger canvas so the extra inter-node room becomes
# real pixels instead of being scaled away.
_FIGSIZE = (6, 6)
_FIGSIZE_WEIGHTED = (9, 9)

# Two curvatures differing in sign AND magnitude, so edges sharing an endpoint
# land on visibly different arcs. Only used when ``edge_style == "curved"``.
_EDGE_RADS: tuple[float, float] = (0.18, -0.10)

# --- Occlusion-aware routing (straight style) --------------------------------
# A straight edge passing within this many node radii of a NON-endpoint node is
# visually absorbed by it, and the image stops being solvable — worst case, a
# layered DAG puts a chain in one column and a skip edge vanishes into it. Such
# edges are re-routed onto the mildest clearing arc; unobstructed edges stay
# straight and render pixel-identically to the unrouted output.
_CLEARANCE_NODE_RADII = 2.2
# Hard occlusion: the path enters the node disc itself. Routing must always
# eliminate these (validity); the softer threshold above is best-effort
# (readability).
_HARD_OCCLUSION_RADII = 1.15
# Candidate curvatures, mildest first; sign picks the side of the segment.
_CANDIDATE_RADS = (0.22, -0.22, 0.35, -0.35, 0.5, -0.5, 0.7, -0.7, 0.9, -0.9)
_BEZIER_SAMPLES = 33
# Label positions along an edge, mid-biased. The outer candidates matter for
# near-parallel edges sharing an endpoint, whose paths only diverge far from it.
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

    ``highlights`` maps nodes to override colours; ``weighted`` draws each
    edge's integer ``weight`` attribute as a label. ``DiGraph`` inputs get
    arrowheads.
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
            # Two buckets, so edges fanning into a shared node land on
            # different arcs and their weight labels stop piling up.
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
            # Occlusion-aware routing: obstructed edges get the mildest
            # clearing arc, labels follow their edge's path, and colliding
            # label boxes are pulled apart along their edges.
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
        # Same occlusion-aware routing for unweighted renders.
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
                    # silently ignores connectionstyle — force headless
                    # FancyArrowPatches so the curve actually renders.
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
    """Layout for the direct view: one component laid out on its own, or
    several laid out independently and packed side by side."""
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
        # Floor keeps singleton components from stacking on their neighbours.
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
    """Per-component layout: layered for DAGs (sources at top, sinks at
    bottom), Kamada-Kawai otherwise, then a repel pass for minimum spacing."""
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
    """Longest-path layering: ``layer[v] = max(layer[u]+1)`` over predecessors,
    stamped onto a copy so the caller's graph is untouched."""
    layers: dict = {}
    for v in nx.topological_sort(H):
        preds = list(H.predecessors(v))
        layers[v] = max((layers[u] + 1 for u in preds), default=0)
    # Negate so the source lands at the top — matplotlib's y axis points up.
    H_copy = H.copy()
    for v, layer in layers.items():
        H_copy.nodes[v]["_layer"] = -layer
    pos = nx.multipartite_layout(H_copy, subset_key="_layer", align="horizontal")
    # De-collinearise: multipartite centres every layer, so single-node layers
    # stack in one exact column and any skip edge is drawn straight through the
    # nodes between — invisible. A deterministic per-layer stagger breaks that
    # while keeping the layered look, leaving edge routing only real crowding.
    stagger = 0.16
    for v, layer in layers.items():
        pos[v] = np.asarray(pos[v], dtype=float) + np.array(
            [stagger * ((layer % 3) - 1), 0.0]
        )
    return pos


def _node_radius_data(pos: dict, figsize: tuple[float, float]) -> float:
    """Approximate node disc radius in data coordinates. Node size is fixed in
    points, so its data-space footprint depends on how the layout span maps
    onto the axes; assuming ~80% usable axes width is precise enough because
    the clearance thresholds carry their own safety factor."""
    arr = np.array([np.asarray(p, dtype=float) for p in pos.values()])
    span = float(
        max(arr[:, 0].max() - arr[:, 0].min(), arr[:, 1].max() - arr[:, 1].min(), 0.1)
    )
    radius_pt = float(np.sqrt(_NODE_SIZE / np.pi))
    data_per_pt = span / (figsize[0] * 72.0 * 0.8)
    return radius_pt * data_per_pt


def _arc3_points(p0: np.ndarray, p2: np.ndarray, rad: float) -> np.ndarray:
    """Sample matplotlib's ``arc3,rad=r`` path — a quadratic Bezier."""
    d = p2 - p0
    mid = (p0 + p2) / 2.0
    # Must match matplotlib exactly: control point = midpoint + rad * (dy, -dx),
    # un-normalised, this sign. Mirroring it would validate clearance on the
    # wrong side of the segment.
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
    """Per-edge arc3 curvature: 0.0 where the straight segment already clears
    every non-endpoint node, else the mildest curve that does. Deterministic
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
        # Obstructed: prefer the mildest curve with full clearance, else the
        # mildest that at least escapes the node disc, else max clearance.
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
    """Pick a label position along each edge under three constraints: anchors
    must not pile up (parallel edges otherwise stack their weight boxes and
    become unattributable), must not sit on a node, and must not land on a
    foreign edge's path (a box at a crossing reads as that edge's weight).
    Greedy in insertion order; a candidate scores the worst of the three."""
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
            # Normalised so 1.0 = satisfied.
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
    """Push node pairs apart until every pair sits at least ``min_dist`` apart."""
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

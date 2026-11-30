"""Latin America road-trip disguise for the shortest-path task.

Vertices become cities sorted north-to-south, edge weights become driving
hours, and the question becomes "minimum total driving time, start → end".
Since edges only run low-index to high-index, arrows all tend to point
southward, giving the map a coherent visual flow. Cartopy draws the
coastlines; an ``adjustText`` pass separates overlapping labels.
"""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO

import matplotlib

matplotlib.use("Agg")
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from adjustText import adjust_text
from matplotlib.patches import FancyArrowPatch
from PIL import Image

from .config import LabelStyle, node_label

# (name, lat, lon) — the pool is sized so that even the largest sweep
# (target_edges=35 in graph_bench_sweep_edges → up to n=39 in the
# rejection-sampler in tools/prepare_dynamic_graph_benchmark.py) still
# leaves at least one unused entry for farthest-first to choose from.
_CITIES: tuple[tuple[str, float, float], ...] = (
    ("Tijuana",                32.50, -117.00),
    ("Monterrey",              25.69, -100.32),
    ("Guadalajara",            20.66, -103.35),
    ("Mexico City",            19.43,  -99.13),
    ("Oaxaca",                 17.07,  -96.72),
    ("Mérida",                 20.97,  -89.62),
    ("Cancún",                 21.16,  -86.85),
    ("Havana",                 23.13,  -82.39),
    ("Kingston",               17.97,  -76.79),
    ("San Juan",               18.45,  -66.07),
    ("Guatemala City",         14.63,  -90.51),
    ("Tegucigalpa",            14.07,  -87.19),
    ("Managua",                12.13,  -86.25),
    ("San José",                9.93,  -84.08),
    ("Panama City",             8.97,  -79.53),
    ("Santo Domingo",          18.47,  -69.90),
    ("Maracaibo",              10.65,  -71.65),
    ("Caracas",                10.49,  -66.90),
    ("Medellín",                6.24,  -75.58),
    ("Bogotá",                  4.71,  -74.07),
    ("Cali",                    3.45,  -76.53),
    ("Quito",                  -0.18,  -78.47),
    ("Guayaquil",              -2.17,  -79.92),
    ("Belém",                  -1.46,  -48.50),
    ("Manaus",                 -3.10,  -60.03),
    ("Fortaleza",              -3.73,  -38.52),
    ("Recife",                 -8.05,  -34.88),
    ("Lima",                  -12.05,  -77.04),
    ("Cusco",                 -13.53,  -71.97),
    ("Salvador",              -12.97,  -38.51),
    ("Brasília",              -15.79,  -47.88),
    ("La Paz",                -16.50,  -68.15),
    ("Santa Cruz de la Sierra",-17.78, -63.18),
    ("Belo Horizonte",        -19.92,  -43.94),
    ("Rio de Janeiro",        -22.91,  -43.17),
    ("São Paulo",             -23.55,  -46.63),
    ("Curitiba",              -25.43,  -49.27),
    ("Asunción",              -25.30,  -57.63),
    ("Porto Alegre",          -30.03,  -51.22),
    ("Córdoba",               -31.42,  -64.18),
    ("Mendoza",               -32.89,  -68.83),
    ("Valparaíso",            -33.05,  -71.62),
    ("Santiago",              -33.45,  -70.66),
    ("Montevideo",            -34.90,  -56.19),
    ("Buenos Aires",          -34.61,  -58.38),
    ("Concepción",            -36.83,  -73.05),
    ("Bariloche",             -41.13,  -71.31),
    ("Punta Arenas",          -53.16,  -70.92),
)

_EXTENT = (-122.0, -30.0, -58.0, 36.0)


@dataclass(frozen=True)
class MapStyle:
    """Drawing parameters of the road-trip map; none of them changes the graph.

    Separations are in map degrees, so they must grow with the labels' on-map
    footprint whenever the fonts grow relative to the figure.
    """

    figure_width: float           # inches
    figure_height: float | None   # inches; None follows the extent's aspect
    dpi: int
    crop_to_cities: bool          # False: the fixed whole-continent _EXTENT
    font_size: float              # weight pills, node ids, start/end names
    city_font_size: float         # intermediate city names (not needed to solve)
    title: bool
    start_suffix: str
    end_suffix: str
    endpoint_marker: float        # scatter area, pt^2
    intermediate_marker: float
    edge_width: float
    arrow_size: float
    arrow_shrink: float
    arc_sep: float                # min distance between two routed arcs
    pill_sep: float               # pill-to-foreign-arc / pill-to-pill clearance
    endpoint_guard: float         # arcs may legitimately meet near a shared city
    weights_on_top: bool          # pills drawn over names, and names steer clear of their boxes


# The evaluation's rendering. Output must stay byte-identical: the paper's
# figures and every frozen dataset were drawn with it.
PAPER = MapStyle(
    figure_width=15, figure_height=15, dpi=170, crop_to_cities=False,
    font_size=11, city_font_size=11, title=True,
    start_suffix="  (start)", end_suffix="  (end)",
    endpoint_marker=380, intermediate_marker=240,
    edge_width=1.8, arrow_size=18, arrow_shrink=14,
    arc_sep=2.5, pill_sep=2.2, endpoint_guard=9.0, weights_on_top=False,
)

# A phone-width rendering of the same instance (the PairedGraphQA demo site):
# cropped to the cities, with weights and endpoints ~3x larger relative to
# the map and intermediate names smaller so they cover no weight.
SCREEN = MapStyle(
    figure_width=6.0, figure_height=None, dpi=240, crop_to_cities=True,
    font_size=14, city_font_size=10.5, title=False,
    start_suffix=" (início)", end_suffix=" (fim)",
    endpoint_marker=300, intermediate_marker=200,
    edge_width=2.2, arrow_size=17, arrow_shrink=11,
    arc_sep=6.5, pill_sep=6.0, endpoint_guard=12.0, weights_on_top=True,
)

_CROP_MARGIN = (7.0, 5.0)  # degrees of lon, lat around the cities

_LAND = "#F4EFE3"
_OCEAN = "#DCE9F2"
_COAST = "#7a8693"
_BORDER = "#a0aab8"
_SOURCE_COLOR = "#1D9E75"
_SINK_COLOR = "#C2185B"
_INTERMEDIATE_COLOR = "#374B7A"
_EDGE_COLOR = "#C24A0E"
_WEIGHT_BBOX_FACE = "#FFF7E5"
_WEIGHT_TEXT = "#7a3010"
_LABEL_TEXT = "#1f1a4e"


@dataclass(frozen=True)
class LatinAmericaMap:
    """Frozen disguise instance: cities, edges, endpoints, render()."""

    edges: tuple[tuple[int, int, int], ...]  # (u, v, weight)
    cities: tuple[tuple[str, float, float], ...]  # (name, lat, lon), index = node id
    source: int
    sink: int
    label_style: LabelStyle = "numeric"
    show_intermediate_nodes: bool = True

    def render(self, pdf_path: str | None = None, style: MapStyle = PAPER) -> Image.Image:
        return _render_image(
            self.edges,
            self.cities,
            self.source,
            self.sink,
            label_style=self.label_style,
            show_intermediate_nodes=self.show_intermediate_nodes,
            pdf_path=pdf_path,
            style=style,
        )


def build_latin_america_map(
    G: nx.DiGraph,
    seed: int,
    label_style: LabelStyle = "numeric",
    show_intermediate_nodes: bool = True,
) -> LatinAmericaMap:
    """Sample cities for *G*'s vertices and pack a renderable disguise.

    Cities are picked by farthest-first sampling, then sorted by descending
    latitude, so the DAG's source and sink land at the map's extremes and
    match the visual north-to-south flow.
    """
    rng = np.random.default_rng(seed)
    n = G.number_of_nodes()
    if n > len(_CITIES):
        raise ValueError(
            f"shortest_path map disguise needs n ≤ {len(_CITIES)}, got {n}"
        )

    chosen = _farthest_first(_CITIES, n, rng)
    chosen.sort(key=lambda r: -r[1])  # latitude DESC

    edges = tuple(
        (int(u), int(v), int(d["weight"]))
        for u, v, d in G.edges(data=True)
    )
    return LatinAmericaMap(
        edges=edges,
        cities=tuple(chosen),
        source=int(G.graph["source"]),
        sink=int(G.graph["sink"]),
        label_style=label_style,
        show_intermediate_nodes=show_intermediate_nodes,
    )


def _farthest_first(
    pool: tuple[tuple[str, float, float], ...],
    n: int,
    rng: np.random.Generator,
) -> list[tuple[str, float, float]]:
    """Greedy farthest-first sampling on (lat, lon) distance — keeps cities
    spread across the continent at large n, where uniform sampling clumps."""
    start_idx = int(rng.integers(0, len(pool)))
    chosen_idx = [start_idx]
    while len(chosen_idx) < n:
        best_idx, best_d = -1, -1.0
        for k in range(len(pool)):
            if k in chosen_idx:
                continue
            d_min = min(
                ((pool[k][1] - pool[c][1]) ** 2 + (pool[k][2] - pool[c][2]) ** 2) ** 0.5
                for c in chosen_idx
            )
            if d_min > best_d:
                best_d = d_min
                best_idx = k
        chosen_idx.append(best_idx)
    return [pool[i] for i in chosen_idx]


def _render_image(
    edges: tuple[tuple[int, int, int], ...],
    cities: tuple[tuple[str, float, float], ...],
    source: int,
    sink: int,
    label_style: LabelStyle = "numeric",
    show_intermediate_nodes: bool = True,
    pdf_path: str | None = None,
    style: MapStyle = PAPER,
) -> Image.Image:
    n = len(cities)
    coords = {i: (cities[i][1], cities[i][2]) for i in range(n)}  # (lat, lon)
    names = {i: cities[i][0] for i in range(n)}

    extent = _cities_extent(cities) if style.crop_to_cities else _EXTENT
    height = style.figure_height or style.figure_width * (
        (extent[3] - extent[2]) / (extent[1] - extent[0]))
    fig = plt.figure(figsize=(style.figure_width, height))
    ax = plt.axes(projection=ccrs.PlateCarree())
    ax.set_extent(list(extent), crs=ccrs.PlateCarree())

    ax.add_feature(cfeature.LAND, facecolor=_LAND)
    ax.add_feature(cfeature.OCEAN, facecolor=_OCEAN)
    ax.add_feature(cfeature.COASTLINE, edgecolor=_COAST, linewidth=0.6)
    ax.add_feature(cfeature.BORDERS, edgecolor=_BORDER, linewidth=0.7)
    ax.add_feature(
        cfeature.LAKES, facecolor=_OCEAN, edgecolor=_COAST, linewidth=0.3,
    )

    city_texts = []
    marker_xs: list[float] = []
    marker_ys: list[float] = []

    # --- Edge routing + weight-pill placement (label-attribution fix) -----
    # Two near-parallel arcs (typically sharing an endpoint and landing on
    # the same (u+v)%2 curvature bucket) used to run so close together that
    # a weight pill anchored on one arc's midpoint was visually ambiguous
    # between both (models misattributed weights on exactly such pairs).
    # Deterministic remedy: (1) pick each arc's curvature so its path keeps
    # a minimum distance from every previously routed arc; (2) slide each
    # pill along ITS OWN arc to the sample point farthest from all other
    # arcs and already-placed pills.
    def _bezier(p0, p2, rad, ts):
        p0 = np.asarray(p0, dtype=float)
        p2 = np.asarray(p2, dtype=float)
        d = p2 - p0
        ctrl = (p0 + p2) / 2.0 + rad * np.array([d[1], -d[0]])
        ts = ts[:, None]
        return (1 - ts) ** 2 * p0 + 2 * ts * (1 - ts) * ctrl + ts**2 * p2

    _ts = np.linspace(0.0, 1.0, 33)

    def _pair_separation(path_a, ends_a, path_b, ends_b):
        """Min distance between two arc paths, ignoring sample pairs where
        either sample sits near an endpoint the edges share — two edges out
        of the same city meet there by construction; the attribution problem
        is arcs staying close where they should have diverged."""
        shared = [np.asarray(coords_lonlat(e), dtype=float)
                  for e in set(ends_a) & set(ends_b)]
        d = np.sqrt(((path_a[:, None, :] - path_b[None, :, :]) ** 2).sum(axis=2))
        if shared:
            mask_a = np.zeros(len(path_a), dtype=bool)
            mask_b = np.zeros(len(path_b), dtype=bool)
            for s in shared:
                mask_a |= np.sqrt(((path_a - s) ** 2).sum(axis=1)) < style.endpoint_guard
                mask_b |= np.sqrt(((path_b - s) ** 2).sum(axis=1)) < style.endpoint_guard
            d = d[~mask_a][:, ~mask_b]
            if d.size == 0:
                return float("inf")
        return float(d.min())

    def coords_lonlat(node):
        lat, lon = coords[node]
        return (lon, lat)

    edge_rads: list[float] = []
    edge_paths: list[np.ndarray] = []
    edge_ends: list[tuple[int, int]] = []
    for u, v, _w in edges:
        lat_u, lon_u = coords[u]
        lat_v, lon_v = coords[v]
        base = 0.16 if (u + v) % 2 else -0.16
        best_rad, best_clear = base, -1.0
        for rad in (base, base * 1.75, base * 0.55, -base, -base * 1.75):
            path = _bezier((lon_u, lat_u), (lon_v, lat_v), rad, _ts)
            clear = min(
                (_pair_separation(path, (u, v), other, ends)
                 for other, ends in zip(edge_paths, edge_ends, strict=True)),
                default=float("inf"),
            )
            if clear >= style.arc_sep:
                best_rad = rad
                break
            if clear > best_clear:
                best_rad, best_clear = rad, clear
        edge_rads.append(best_rad)
        edge_paths.append(
            _bezier((lon_u, lat_u), (lon_v, lat_v), best_rad, _ts))
        edge_ends.append((u, v))

    placed_pills: list[np.ndarray] = []
    pill_texts = []
    for k, (u, v, w) in enumerate(edges):
        lat_u, lon_u = coords[u]
        lat_v, lon_v = coords[v]
        rad = edge_rads[k]
        arr = FancyArrowPatch(
            (lon_u, lat_u), (lon_v, lat_v),
            arrowstyle="-|>", mutation_scale=style.arrow_size,
            connectionstyle=f"arc3,rad={rad}",
            color=_EDGE_COLOR, lw=style.edge_width, alpha=0.85,
            shrinkA=style.arrow_shrink, shrinkB=style.arrow_shrink,
            transform=ccrs.PlateCarree()._as_mpl_transform(ax),
            zorder=4,
        )
        ax.add_patch(arr)
        # Pill position: the candidate point on this arc that keeps the
        # largest clearance from every OTHER arc's path and every pill
        # placed so far — attribution stays unambiguous even when arcs
        # run close somewhere else along their span.
        path = edge_paths[k]
        best_pt, best_score = None, -1.0
        for t in (0.5, 0.4, 0.6, 0.3, 0.7, 0.25, 0.75):
            pt = path[int(round(t * (len(_ts) - 1)))]
            d_paths = min(
                (float(np.sqrt(((other - pt) ** 2).sum(axis=1)).min())
                 for j, other in enumerate(edge_paths) if j != k),
                default=float("inf"),
            )
            d_pills = min(
                (float(np.linalg.norm(pt - p)) for p in placed_pills),
                default=float("inf"),
            )
            score = min(d_paths, d_pills)
            if score >= style.pill_sep:
                best_pt = pt
                break
            if score > best_score:
                best_pt, best_score = pt, score
        placed_pills.append(best_pt)
        pill_texts.append(ax.text(
            float(best_pt[0]), float(best_pt[1]), f"{w}h",
            ha="center", va="center", fontsize=style.font_size,
            color=_WEIGHT_TEXT, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.22", fc=_WEIGHT_BBOX_FACE,
                      ec=_EDGE_COLOR, alpha=0.97, lw=0.8),
            transform=ccrs.PlateCarree(), zorder=9 if style.weights_on_top else 5,
        ))

    for i in range(n):
        lat, lon = coords[i]
        is_endpoint = i == source or i == sink
        if i == source:
            color, ms, extra = _SOURCE_COLOR, style.endpoint_marker, style.start_suffix
        elif i == sink:
            color, ms, extra = _SINK_COLOR, style.endpoint_marker, style.end_suffix
        else:
            color, ms, extra = _INTERMEDIATE_COLOR, style.intermediate_marker, ""

        # When label_style="none" we strip the integer ID label off the
        # markers (they're the node-id equivalent in the direct view).
        # When ``show_intermediate_nodes`` is False we additionally hide
        # the dot+name for non-endpoint cities; endpoints are always
        # kept because the prompt references "start city" / "end city".
        draw_marker = is_endpoint or show_intermediate_nodes
        if draw_marker:
            ax.scatter(
                lon, lat, s=ms, color=color,
                edgecolors="white", linewidths=2.2,
                transform=ccrs.PlateCarree(), zorder=6,
            )
            if label_style != "none":
                ax.text(
                    lon, lat, node_label(i, label_style),
                    ha="center", va="center", color="white",
                    fontweight="bold", fontsize=style.city_font_size,
                    transform=ccrs.PlateCarree(), zorder=7,
                )
            marker_xs.append(lon)
            marker_ys.append(lat)
            t = ax.text(
                lon, lat, f"{names[i]}{extra}",
                ha="center", va="center",
                fontsize=style.font_size if is_endpoint else style.city_font_size,
                color=_LABEL_TEXT, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.25", fc="white",
                          ec=color, alpha=0.96, lw=0.9),
                transform=ccrs.PlateCarree(), zorder=8,
            )
            city_texts.append(t)

    # Only city labels are nudged — weight pills stay anchored on their
    # arc where they were placed, so they can never drift away from their
    # arrow. Pills are handed to adjust_text as STATIC obstacles so a
    # nudged city label can't land on top of one and hide it.
    adjust_text(
        city_texts,
        x=marker_xs + [float(p[0]) for p in placed_pills],
        y=marker_ys + [float(p[1]) for p in placed_pills],
        objects=pill_texts if style.weights_on_top else None,
        ax=ax,
        expand=(1.4, 1.6),
        force_text=(0.7, 0.9),
        force_static=(0.5, 0.7),
        arrowprops=dict(arrowstyle="-", color="#666666", lw=0.6, alpha=0.6),
    )

    if style.title:
        ax.set_title(
            f"Latin America road trip (n={n}): minimum total driving hours, "
            f"{names[source]} -> {names[sink]}",
            fontsize=12, pad=8,
        )
    fig.tight_layout()

    if pdf_path is not None:
        fig.savefig(pdf_path, format="pdf", bbox_inches="tight", facecolor="white")
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=style.dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).copy()


def _cities_extent(
    cities: tuple[tuple[str, float, float], ...],
) -> tuple[float, float, float, float]:
    """(lon_min, lon_max, lat_min, lat_max) around the cities, kept inside _EXTENT."""
    lats = [c[1] for c in cities]
    lons = [c[2] for c in cities]
    dlon, dlat = _CROP_MARGIN
    return (
        max(_EXTENT[0], min(lons) - dlon), min(_EXTENT[1], max(lons) + dlon),
        max(_EXTENT[2], min(lats) - dlat), min(_EXTENT[3], max(lats) + dlat),
    )

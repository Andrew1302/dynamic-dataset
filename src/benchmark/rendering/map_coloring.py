"""Map disguise: graph → uncoloured political map with black borders.

Each node becomes a region, filled pure white so no colour hints leak. Regions
are the radial dual of the graph's straight-line planar embedding, so two share
a border iff their nodes are adjacent — making "how many colours does this map
need" exactly the chromatic number.
"""

from __future__ import annotations

from dataclasses import dataclass

import networkx as nx
from PIL import Image

from ._planar_map import render_planar_map
from .config import LabelStyle


@dataclass(frozen=True)
class Map:
    """Graph rendered as a map. Result of ``build_map``.

    ``edges`` holds the real adjacencies. ``None`` means the full-triangulation
    path, where every shared Voronoi ridge is a land border; when given, ``G``
    is a subgraph and non-adjacent regions are pulled apart by an open-water
    gap so border ⇔ adjacency stays exact.
    """

    G: nx.Graph
    pos: dict
    show_labels: bool = False
    label_style: LabelStyle = "numeric"
    edges: frozenset | None = None

    def render(self, pdf_path: str | None = None) -> Image.Image:
        return render_planar_map(
            self.G,
            self.pos,
            show_labels=self.show_labels,
            label_style=self.label_style,
            edges=self.edges,
            pdf_path=pdf_path,
        )


def build_map(
    G: nx.Graph,
    seed: int = 42,  # retained for API compatibility; unused
    show_labels: bool = False,
    pos: dict | None = None,
    label_style: LabelStyle = "numeric",
    edges: set | frozenset | None = None,
) -> Map:
    if pos is None:
        pos = {n: G.nodes[n]["pos"] for n in G.nodes()}
    frozen = frozenset(edges) if edges is not None else None
    return Map(
        G=G,
        pos=pos,
        show_labels=show_labels,
        label_style=label_style,
        edges=frozen,
    )

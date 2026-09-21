"""Graph coloring (chromatic number) task paired with the map disguise."""

from __future__ import annotations

import networkx as nx
import numpy as np
from PIL import Image

from ..base import BenchmarkTask
from ..graph_sampling import chromatic_number, coloring_graph
from ..rendering import RenderConfig, build_map, render_graph
from ..rendering.map_coloring import Map


class ColoringTask(BenchmarkTask):
    name = "coloring"

    def sample_graph(
        self,
        rng: np.random.Generator,
        difficulty: str,
        node_count: int | None = None,
        target_chromatic: int | None = None,
    ) -> nx.Graph:
        return coloring_graph(
            rng,
            difficulty,
            node_count=node_count,
            target_chromatic=target_chromatic,
        )

    def solve(self, G: nx.Graph) -> str:
        return str(chromatic_number(G))

    def direct_prompt(self, G: nx.Graph, config: RenderConfig | None = None) -> str:
        return (
            "Q: What is the minimum number of colors needed to color this graph "
            "so that no two adjacent nodes share a color?\nA:"
        )

    def render_direct(
        self,
        G: nx.Graph,
        config: RenderConfig | None = None,
        pdf_path: str | None = None,
    ) -> Image.Image:
        return render_graph(G, config=config, pdf_path=pdf_path)

    def disguise_prompt(self) -> str:
        # "neighboring" was undefined, while the render encodes non-adjacency as a
        # thin open-water channel and the gold comes from chromatic_number(G), i.e.
        # strict shared-border semantics. Models resolved the ambiguity the wrong
        # way: on 33 of 34 two-colourable maps Qwen3.5-4B asserted a triangle, which
        # a bipartite map cannot contain, so it answered 2 only twice in 100. The
        # direct prompt needs no such clause -- "adjacent nodes" is already exact.
        return (
            "Q: How many colors are needed to color this map so that no two regions "
            "sharing a land border have the same color? Regions separated by water, "
            "or touching only at a single point, are not neighbors.\nA:"
        )

    def disguise(
        self,
        G: nx.Graph,
        seed: int,
        config: RenderConfig | None = None,
    ) -> Map:
        cfg = config if config is not None else RenderConfig()
        # label_style="none" keeps the regions but drops node markers and text.
        show_labels = cfg.label_style != "none"
        pos = {n: G.nodes[n].get("pos") for n in G.nodes()}
        # In balanced mode G is a subgraph, so the map needs the real
        # adjacencies to know which regions to separate by open water.
        edges = None
        if G.graph.get("chromatic_target") is not None:
            edges = {tuple(sorted(e)) for e in G.edges()}
        if all(p is not None for p in pos.values()):
            return build_map(
                G,
                seed=seed,
                pos=pos,
                show_labels=show_labels,
                label_style=cfg.label_style,
                edges=edges,
            )
        return build_map(
            G,
            seed=seed,
            show_labels=show_labels,
            label_style=cfg.label_style,
            edges=edges,
        )

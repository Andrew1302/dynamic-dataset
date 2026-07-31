"""Text-format an adjacency list to append to a direct-view prompt.

The list mirrors the image's node-label style so prompt and image refer to the
same names; under ``label_style="none"`` it falls back to numeric indices,
since there is otherwise no way to name a node textually.
"""

from __future__ import annotations

import networkx as nx

from .config import LabelStyle, node_label


def format_adjacency_list(G: nx.Graph, label_style: LabelStyle) -> str:
    """Return a text adjacency list for *G*, prefixed with an encoding legend.

    ``Adj[u] = [v1, v2, ...]``, or ``[(v1, w1), ...]`` when edges carry
    weights. Directed graphs list out-neighbours only. Everything is sorted by
    node id for determinism.
    """
    nodes = sorted(G.nodes())
    label_for = {n: node_label(n, label_style) for n in nodes}
    if label_style == "none":
        # The image has no labels; use numeric indices in the list so the
        # list is still interpretable.
        label_for = {n: str(int(n)) for n in nodes}

    weighted = any("weight" in d for _, _, d in G.edges(data=True))

    lines = [_legend(weighted)]
    for u in nodes:
        neighbors = sorted(G.neighbors(u))
        if weighted:
            entries = [
                f"({label_for[v]}, {int(G[u][v].get('weight', 1))})" for v in neighbors
            ]
        else:
            entries = [label_for[v] for v in neighbors]
        lines.append(f"Adj[{label_for[u]}] = [{', '.join(entries)}]")
    return "\n".join(lines)


def _legend(weighted: bool) -> str:
    """One-line description of the adjacency-list encoding actually emitted."""
    if weighted:
        return (
            "Encoding: adjacency list. Adj[u] = [(v, w), ...] lists each "
            "neighbor v of node u and the weight w of edge (u, v)."
        )
    return (
        "Provided graph adjacency list."
        "Encoding: adjacency list. Adj[u] = [v1, v2, ...] lists the "
        "neighbors of node u."
    )

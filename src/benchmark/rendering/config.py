"""Rendering configuration threaded through every task, so visual ablations
can be swept without rewriting per-task render methods. Defaults are the
baseline condition: numeric labels, light-blue nodes, straight edges."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

LabelStyle = Literal["numeric", "letters", "none"]
EdgeStyle = Literal["straight", "curved"]


DEFAULT_NODE_COLOR = "#AED6F1"


@dataclass(frozen=True)
class RenderConfig:
    label_style: LabelStyle = "numeric"
    node_color: str = DEFAULT_NODE_COLOR
    edge_style: EdgeStyle = "straight"


def node_label(node_id: int, style: LabelStyle) -> str:
    """Render *node_id* as a label. ``"none"`` falls back to numeric, for
    places that must still name a node textually (e.g. an adjacency list)
    even though on-image labels are suppressed."""
    if style == "letters":
        return _letter_label(int(node_id))
    return str(int(node_id))


def _letter_label(n: int) -> str:
    """0→A, 25→Z, 26→AA, 27→AB, …"""
    if n < 0:
        raise ValueError(f"node id must be non-negative, got {n}")
    s = ""
    n += 1
    while n > 0:
        n, rem = divmod(n - 1, 26)
        s = chr(ord("A") + rem) + s
    return s

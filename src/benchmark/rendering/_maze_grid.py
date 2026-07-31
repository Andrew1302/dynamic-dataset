"""Shared grid primitives for the maze disguise: ownership grid, seeds, painting."""

from __future__ import annotations

import networkx as nx
import numpy as np
from PIL import ImageDraw

_WALL = np.uint8(0)
_CORRIDOR = np.uint8(1)

_C_WALL = (20, 20, 20)
_C_CORRIDOR = (245, 241, 232)
_C_ENTRANCE = (88, 207, 118)
_C_EXIT = (235, 94, 94)
_C_NODE = (76, 142, 222)
_C_BORDER = (10, 10, 10)

_DIRS_2 = ((-2, 0), (2, 0), (0, -2), (0, 2))


def _pick_axis_offsets(
    H: int, W: int, block: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Per-row and per-column even offsets for aligned seed placement.

    All blocks in lattice row ``lr`` share fine-grid row ``1 + lr*step +
    row_off[lr]``; likewise for columns. With this alignment the corridor
    crossing a passable wall is a single straight line on a fixed fine row or
    column, which makes the seed the only branching point inside each block —
    the precondition for the seed-as-junction invariant in ``directed_maze``.
    """
    offsets = np.arange(0, block, 2, dtype=np.int32)
    return (
        offsets[rng.integers(0, len(offsets), size=H)],
        offsets[rng.integers(0, len(offsets), size=W)],
    )


def _build_ownership_grid(
    G: nx.Graph,
    positions: dict[int, tuple[int, int]],
    node_ids: list[int],
    H: int,
    W: int,
    step: int,
    block: int,
    edge_passable,
    row_off: np.ndarray,
    col_off: np.ndarray,
) -> tuple[np.ndarray, int]:
    """Build the fine ownership grid; return ``(owner, filler_id)``.

    Each cell is tagged with the node that owns it, ``filler_id`` for an empty
    lattice slot, or ``-1`` for a hard wall. The carver may only advance
    through cells with ``owner >= 0``, so corridor reachability between node
    seeds is decided here rather than by any later routing search.

    ``edge_passable(G, a, b)`` decides whether the wall between two adjacent
    node blocks opens. A passable wall opens at exactly **one** aligned cell,
    so each in-block stroke contains a single wall cell and gets an untied
    direction vote in the directed renderer.
    """
    fh = H * step + 1
    fw = W * step + 1
    node_idx = {n: i for i, n in enumerate(node_ids)}
    pos_to_node = {positions[n]: n for n in node_ids}
    FILLER = len(node_ids)

    owner = np.full((fh, fw), -1, dtype=np.int32)

    for lr in range(H):
        for lc in range(W):
            r0 = 1 + lr * step
            c0 = 1 + lc * step
            if (lr, lc) in pos_to_node:
                owner[r0 : r0 + block, c0 : c0 + block] = node_idx[pos_to_node[(lr, lc)]]
            else:
                owner[r0 : r0 + block, c0 : c0 + block] = FILLER

    for lc in range(W - 1):
        wall_c = (lc + 1) * step
        for lr in range(H):
            pa, pb = (lr, lc), (lr, lc + 1)
            a_node = pa in pos_to_node
            b_node = pb in pos_to_node
            r0 = 1 + lr * step
            if a_node and b_node:
                a, b = pos_to_node[pa], pos_to_node[pb]
                if edge_passable(G, a, b):
                    owner[r0 + int(row_off[lr]), wall_c] = node_idx[a]
            elif not a_node and not b_node:
                # Filler corridors merge across empty slots.
                owner[r0 : r0 + block, wall_c] = FILLER

    for lr in range(H - 1):
        wall_r = (lr + 1) * step
        for lc in range(W):
            pa, pb = (lr, lc), (lr + 1, lc)
            a_node = pa in pos_to_node
            b_node = pb in pos_to_node
            c0 = 1 + lc * step
            if a_node and b_node:
                a, b = pos_to_node[pa], pos_to_node[pb]
                if edge_passable(G, a, b):
                    owner[wall_r, c0 + int(col_off[lc])] = node_idx[a]
            elif not a_node and not b_node:
                owner[wall_r, c0 : c0 + block] = FILLER

    return owner, FILLER


def _place_seeds(
    positions: dict[int, tuple[int, int]],
    H: int,
    W: int,
    step: int,
    block: int,
    rng: np.random.Generator,
    row_off: np.ndarray,
    col_off: np.ndarray,
) -> tuple[dict[int, tuple[int, int]], list[tuple[int, int]]]:
    """One node seed per occupied lattice cell, one filler seed per empty cell.

    Node seeds use the aligned offsets so a corridor crossing a shared wall
    runs straight into both seeds. Filler seeds are random — filler regions are
    walled off from node regions, so their positions cannot leak reachability.
    """
    offsets = list(range(0, block, 2))
    pos_to_node = {p: n for n, p in positions.items()}

    seeds: dict[int, tuple[int, int]] = {}
    for n, (lr, lc) in positions.items():
        r0 = 1 + lr * step
        c0 = 1 + lc * step
        seeds[n] = (r0 + int(row_off[lr]), c0 + int(col_off[lc]))

    filler_seeds: list[tuple[int, int]] = []
    for lr in range(H):
        for lc in range(W):
            if (lr, lc) in pos_to_node:
                continue
            r0 = 1 + lr * step
            c0 = 1 + lc * step
            dr = offsets[int(rng.integers(0, len(offsets)))]
            dc = offsets[int(rng.integers(0, len(offsets)))]
            filler_seeds.append((r0 + dr, c0 + dc))

    return seeds, filler_seeds


def _paint_cell(
    draw: ImageDraw.ImageDraw,
    r: int,
    c: int,
    cell_px: int,
    color: tuple[int, int, int],
) -> None:
    x0, y0 = c * cell_px, r * cell_px
    draw.rectangle([x0, y0, x0 + cell_px - 1, y0 + cell_px - 1], fill=color)

"""Audit the direct (node-link) render for edge-occlusion validity.

Reproduces campaign-exact samples (same per-index seed formula as
dynamic-lmms-eval's prepare tool: ``seed = base + i*1000 + crc32(task)%1000``),
recomputes the render layout, and measures for every edge the clearance of its
drawn path (straight segment pre-fix, routed arc post-fix) to every
non-endpoint node. An edge whose path passes within the node-disc clearance is
"occluded" — visually absorbed by a node it does not touch, which makes the
image unsolvable (the F1 render bug).

Usage:
  .venv/Scripts/python tools/audit_direct_render.py --n 100
  .venv/Scripts/python tools/audit_direct_render.py --n 100 --render-dir out/ --render-first 12
"""
from __future__ import annotations

import argparse
import sys
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from benchmark.base import get_all_tasks  # noqa: E402
from benchmark.rendering import RenderConfig  # noqa: E402
from benchmark.rendering import plain_graph as pg  # noqa: E402

TASKS = ["shortest_path", "directed_connectivity", "coloring"]
DIFFS = ["easy", "medium", "hard"]


def sample_graph(task_name: str, i: int, base_seed: int, difficulty: str,
                 special_coloring: bool):
    task = get_all_tasks()[task_name]()
    seed = base_seed + i * 1000 + zlib.crc32(task_name.encode()) % 1000
    rng = np.random.default_rng(seed)
    extra = {}
    if special_coloring and task_name == "coloring":
        extra["target_chromatic"] = 2 + (i % 3)
    G = task.sample_graph(rng, difficulty, **extra)
    return task, G, seed


def audit_graph(G, weighted: bool):
    """Returns dict with hard/soft occlusion counts pre- and post-routing.

    hard = drawn path enters a non-endpoint node's disc (validity bug);
    soft = path passes within the readability clearance (quality).
    """
    min_dist = pg._MIN_NODE_DIST_WEIGHTED if weighted else pg._MIN_NODE_DIST
    figsize = pg._FIGSIZE_WEIGHTED if weighted else pg._FIGSIZE
    pos = pg._layout(G, min_dist=min_dist)
    radius = pg._node_radius_data(pos, figsize)
    soft_thr = pg._CLEARANCE_NODE_RADII * radius
    hard_thr = pg._HARD_OCCLUSION_RADII * radius
    pts = {n: np.asarray(pos[n], dtype=float) for n in G.nodes()}

    out = dict(edges=G.number_of_edges(), hard_pre=0, soft_pre=0,
               hard_post=0, soft_post=0)
    rads = pg._route_edges(G, pos, figsize)
    for u, v in G.edges():
        others = np.array([p for n, p in pts.items() if n not in (u, v)])
        pre = pg._path_clearance(pg._arc3_points(pts[u], pts[v], 0.0), others)
        post = pg._path_clearance(
            pg._arc3_points(pts[u], pts[v], rads[(u, v)]), others)
        out["hard_pre"] += pre < hard_thr
        out["soft_pre"] += pre < soft_thr
        out["hard_post"] += post < hard_thr
        out["soft_post"] += post < soft_thr
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=100, help="samples per task x difficulty")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--special-coloring", action="store_true", default=True)
    ap.add_argument("--render-dir", type=Path, default=None)
    ap.add_argument("--render-first", type=int, default=0,
                    help="render the first K samples per cell into --render-dir")
    args = ap.parse_args()

    print(f"{'task':24s} {'diff':7s} {'edges':>6s} "
          f"{'hardE_pre':>9s} {'%img_hpre':>9s} {'hardE_post':>10s} {'%img_hpost':>10s} "
          f"{'softE_post':>10s} {'%img_spost':>10s}")
    total_hard_post = 0
    for task_name in TASKS:
        weighted = task_name == "shortest_path"
        for diff in DIFFS:
            agg = dict(edges=0, hard_pre=0, hard_post=0, soft_post=0,
                       img_hpre=0, img_hpost=0, img_spost=0)
            for i in range(args.n):
                task, G, seed = sample_graph(
                    task_name, i, args.seed, diff, args.special_coloring)
                r = audit_graph(G, weighted)
                agg["edges"] += r["edges"]
                agg["hard_pre"] += r["hard_pre"]
                agg["hard_post"] += r["hard_post"]
                agg["soft_post"] += r["soft_post"]
                agg["img_hpre"] += r["hard_pre"] > 0
                agg["img_hpost"] += r["hard_post"] > 0
                agg["img_spost"] += r["soft_post"] > 0
                if args.render_dir and i < args.render_first:
                    args.render_dir.mkdir(parents=True, exist_ok=True)
                    img = task.render_direct(G, RenderConfig())
                    img.save(args.render_dir / f"{task_name}_{diff}_{i:03d}.png")
            total_hard_post += agg["hard_post"]
            print(f"{task_name:24s} {diff:7s} {agg['edges']:6d} "
                  f"{agg['hard_pre']:9d} {100*agg['img_hpre']/args.n:8.1f}% "
                  f"{agg['hard_post']:10d} {100*agg['img_hpost']/args.n:9.1f}% "
                  f"{agg['soft_post']:10d} {100*agg['img_spost']/args.n:9.1f}%")
    print(f"\nresidual HARD-occluded edges post-fix: {total_hard_post}")
    return 0 if total_hard_post == 0 else 1


if __name__ == "__main__":
    sys.exit(main())

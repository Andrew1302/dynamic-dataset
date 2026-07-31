"""Audit: how often does the DEPLOYED renderer occlude a shortest_path answer-edge?

For N sampled sp graphs per difficulty, render exactly as render_direct does,
then for every adjacency edge (u,v) check — using the renderer's OWN assigned
arc curvature (rads from _route_edges) — whether the drawn path passes within
the HARD-occlusion threshold of a foreign node (i.e. runs through/behind it and
is effectively invisible or mis-attributable).

Reports per difficulty:
  * graphs with >=1 HARD-occluded edge (any edge)  -> ambiguous image
  * graphs where the MIN-WEIGHT PATH uses a HARD-occluded edge -> answer
    literally underivable from the image (the flag that matters)

Dumps the K worst graphs to PNG + adjacency for human review.

  .venv/Scripts/python tools/audit_sp_edge_visibility.py --per-diff 60 --dump 8 --out <dir>
"""
from __future__ import annotations
import argparse, sys, heapq, zlib
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from benchmark.base import get_all_tasks
from benchmark.rendering import RenderConfig, format_adjacency_list
from benchmark.rendering import plain_graph as pg

DIFFS = ["easy", "medium", "hard"]


def dijkstra_path_edges(G):
    src, sink = G.graph["source"], G.graph["sink"]
    dist = {src: 0}; prev = {}
    pq = [(0, src)]
    while pq:
        d, u = heapq.heappop(pq)
        if u == sink:
            break
        if d > dist.get(u, 1e18):
            continue
        for v in G.successors(u):
            w = G[u][v].get("weight", 1)
            nd = d + w
            if nd < dist.get(v, 1e18):
                dist[v] = nd; prev[v] = u
                heapq.heappush(pq, (nd, v))
    # reconstruct
    edges = set()
    if sink in prev or sink == src:
        cur = sink
        while cur in prev:
            edges.add((prev[cur], cur)); cur = prev[cur]
    return edges, dist.get(sink)


def occluded_edges(G):
    """Return set of edges whose DRAWN path (with routed rad) is HARD-occluded."""
    figsize = pg._FIGSIZE_WEIGHTED
    min_dist = pg._MIN_NODE_DIST_WEIGHTED
    pos = pg._layout(G, min_dist=min_dist)
    radius = pg._node_radius_data(pos, figsize)
    hard_thr = pg._HARD_OCCLUSION_RADII * radius
    pts = {n: np.asarray(pos[n], dtype=float) for n in G.nodes()}
    rads = pg._route_edges(G, pos, figsize)
    bad = set()
    for u, v in G.edges():
        others = np.array([p for n, p in pts.items() if n not in (u, v)])
        if others.size == 0:
            continue
        c = pg._path_clearance(pg._arc3_points(pts[u], pts[v], rads[(u, v)]), others)
        if c < hard_thr:
            bad.add((u, v))
    return bad


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-diff", type=int, default=60)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dump", type=int, default=8)
    ap.add_argument("--out", type=Path, default=Path("remote_results_audit_sp"))
    args = ap.parse_args()

    task = get_all_tasks()["shortest_path"]()
    args.out.mkdir(parents=True, exist_ok=True)
    print(f"{'diff':8s} {'graphs':>6s} {'any_occl':>9s} {'path_occl':>10s} "
          f"{'%any':>6s} {'%path_unsolvable':>16s}")
    worst = []  # (num_occ, diff, i, G)
    for diff in DIFFS:
        n_any = n_path = 0
        salt = zlib.crc32("shortest_path".encode("utf-8")) % 1000
        for i in range(args.per_diff):
            rng = np.random.default_rng(args.seed + i * 1000 + salt)
            G = task.sample_graph(rng, diff)
            bad = occluded_edges(G)
            path_edges, total = dijkstra_path_edges(G)
            has_any = len(bad) > 0
            has_path = len(bad & path_edges) > 0
            n_any += has_any
            n_path += has_path
            if has_path:
                heapq.heappush(worst, (-len(bad & path_edges), f"{diff}_{i}", diff, i))
        print(f"{diff:8s} {args.per_diff:6d} {n_any:9d} {n_path:10d} "
              f"{100*n_any/args.per_diff:5.1f}% {100*n_path/args.per_diff:15.1f}%")

    # dump worst offenders with occluded path-edge
    dumped = 0
    seen = set()
    tmp = list(worst)
    heapq.heapify(tmp)
    while tmp and dumped < args.dump:
        neg, tag, diff, i = heapq.heappop(tmp)
        if tag in seen:
            continue
        seen.add(tag)
        salt = zlib.crc32("shortest_path".encode("utf-8")) % 1000
        rng = np.random.default_rng(args.seed + i * 1000 + salt)
        G = task.sample_graph(rng, diff)
        bad = occluded_edges(G)
        path_edges, total = dijkstra_path_edges(G)
        img = task.render_direct(G, RenderConfig())
        d = args.out / f"{tag}"
        d.mkdir(exist_ok=True)
        img.save(d / "image.png")
        (d / "adjacency.txt").write_text(
            format_adjacency_list(G, "numeric")
            + f"\n\nsource={G.graph['source']} sink={G.graph['sink']} GT_min_weight={total}\n"
            + f"shortest_path_edges={sorted(path_edges)}\n"
            + f"HARD_occluded_edges={sorted(bad)}\n"
            + f"OCCLUDED_ON_PATH={sorted(bad & path_edges)}\n", encoding="utf-8")
        dumped += 1
    print(f"\ndumped {dumped} worst graphs (occluded edge on shortest path) to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

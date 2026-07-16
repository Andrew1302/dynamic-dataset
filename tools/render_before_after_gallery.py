"""Before/after gallery for the direct-render occlusion fix (F1) + map fix (F5).

Renders the SAME campaign-exact graphs (seed = base + i*1000 + crc32(task)%1000,
special-coloring chi = 2+(i%3)) twice: with the pre-fix renderer and the fixed
working-tree renderer. The pre-fix modules are untracked snapshots of the last
pre-fix commit (764e7db), materialised once via
  git show 764e7db:src/benchmark/rendering/plain_graph.py > src/benchmark/rendering/plain_graph_legacy.py
  git show 764e7db:src/benchmark/rendering/latin_america_map.py > src/benchmark/rendering/latin_america_map_legacy.py
Per sample:

    <out>/<task>/<difficulty>/i_###/
        before.png        pre-fix render (exact old code)
        after.png         fixed render
        compare.png       side-by-side (before | after)
        adjacency.txt     ground-truth adjacency list (+weights where relevant)
        audit.txt         per-edge clearance report: which edges the audit
                          flagged as hard/soft-occluded pre-fix, chosen arc
                          curvature post-fix, and post-fix clearances

Also renders --maps-per-diff sp disguise maps per difficulty (before/after).
A root _index.tsv lists every sample with its pre/post flag counts so flagged
samples are easy to pull up for hand-inspection.

Usage:
  .venv/Scripts/python tools/render_before_after_gallery.py --per-task 100 --out <dir>
"""
from __future__ import annotations

import argparse
import sys
import zlib
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from benchmark.base import get_all_tasks  # noqa: E402
from benchmark.rendering import RenderConfig, format_adjacency_list  # noqa: E402
from benchmark.rendering import plain_graph as new_pg  # noqa: E402
from benchmark.rendering import plain_graph_legacy as old_pg  # noqa: E402
from benchmark.rendering import latin_america_map_legacy as old_map  # noqa: E402

DIFFS = ["easy", "medium", "hard"]


def sample_graph(task_name, i, base_seed, difficulty):
    task = get_all_tasks()[task_name]()
    seed = base_seed + i * 1000 + zlib.crc32(task_name.encode()) % 1000
    rng = np.random.default_rng(seed)
    extra = {}
    if task_name == "coloring":
        extra["target_chromatic"] = 2 + (i % 3)
    return task, task.sample_graph(rng, difficulty, **extra), seed


def render_old(task_name, G):
    """Pre-fix direct render, mirroring each task's render_direct args."""
    if task_name == "shortest_path":
        hl = {G.graph["source"]: "#1D9E75", G.graph["sink"]: "#C2185B"}
        return old_pg.render_graph(G, highlights=hl, arrowsize=22, weighted=True)
    if task_name == "directed_connectivity":
        hl = {G.graph["entrance"]: "#58CF76", G.graph["exit"]: "#EB5E5E"}
        return old_pg.render_graph(G, highlights=hl, arrowsize=22)
    return old_pg.render_graph(G)


def edge_report(G, weighted):
    """Per-edge audit detail with the NEW module's geometry (layout is the
    new one for post metrics, the legacy layout for pre metrics)."""
    figsize = new_pg._FIGSIZE_WEIGHTED if weighted else new_pg._FIGSIZE
    min_dist = (new_pg._MIN_NODE_DIST_WEIGHTED if weighted
                else new_pg._MIN_NODE_DIST)

    def metrics(pg_mod, routed):
        pos = pg_mod._layout(G, min_dist=min_dist)
        radius = new_pg._node_radius_data(pos, figsize)
        hard_thr = new_pg._HARD_OCCLUSION_RADII * radius
        soft_thr = new_pg._CLEARANCE_NODE_RADII * radius
        pts = {n: np.asarray(pos[n], dtype=float) for n in G.nodes()}
        rads = (new_pg._route_edges(G, pos, figsize) if routed
                else {e: 0.0 for e in G.edges()})
        rows = []
        for u, v in G.edges():
            others = np.array([p for n, p in pts.items() if n not in (u, v)])
            c = new_pg._path_clearance(
                new_pg._arc3_points(pts[u], pts[v], rads[(u, v)]), others)
            flag = "HARD" if c < hard_thr else ("soft" if c < soft_thr else "ok")
            rows.append((u, v, rads[(u, v)], c, flag))
        return rows, hard_thr, soft_thr

    pre_rows, hard_thr, soft_thr = metrics(old_pg, routed=False)
    post_rows, _, _ = metrics(new_pg, routed=True)
    lines = [
        f"thresholds (data units): HARD < {hard_thr:.4f} (node-disc entry), "
        f"soft < {soft_thr:.4f} (readability)",
        "",
        f"{'edge':>9s} | PRE-fix (legacy layout, straight): clearance flag | "
        f"POST-fix: rad clearance flag",
    ]
    pre_hard = post_hard = 0
    for (u, v, _r0, c0, f0), (_, _, r1, c1, f1) in zip(pre_rows, post_rows):
        pre_hard += f0 == "HARD"
        post_hard += f1 == "HARD"
        lines.append(f"{u:>4d}->{v:<4d} | {c0:8.4f} {f0:4s} | "
                     f"rad={r1:+.2f} {c1:8.4f} {f1}")
    lines.append("")
    lines.append(f"pre-fix HARD-occluded edges: {pre_hard} | post-fix: {post_hard}")
    return "\n".join(lines), pre_hard, post_hard


def side_by_side(a: Image.Image, b: Image.Image) -> Image.Image:
    h = 700
    a = a.convert("RGB").resize((int(a.width * h / a.height), h))
    b = b.convert("RGB").resize((int(b.width * h / b.height), h))
    pad, head = 8, 34
    out = Image.new("RGB", (a.width + b.width + 3 * pad, h + head + 2 * pad), "white")
    d = ImageDraw.Draw(out)
    d.text((pad + a.width // 2 - 30, 8), "BEFORE", fill="#C2185B")
    d.text((2 * pad + a.width + b.width // 2 - 26, 8), "AFTER", fill="#1D9E75")
    out.paste(a, (pad, head))
    out.paste(b, (2 * pad + a.width, head))
    d.line([(pad + a.width + pad // 2, head), (pad + a.width + pad // 2, head + h)],
           fill="#999999", width=1)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--per-task", type=int, default=100,
                    help="samples per task, split across difficulties")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--maps-per-diff", type=int, default=10)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    per_diff = [args.per_task // 3 + (1 if k < args.per_task % 3 else 0)
                for k in range(3)]
    index = ["task\tdifficulty\ti\tn_edges\tpre_hard\tpost_hard\tpath"]

    for task_name in ["shortest_path", "directed_connectivity", "coloring"]:
        weighted = task_name == "shortest_path"
        for diff, n_diff in zip(DIFFS, per_diff):
            for i in range(n_diff):
                task, G, seed = sample_graph(task_name, i, args.seed, diff)
                d = args.out / task_name / diff / f"i_{i:03d}"
                d.mkdir(parents=True, exist_ok=True)
                before = render_old(task_name, G)
                after = task.render_direct(G, RenderConfig())
                before.save(d / "before.png")
                after.save(d / "after.png")
                side_by_side(before, after).save(d / "compare.png")
                (d / "adjacency.txt").write_text(
                    format_adjacency_list(G, "numeric") + "\n", encoding="utf-8")
                report, pre_hard, post_hard = edge_report(G, weighted)
                (d / "audit.txt").write_text(report + "\n", encoding="utf-8")
                index.append(f"{task_name}\t{diff}\t{i}\t{G.number_of_edges()}"
                             f"\t{pre_hard}\t{post_hard}\t{d.as_posix()}")
            print(f"[gallery] {task_name}/{diff}: {n_diff} pairs done", flush=True)

    # sp disguise maps, before/after
    task = get_all_tasks()["shortest_path"]()
    for diff in DIFFS:
        for i in range(args.maps_per_diff):
            _, G, seed = sample_graph("shortest_path", i, args.seed, diff)
            d = args.out / "shortest_path_map" / diff / f"i_{i:03d}"
            d.mkdir(parents=True, exist_ok=True)
            before = old_map.build_latin_america_map(G, seed=seed).render()
            after = task.disguise(G, seed, RenderConfig()).render()
            before.save(d / "before.png")
            after.save(d / "after.png")
            side_by_side(before, after).save(d / "compare.png")
            (d / "adjacency.txt").write_text(
                format_adjacency_list(G, "numeric") + "\n", encoding="utf-8")
        print(f"[gallery] shortest_path_map/{diff}: {args.maps_per_diff} pairs done",
              flush=True)

    (args.out / "_index.tsv").write_text("\n".join(index) + "\n", encoding="utf-8")
    (args.out / "_README.txt").write_text(
        "Before/after gallery for the direct-render occlusion fix (F1) and the\n"
        "sp disguise-map attribution fix (F5). SAME graphs as the campaigns\n"
        "(seed = 42 + i*1000 + crc32(task)%1000; coloring chi = 2+(i%3)).\n\n"
        "  before.png  = pre-fix renderer (exact git-HEAD code)\n"
        "  after.png   = fixed renderer (working tree)\n"
        "  compare.png = side-by-side\n"
        "  adjacency.txt = ground truth to check either image against\n"
        "  audit.txt   = per-edge clearances: which edges were HARD-occluded\n"
        "                (path enters a foreign node disc) pre-fix, and the\n"
        "                arc + clearance each got post-fix\n\n"
        "_index.tsv: every sample with pre/post HARD counts — filter pre_hard>0\n"
        "to hand-check the corrected cases, pre_hard=0 to check for regressions.\n",
        encoding="utf-8")
    print(f"[gallery] index + README written under {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

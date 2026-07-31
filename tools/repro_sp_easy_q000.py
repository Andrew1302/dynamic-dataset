"""Reproduce the exact campaign graph for sp/easy/q_000 and check edge 1->4.

Ground truth (from adj-tier prompt, same seed):
  0->1(6), 1->2(6), 1->4(8), 2->3(5), 3->4(9)  ; source=0 sink=4 ; GT min = 14 (0->1->4)
The fetched IMAGE showed only 0->1->2->3->4 (sum 26); edge 1->4 absent.
"""
import sys
from pathlib import Path
import numpy as np
import networkx as nx

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from benchmark.rendering import RenderConfig
from benchmark.rendering import plain_graph as pg
from benchmark.base import get_all_tasks

G = nx.DiGraph()
edges = [(0, 1, 6), (1, 2, 6), (1, 4, 8), (2, 3, 5), (3, 4, 9)]
for u, v, w in edges:
    G.add_edge(u, v, weight=w)
G.graph["source"] = 0
G.graph["sink"] = 4

figsize = pg._FIGSIZE_WEIGHTED
min_dist = pg._MIN_NODE_DIST_WEIGHTED
pos = pg._layout(G, min_dist=min_dist)
radius = pg._node_radius_data(pos, figsize)
hard_thr = pg._HARD_OCCLUSION_RADII * radius
soft_thr = pg._CLEARANCE_NODE_RADII * radius
pts = {n: np.asarray(pos[n], float) for n in G.nodes()}
rads = pg._route_edges(G, pos, figsize)

print("node positions:")
for n in sorted(G.nodes()):
    print(f"  {n}: ({pos[n][0]:.3f}, {pos[n][1]:.3f})")
print(f"\nhard_thr={hard_thr:.4f} soft_thr={soft_thr:.4f} node_radius={radius:.4f}")
print("\nper-edge routing + clearance:")
for u, v in G.edges():
    others = np.array([p for n, p in pts.items() if n not in (u, v)])
    c = pg._path_clearance(pg._arc3_points(pts[u], pts[v], rads[(u, v)]), others)
    flag = "HARD-OCCLUDED" if c < hard_thr else ("soft" if c < soft_thr else "ok")
    print(f"  {u}->{v}: rad={rads[(u,v)]:+.3f}  clearance={c:.4f}  {flag}")

# does the layout make 0,1,2,3,4 collinear? check x-spread
xs = [pos[n][0] for n in sorted(G.nodes())]
print(f"\nx coords: {[f'{x:.3f}' for x in xs]}  (collinear if ~all equal)")

# render it exactly as the sp task does and save
task = get_all_tasks()["shortest_path"]()
img = task.render_direct(G, RenderConfig())
out = Path(__file__).resolve().parents[1].parent / "dynamic-lmms-eval" / "remote_results" / "_inspect" / "audit_sp" / "REPRO_easy_q000.png"
out.parent.mkdir(parents=True, exist_ok=True)
img.save(out)
print(f"\nsaved render -> {out}")

"""Build human-review cards for shortest-path DISGUISE (Latin-America map) cells.

For each selected (cell, doc_id): composite
  [ the exact map the model saw | a readable node-link key of the true graph |
    a text panel: edges+weights, source->sink, GOLD PATH+cost, model answer+score ]

Purpose: judge whether sp-disguise's ~0-2% floor is a FAITHFUL-but-hard task or an
encoding flaw (missing edges/weights, unidentifiable start/end, untraceable path).

Graph regeneration is campaign-exact: seed = 42 + doc_id*1000 + crc32(task)%1000,
validated by solve(G)==stored target. Maps are read from the fetched *.images/ dirs.
"""
from __future__ import annotations
import sys, zlib, json
from pathlib import Path
import numpy as np
import networkx as nx
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from benchmark.base import get_all_tasks
from benchmark.rendering import RenderConfig

RESULTS = Path(r"C:/Users/Andrew/Msc/dynamic-lmms-eval/remote_results/10_standard/shortest_path/disguise")
OUT = Path(r"C:/Users/Andrew/Msc/dynamic-lmms-eval/remote_results/_inspect/sp_disguise_verify")
OUT.mkdir(parents=True, exist_ok=True)
SALT = zlib.crc32(b"shortest_path") % 1000
task = get_all_tasks()["shortest_path"]()

# (cell file stem, difficulty, model label)
CELLS = {
    "internvl_easy":  ("easy",   "InternVL"),
    "qwen_medium":    ("medium", "Qwen"),
    "gemma_medium":   ("medium", "Gemma"),
    "internvl_hard":  ("hard",   "InternVL"),
}


def load(stem):
    return [json.loads(l) for l in (RESULTS / f"{stem}.jsonl").open(encoding="utf-8") if l.strip()]


def mono(sz):
    for n in ("consola.ttf", "DejaVuSansMono.ttf", "cour.ttf"):
        try:
            return ImageFont.truetype(n, sz)
        except Exception:
            continue
    return ImageFont.load_default()


def graph_for(doc_id, difficulty):
    seed = 42 + doc_id * 1000 + SALT
    G = task.sample_graph(np.random.default_rng(seed), difficulty)
    return G, seed


def gold_path(G):
    s, t = G.graph["source"], G.graph["sink"]
    try:
        p = nx.shortest_path(G, s, t, weight="weight")
        c = nx.shortest_path_length(G, s, t, weight="weight")
        return p, c
    except nx.NetworkXNoPath:
        return None, None


def text_panel(G, rec, model, w=520, h=760):
    im = Image.new("RGB", (w, h), "white")
    d = ImageDraw.Draw(im)
    f = mono(15); fb = mono(17)
    s, t = G.graph["source"], G.graph["sink"]
    p, c = gold_path(G)
    ans = rec.get("filtered_resps"); ans = ans[0] if isinstance(ans, list) and ans else ans
    score = (rec.get("accuracy") or {}).get("score")
    y = 12
    def line(txt, font=f, fill="black"):
        nonlocal y
        d.text((12, y), txt, font=font, fill=fill); y += font.size + 5
    line(f"doc {rec['doc_id']}  ({model}, {G.graph.get('n_vertices')}V/{G.graph.get('n_edges')}E)", fb)
    line(f"source(start)={s}   sink(end)={t}", fb, "#1D6F4E")
    y += 4
    line("directed edges (u -> v : weight):")
    for u, v, dd in sorted(G.edges(data=True)):
        line(f"   {u} -> {v}  :  {dd.get('weight')}")
    y += 4
    if p is not None:
        line("GOLD shortest path:", fb, "#0033AA")
        line("   " + " -> ".join(map(str, p)), fb, "#0033AA")
        line(f"   total cost = {c}", fb, "#0033AA")
    else:
        line("GOLD: NO PATH", fb, "red")
    y += 8
    line(f"target (stored)  = {rec.get('target')}", fb)
    line(f"model answer     = {ans}", fb, "#AA0000" if score == 0 else "#0A0")
    line(f"score            = {score}", fb, "#AA0000" if score == 0 else "#0A0")
    return im


def build(stem, doc_ids):
    difficulty, model = CELLS[stem]
    recs = load(stem)
    imgdir = RESULTS / f"{stem}.images"
    cards = []
    for doc_id in doc_ids:
        rec = recs[doc_id]
        G, seed = graph_for(doc_id, difficulty)
        assert str(task.solve(G)) == str(rec["target"]), f"identity fail doc {doc_id}"
        # the exact map the model saw
        mp = Image.open(imgdir / f"{doc_id:06d}.png").convert("RGB")
        # readable node-link key of the true graph
        key = task.render_direct(G, RenderConfig()).convert("RGB")
        # normalize heights
        H = 760
        def fit(im):
            r = H / im.height
            return im.resize((max(1, int(im.width * r)), H))
        mp, key = fit(mp), fit(key)
        panel = text_panel(G, rec, model)
        card = Image.new("RGB", (mp.width + key.width + panel.width + 30, H), "white")
        x = 0
        for im in (mp, key, panel):
            card.paste(im, (x, 0)); x += im.width + 10
        # header strip labels
        d = ImageDraw.Draw(card); fb = mono(16)
        d.text((6, 4), "MAP shown to model", font=fb, fill="#8800AA")
        d.text((mp.width + 16, 4), "true graph (node-link key)", font=fb, fill="#008888")
        out = OUT / f"{stem}_doc{doc_id:03d}.png"
        card.save(out)
        cards.append(out)
        print(f"[card] {out.name}  gold={gold_path(G)[1]}  model={rec.get('filtered_resps')}  score={(rec.get('accuracy') or {}).get('score')}")
    return cards


if __name__ == "__main__":
    plan = {
        "internvl_easy": [0, 1, 4, 7],
        "qwen_medium":   [0, 3, 8],
        "gemma_medium":  [0, 3, 8],
        "internvl_hard": [0, 2, 5],
    }
    for stem, ids in plan.items():
        build(stem, ids)
    print(f"\n[done] cards in {OUT}")

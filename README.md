# Dynamic Graph-Disguise Benchmark

Every question is generated on the fly, so a model never sees a memorised
instance. Each generation produces the **same graph problem in two views** that
share one ground-truth answer:

- **direct** — a node-link diagram, stated in graph-theoretic terms;
- **disguise** — the same graph as a map, a maze, or a road trip, stated in
  everyday terms.

Comparing a model's accuracy across the two views separates graph reasoning from
familiarity with graph notation.

## Setup

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

## Generating benchmark pairs

```bash
# 3 samples per task, PNGs + prompts + answers
uv run python -m src.benchmark.demo

# 18 samples (3 tasks x 3 difficulties x 2), 2-per-page report.pdf,
# and assets/ with one PDF per image — ready for \includegraphics{}
uv run python -m src.benchmark.demo --demo -o out/demo

# opt out of balanced coloring (χ falls where it may — see below)
uv run python -m src.benchmark.demo --unbalanced-coloring
```

Each sample writes five flat files into `--output-dir`:

```
sample_{i}_{task}_direct.png            sample_{i}_{task}_direct_prompt.txt
sample_{i}_{task}_disguise.png          sample_{i}_{task}_disguise_prompt.txt
sample_{i}_{task}_answer.txt
```

`--pdf` adds `report.pdf`; `--assets` adds `assets/sample_{i}_{task}_{difficulty}_{view}.pdf`.

## Reproducing the paper's samples

Generation is fully deterministic in `--seed`. The CLI advances seeds as
`seed = --seed + i` over the flattened sample plan, whereas the paper's
evaluation campaign drew each sample independently as:

```
seed_i = 42 + i * 1000 + crc32(task_name.encode()) % 1000
```

Feeding that value to `BenchmarkTask.generate(seed=...)` reproduces the paper's
images and answers exactly. For `coloring`, also pass the χ target the campaign
planted on sample `i` — the library's `target_chromatic` has no default, so a
direct call must state it (the CLI does this for you):

```python
import zlib
from src.benchmark import get_task

name = "coloring"                       # or shortest_path / directed_connectivity
task = get_task(name)()
seed = 42 + i * 1000 + zlib.crc32(name.encode()) % 1000
extra = {"target_chromatic": 2 + (i % 3)} if name == "coloring" else {}
sample = task.generate(seed=seed, difficulty="medium", **extra)
```

## Tasks

| Task | Direct view | Disguise | Answer |
| --- | --- | --- | --- |
| `coloring` | Minimum colors so no two adjacent nodes share one | Political map — minimum colors so no two neighbouring regions match | Integer (χ) |
| `directed_connectivity` | Is there a directed path from u to v? | Maze whose corridors carry one-way arrows | `Yes` / `No` |
| `shortest_path` | Minimum-weight path total, source to sink | Latin America road trip — minimum total driving hours | Integer |

Every disguise is faithful by construction, not by approximation: map regions
share a border **iff** their nodes are adjacent, and maze reachability matches
`nx.has_path` exactly.

Difficulty sets graph size — `coloring` 5–7 / 8–10 / 11–14 nodes,
`shortest_path` 3–5 / 6–8 / 9–12, `directed_connectivity` a 3×3 / 4×4 / 5×5
lattice blob.

## Flags

| Flag | Purpose |
| --- | --- |
| `--tasks ...` | Subset of tasks. Default: all. |
| `--difficulty {easy,medium,hard}` | Difficulty for the plain loop. |
| `-n / --num-samples N` | Samples per task. |
| `--samples-per-difficulty N` | N samples of *each* difficulty, per task. Overrides `-n`. |
| `-o / --output-dir DIR` | Output directory. Default `out/benchmark`. |
| `--seed S` | Base RNG seed. Default 42. |
| `--pdf` | Also write `report.pdf`. |
| `--two-per-page` | Two questions per PDF page. Implies `--pdf`. |
| `--assets` | Per-image PDFs in `<output-dir>/assets/`. |
| `--asset-dpi DPI` | Raster DPI for the maze PDF. Default 220. |
| `--demo` | Preset: 3 tasks x 3 difficulties x 2 samples, `--pdf --two-per-page --assets`. |
| `--label-style {numeric,letters,none}` | Node labels on the direct image. |
| `--node-color HEX` | Default node fill. |
| `--edge-style {straight,curved}` | Edge style for weighted graphs. |
| `--include-adjacency-list` | Append a text adjacency list to the prompts. |
| `--unbalanced-coloring` | Turn *off* balanced coloring (see below). |
| `--chromatic-values` | χ targets cycled across coloring samples. Default `2,3,4`. |
| `--constraint {nodes,edges}` + `--constraint-values` | Sweep a size axis; writes `manifest.jsonl`. |

## Balanced coloring (on by default)

A full Delaunay triangulation always contains a triangle (χ ≥ 3) and is planar
(χ ≤ 4), and it concentrates hard on 4 — measured over 200 samples per cell,
**95.5% at hard** and 76.5% at medium. A model that always answers "4" scores
that well without reasoning at all.

The generator therefore **constrains generation by default** so χ cycles
`2 → 3 → 4` across coloring samples, giving an exactly uniform answer
distribution. It is built by construction, never by rejection-sampling graphs
until χ matches. The kept graph is always a subgraph of the triangulation, so
the Voronoi map stays faithful; non-adjacent regions are separated by open water
rather than sharing a border. Node count is drawn from the same preset for every
target, so it does not leak the answer. This matches how the paper's evaluation
sets were generated.

`--chromatic-values` picks the target set. There is no target of 5: by the
four-colour theorem, no faithful planar map ever needs a fifth colour.

`--unbalanced-coloring` restores the unconstrained behaviour (full triangulation,
χ wherever it lands). Only use it to reproduce the concentrated distribution
described above; it is not the evaluation setting.

*Known property, not a bug:* fewer colours inherently permit fewer planar edges
(≤ 2n−4 bipartite vs ≤ 3n−6 for a triangulation), so edge count weakly correlates
with the answer. The construction maximises kept edges per target to dampen this.
The residual signal is a property of planar coloring itself.

## Vector vs. raster PDFs

Three of the four renderers are matplotlib-based and emit true vector PDFs. The
`directed_connectivity` disguise (maze) draws with PIL primitives, so its asset
is a high-DPI raster wrapped in a PDF container — fine for `\includegraphics{}`
and print, but its text is not selectable.

## Layout

```
src/benchmark/
├── base.py            # BenchmarkTask contract + registry
├── demo.py            # CLI
├── graph_sampling.py  # random graph factories, chromatic number
├── report.py          # PDF aggregation
├── ablations_report.py# single-PDF overview of every ablation
├── rendering/         # plain_graph, map_coloring, latin_america_map, directed_maze
└── tasks/             # coloring, directed_connectivity, shortest_path
tests/test_render_config_smoke.py
```

## Adding a task

Subclass `BenchmarkTask`, set `name`, and implement `sample_graph`, `solve`,
`direct_prompt`, `render_direct`, `disguise_prompt`, and `disguise`. Setting a
non-empty `name` auto-registers the class; import the module in
`src/benchmark/tasks/__init__.py` so registration runs.

## Development

```bash
uv run ruff check .                                          # lint
PYTHONPATH=. uv run python tests/test_render_config_smoke.py # smoke test
```

## License

MIT — see [LICENSE](LICENSE).

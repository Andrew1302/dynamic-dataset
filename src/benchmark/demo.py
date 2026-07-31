"""CLI entry point: generate benchmark samples and write five artifacts each.

Sweep mode (``--constraint nodes|edges``) generates many samples per target
value with the other axis left free, dumping per-sample metadata to
``manifest.jsonl`` for downstream binning. See the README for flags and output
layout.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np

from .base import Sample, get_all_tasks, get_task
from .rendering import RenderConfig
from .report import build_pdf, build_pdf_compact

_DEMO_TASKS: tuple[str, ...] = ("coloring", "directed_connectivity", "shortest_path")
_DEMO_DIFFICULTIES: tuple[str, ...] = ("easy", "medium", "hard")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    all_task_names = sorted(get_all_tasks().keys())
    parser = argparse.ArgumentParser(description="Graph-disguise benchmark generator.")
    parser.add_argument(
        "--tasks",
        nargs="+",
        default=all_task_names,
        choices=all_task_names,
        help="Subset of tasks to run. Default: all.",
    )
    parser.add_argument(
        "--difficulty",
        choices=["easy", "medium", "hard"],
        default="easy",
    )
    parser.add_argument("-n", "--num-samples", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("-o", "--output-dir", default="out/benchmark")
    parser.add_argument("--pdf", action="store_true", help="Also produce report.pdf.")

    # Presentation / LaTeX-friendly demo mode.
    parser.add_argument(
        "--demo",
        action="store_true",
        help=(
            "Convenience preset: 3 tasks (coloring, directed_connectivity, "
            "shortest_path), 2 samples per difficulty (= 6 per task, "
            "18 total), 2-per-page report.pdf, and assets/ folder of "
            "per-image PDFs. Equivalent to --samples-per-difficulty 2 "
            "--two-per-page --assets --pdf with the demo task set."
        ),
    )
    parser.add_argument(
        "--samples-per-difficulty",
        type=int,
        default=None,
        help=(
            "Generate N samples for each of easy / medium / hard for "
            "every selected task. Overrides -n / --difficulty. Default "
            "when --demo is set: 2."
        ),
    )
    parser.add_argument(
        "--assets",
        action="store_true",
        help=(
            "Also write a per-image PDF for every direct and disguise "
            "view into <output-dir>/assets/. Matplotlib-backed "
            "renderers produce vector PDFs; the directed-maze renderer "
            "produces a raster image wrapped in PDF."
        ),
    )
    parser.add_argument(
        "--two-per-page",
        action="store_true",
        help=(
            "Pack two questions per PDF page in report.pdf. Implies "
            "--pdf."
        ),
    )
    parser.add_argument(
        "--asset-dpi",
        type=int,
        default=220,
        help=(
            "DPI for PIL-based renderers (currently directed_maze) when "
            "wrapping their PNG output in a PDF container."
        ),
    )

    # Rendering knobs (ablation axes).
    parser.add_argument(
        "--label-style",
        choices=["numeric", "letters", "none"],
        default="numeric",
        help="Node-label style on the direct-view image.",
    )
    parser.add_argument(
        "--node-color",
        default="#AED6F1",
        help="Default node fill colour (hex). Highlights are unaffected.",
    )
    parser.add_argument(
        "--edge-style",
        choices=["straight", "curved"],
        default="straight",
        help="Edge style for weighted graphs. Unweighted graphs are always straight.",
    )
    parser.add_argument(
        "--include-adjacency-list",
        action="store_true",
        help="Append a text adjacency list to the direct-view prompt.",
    )

    # Sweep mode.
    parser.add_argument(
        "--constraint",
        choices=["nodes", "edges"],
        default=None,
        help="Sweep over this axis. When set, --difficulty and -n are ignored.",
    )
    parser.add_argument(
        "--constraint-values",
        default=None,
        help=(
            "Values to sweep. Either LO..HI[:STEP] (e.g. '5..14' or "
            "'4..20:2') or a comma-separated list (e.g. '5,8,11,14')."
        ),
    )
    parser.add_argument(
        "--samples-per-value",
        type=int,
        default=None,
        help=(
            "Samples per constraint value. Defaults: 250 for nodes, 100 "
            "for edges."
        ),
    )
    parser.add_argument(
        "--edge-tolerance",
        type=float,
        default=0.15,
        help=(
            "For --constraint edges: accept samples whose edge count is "
            "within (1±tol) of the target. Larger tol = faster, less precise."
        ),
    )
    parser.add_argument(
        "--edge-max-attempts",
        type=int,
        default=200,
        help="Max rejection-sampling attempts per (task, edge target, sample).",
    )

    # Coloring answer distribution. Balanced is the default.
    parser.add_argument(
        "--unbalanced-coloring",
        action="store_true",
        help=(
            "Opt out of balanced coloring and draw a full Delaunay "
            "triangulation instead, letting the chromatic number fall where it "
            "may. The answer then concentrates on 4 (~95%% at hard), so a model "
            "scores well by always guessing 4. Only affects the coloring task."
        ),
    )
    parser.add_argument(
        "--chromatic-values",
        default="2,3,4",
        help=(
            "Comma-separated chromatic-number targets, assigned round-robin "
            "across coloring samples for an exact-uniform answer distribution. "
            "Allowed values: 2, 3, 4 (a faithful planar map never needs 5 "
            "colours — four-color theorem). Default: '2,3,4'."
        ),
    )

    args = parser.parse_args(argv)

    if args.constraint is not None and args.constraint_values is None:
        parser.error("--constraint requires --constraint-values")

    try:
        args.chromatic_values = _parse_chromatic_values(args.chromatic_values)
    except ValueError as e:
        parser.error(str(e))

    if args.demo:
        # Apply preset defaults only where the user did not opt in explicitly,
        # so individual demo flags stay overrideable.
        if args.samples_per_difficulty is None:
            args.samples_per_difficulty = 2
        if set(args.tasks) == set(get_all_tasks().keys()):
            args.tasks = [t for t in _DEMO_TASKS if t in get_all_tasks()]
        args.two_per_page = True
        args.assets = True
        args.pdf = True

    if args.two_per_page:
        args.pdf = True
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    os.makedirs(args.output_dir, exist_ok=True)
    assets_dir = (
        os.path.join(args.output_dir, "assets") if args.assets else None
    )
    if assets_dir is not None:
        os.makedirs(assets_dir, exist_ok=True)

    cfg = RenderConfig(
        label_style=args.label_style,
        node_color=args.node_color,
        edge_style=args.edge_style,
    )

    if args.constraint is not None:
        return _run_sweep(args, cfg)

    if args.samples_per_difficulty is not None:
        plan = _difficulty_mix_plan(args.tasks, args.samples_per_difficulty)
    else:
        plan = [
            (i + 1, task_name, args.difficulty, None)
            for i in range(args.num_samples)
            for task_name in args.tasks
        ]
    if not args.unbalanced_coloring:
        plan = _assign_chromatic_targets(plan, args.chromatic_values)

    collected: list[tuple[str, str, int, Sample]] = []
    for idx, (sample_idx, task_name, difficulty, target_chromatic) in enumerate(plan):
        task = get_task(task_name)()
        # Arithmetic offset, not hash() — Python salts hashes per process,
        # which would break reproducibility across runs of the same --seed.
        seed = args.seed + idx
        direct_pdf, disguise_pdf = _asset_paths(
            assets_dir, sample_idx, task_name, difficulty
        )
        sample = task.generate(
            seed=seed,
            difficulty=difficulty,
            config=cfg,
            include_adjacency_list=args.include_adjacency_list,
            target_chromatic=target_chromatic,
            direct_pdf_path=direct_pdf,
            disguise_pdf_path=disguise_pdf,
        )
        _write_sample(args.output_dir, sample_idx, task_name, sample)
        collected.append((task_name, difficulty, seed, sample))
        suffix = "" if target_chromatic is None else f" chi_target={target_chromatic}"
        print(
            f"[sample {sample_idx}] task={task_name} "
            f"difficulty={difficulty}{suffix} answer={sample['answer']}"
        )

    if args.pdf:
        pdf_path = os.path.join(args.output_dir, "report.pdf")
        if args.two_per_page:
            build_pdf_compact(collected, pdf_path)
        else:
            build_pdf(collected, pdf_path)
        print(f"PDF written to {pdf_path}")
    if assets_dir is not None:
        print(f"Per-image PDFs written to {assets_dir}")

    return 0


def _difficulty_mix_plan(
    tasks: list[str], samples_per_difficulty: int
) -> list[tuple[int, str, str, int | None]]:
    """N samples of each difficulty for every task, in deterministic order."""
    plan: list[tuple[int, str, str, int | None]] = []
    idx = 0
    for task_name in tasks:
        for difficulty in _DEMO_DIFFICULTIES:
            for _ in range(samples_per_difficulty):
                idx += 1
                plan.append((idx, task_name, difficulty, None))
    return plan


def _parse_chromatic_values(spec: str) -> list[int]:
    values = [int(v) for v in spec.split(",") if v.strip()]
    if not values:
        raise ValueError("--chromatic-values must list at least one integer")
    bad = [v for v in values if v not in (2, 3, 4)]
    if bad:
        raise ValueError(
            f"--chromatic-values must be within {{2, 3, 4}}; got {bad} "
            "(a faithful planar map never needs 5 colors)"
        )
    return values


def _chromatic_target(
    values: list[int], index: int, node_budget: int | None = None
) -> int | None:
    """Round-robin target for the *index*-th coloring sample.

    A graph needs at least k vertices to require k colours, so targets above
    ``node_budget`` are dropped — otherwise a small sweep cell would ask for an
    unreachable χ and fall through to the degenerate gadget.
    """
    feasible = [v for v in values if node_budget is None or v <= node_budget]
    if not feasible:
        return None
    return feasible[index % len(feasible)]


def _assign_chromatic_targets(
    plan: list[tuple[int, str, str, int | None]], values: list[int]
) -> list[tuple[int, str, str, int | None]]:
    """Cycle χ targets across the coloring entries of *plan*, so the coloring
    answers come out uniform. Other tasks are left untouched."""
    out: list[tuple[int, str, str, int | None]] = []
    k = 0
    for sample_idx, task_name, difficulty, _ in plan:
        target = None
        if task_name == "coloring":
            target = _chromatic_target(values, k)
            k += 1
        out.append((sample_idx, task_name, difficulty, target))
    return out


def _asset_paths(
    assets_dir: str | None,
    sample_idx: int,
    task_name: str,
    difficulty: str,
) -> tuple[str | None, str | None]:
    if assets_dir is None:
        return None, None
    stem = f"sample_{sample_idx:02d}_{task_name}_{difficulty}"
    return (
        os.path.join(assets_dir, f"{stem}_direct.pdf"),
        os.path.join(assets_dir, f"{stem}_disguise.pdf"),
    )


def _run_sweep(args: argparse.Namespace, cfg: RenderConfig) -> int:
    """Generate samples while sweeping over node count or edge count.

    The edges sweep rejection-samples by varying node count; if the target
    cannot be hit within tolerance, the closest-edge sample is kept.
    """
    values = _parse_constraint_values(args.constraint_values)
    spv = args.samples_per_value or (250 if args.constraint == "nodes" else 100)
    manifest_path = os.path.join(args.output_dir, "manifest.jsonl")
    print(
        f"[sweep] constraint={args.constraint} values={values} "
        f"samples_per_value={spv} tasks={args.tasks}"
    )

    sample_idx = 0
    collected: list[tuple[str, str, int, Sample]] = []
    with open(manifest_path, "w", encoding="utf-8") as manifest:
        for task_name in args.tasks:
            task = get_task(task_name)()
            balanced = task_name == "coloring" and not args.unbalanced_coloring
            chi_index = 0
            for value in values:
                for _ in range(spv):
                    seed = args.seed + sample_idx * 7919  # any odd stride
                    sample_idx += 1
                    if args.constraint == "nodes":
                        target_chromatic = (
                            _chromatic_target(
                                args.chromatic_values, chi_index, node_budget=value
                            )
                            if balanced else None
                        )
                        if balanced:
                            chi_index += 1
                        sample = task.generate(
                            seed=seed,
                            difficulty="medium",
                            config=cfg,
                            include_adjacency_list=args.include_adjacency_list,
                            node_count=value,
                            target_chromatic=target_chromatic,
                        )
                        achieved_v = _extract_meta(sample, "n_vertices")
                        achieved_e = _extract_meta(sample, "n_edges")
                    else:
                        sample, achieved_v, achieved_e = _sample_for_edge_target(
                            task=task,
                            target_edges=value,
                            cfg=cfg,
                            include_adj=args.include_adjacency_list,
                            base_seed=seed,
                            tol=args.edge_tolerance,
                            max_attempts=args.edge_max_attempts,
                            chromatic_values=(
                                args.chromatic_values if balanced else None
                            ),
                            chi_index=chi_index,
                        )
                        if balanced:
                            chi_index += 1
                    idx = sample_idx
                    _write_sample(
                        args.output_dir, idx, task_name, sample,
                        meta={
                            "task": task_name,
                            "constraint": args.constraint,
                            "requested": value,
                            "n_vertices": achieved_v,
                            "n_edges": achieved_e,
                            "seed": seed,
                        },
                    )
                    manifest.write(json.dumps({
                        "idx": idx,
                        "task": task_name,
                        "constraint": args.constraint,
                        "requested": value,
                        "n_vertices": achieved_v,
                        "n_edges": achieved_e,
                        "seed": seed,
                        "answer": sample["answer"],
                    }) + "\n")
                    collected.append(
                        (task_name, f"{args.constraint}={value}", seed, sample)
                    )
                print(f"  [{task_name}] value={value}: {spv} samples done")

    if args.pdf:
        pdf_path = os.path.join(args.output_dir, "report.pdf")
        build_pdf(collected, pdf_path)
        print(f"PDF written to {pdf_path}")

    print(f"[sweep] manifest written to {manifest_path}")
    return 0


def _sample_for_edge_target(
    task,
    target_edges: int,
    cfg: RenderConfig,
    include_adj: bool,
    base_seed: int,
    tol: float,
    max_attempts: int,
    chromatic_values: list[int] | None = None,
    chi_index: int = 0,
) -> tuple[Sample, int, int]:
    """Search for a graph with ~``target_edges`` edges, then render once.

    Candidates are probed via ``task.sample_graph`` (no rendering) and only the
    accepted pair reaches ``task.generate``, keeping the disguise render — the
    dominant cost — outside the rejection loop.

    The probe must carry the same χ target as the final call: a balanced
    coloring graph is a *subgraph* of the triangulation, so probing without the
    target would measure edge counts the emitted sample never has.
    """
    n_seed, n_lo, n_hi = _node_count_for_edge_target(task.name, target_edges)
    tol_lo = (1 - tol) * target_edges
    tol_hi = (1 + tol) * target_edges

    best: tuple[int, int, int, int] | None = None  # (seed, node_count, v, e)
    best_diff = math.inf

    # Walk node counts outward from the analytical seed, drawing a few seeds at
    # each count before widening.
    seeds_per_nc = 5
    attempt = 0
    for offset in range(0, max(n_hi - n_seed, n_seed - n_lo) + 1):
        for nc in {max(n_lo, n_seed - offset), min(n_hi, n_seed + offset)}:
            if nc < 3:
                continue
            extra = _chromatic_kwargs(chromatic_values, chi_index, nc)
            for _ in range(seeds_per_nc):
                if attempt >= max_attempts:
                    break
                seed = base_seed + attempt * 101
                attempt += 1
                rng = np.random.default_rng(seed)
                try:
                    G = task.sample_graph(rng, "medium", node_count=nc, **extra)
                except Exception:
                    continue
                v = int(G.number_of_nodes())
                e = int(G.number_of_edges())
                diff = abs(e - target_edges)
                if diff < best_diff:
                    best = (seed, nc, v, e)
                    best_diff = diff
                if tol_lo <= e <= tol_hi:
                    sample = task.generate(
                        seed=seed,
                        difficulty="medium",
                        config=cfg,
                        include_adjacency_list=include_adj,
                        node_count=nc,
                        **extra,
                    )
                    return sample, v, e
            if attempt >= max_attempts:
                break
        if attempt >= max_attempts:
            break

    assert best is not None, "no candidate found — sample_graph never succeeded"
    seed, nc, v, e = best
    sample = task.generate(
        seed=seed,
        difficulty="medium",
        config=cfg,
        include_adjacency_list=include_adj,
        node_count=nc,
        **_chromatic_kwargs(chromatic_values, chi_index, nc),
    )
    return sample, v, e


def _chromatic_kwargs(
    values: list[int] | None, index: int, node_budget: int
) -> dict[str, int]:
    """``{"target_chromatic": k}`` when balanced coloring applies, else ``{}``
    — an empty dict keeps other tasks off the task-specific-knob warning path."""
    if not values:
        return {}
    target = _chromatic_target(values, index, node_budget=node_budget)
    return {} if target is None else {"target_chromatic": target}


def _node_count_for_edge_target(
    task_name: str, target_edges: int
) -> tuple[int, int, int]:
    """Invert each task's expected edge count E(n) to bracket the node count:
    shortest_path E ≈ p·n(n−1)/2, coloring E ≈ 3n−6, directed_connectivity
    E ≈ 1.15·n. Unknown tasks get a wide generic window."""
    E = max(1, int(target_edges))
    if task_name == "shortest_path":
        p = 0.18
        # n*(n-1)/2 * p ≈ E  →  n ≈ (1 + sqrt(1 + 8E/p)) / 2
        n_seed = max(3, int(round((1 + math.sqrt(1 + 8 * E / p)) / 2)))
        return n_seed, max(3, n_seed - 3), n_seed + 3
    if task_name == "coloring":
        n_seed = max(3, int(round((E + 6) / 3)))
        return n_seed, max(3, n_seed - 2), n_seed + 2
    if task_name == "directed_connectivity":
        n_seed = max(3, int(round(E / 1.15)))
        return n_seed, max(3, n_seed - 3), n_seed + 4
    # Generic fallback: cover trees through dense graphs.
    n_seed = max(3, E // 2)
    return n_seed, max(3, E // 3 - 2), E + 4


def _extract_meta(sample: Sample, key: str) -> int:
    return int(sample[key])  # type: ignore[literal-required]


def _write_sample(
    out_dir: str, idx: int, task: str, sample: Sample, meta: dict | None = None
) -> None:
    stem = f"sample_{idx}_{task}"
    sample["direct_image"].save(os.path.join(out_dir, f"{stem}_direct.png"))
    sample["disguise_image"].save(os.path.join(out_dir, f"{stem}_disguise.png"))
    _write_text(out_dir, f"{stem}_direct_prompt.txt", sample["direct_prompt"])
    _write_text(out_dir, f"{stem}_disguise_prompt.txt", sample["disguise_prompt"])
    _write_text(out_dir, f"{stem}_answer.txt", sample["answer"])
    if meta is not None:
        with open(os.path.join(out_dir, f"{stem}_meta.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)


def _write_text(out_dir: str, name: str, content: str) -> None:
    with open(os.path.join(out_dir, name), "w", encoding="utf-8") as f:
        f.write(content)


def _parse_constraint_values(spec: str) -> list[int]:
    """Parse ``LO..HI[:STEP]`` (step defaults to 1, HI inclusive when the step
    lands on it) or a comma-separated ``v1,v2,v3``."""
    if ".." in spec:
        body, _, step_s = spec.partition(":")
        step = int(step_s) if step_s else 1
        lo_s, _, hi_s = body.partition("..")
        lo, hi = int(lo_s), int(hi_s)
        if lo > hi:
            raise ValueError(f"constraint range lo > hi: {spec!r}")
        return list(range(lo, hi + 1, step))
    if "," in spec:
        return [int(x.strip()) for x in spec.split(",") if x.strip()]
    return [int(spec)]


if __name__ == "__main__":
    sys.exit(main())

"""PairedGraphQA: paired direct / disguised renderings of one graph problem.

Each :class:`BenchmarkTask` pairs a graph-theoretic question with exactly
one visual disguise. Every call to :py:meth:`BenchmarkTask.generate`
returns five artifacts (direct prompt + image, disguise prompt + image,
shared ground-truth answer) for a fresh random graph.
"""

from . import tasks  # noqa: F401  (triggers task registration)
from .base import BenchmarkTask, Sample, get_all_tasks, get_task
from .rendering import RenderConfig, format_adjacency_list

__all__ = [
    "BenchmarkTask",
    "RenderConfig",
    "Sample",
    "format_adjacency_list",
    "get_all_tasks",
    "get_task",
]

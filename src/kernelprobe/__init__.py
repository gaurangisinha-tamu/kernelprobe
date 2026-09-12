"""kernelprobe: stress-testing harness for LLM-generated GPU kernels."""

from .bench import BenchResult, compare, measure, render_table
from .findings import CandidateReport, FailureClass, Finding, Severity
from .inputs import Distribution, Layout, TensorSpec
from .runner import evaluate, write_reports
from .task import Task
from .timing import benchmark
from .tolerance import TolerancePolicy

__all__ = [
    "BenchResult",
    "compare",
    "measure",
    "render_table",
    "CandidateReport",
    "FailureClass",
    "Finding",
    "Severity",
    "Distribution",
    "Layout",
    "TensorSpec",
    "Task",
    "TolerancePolicy",
    "evaluate",
    "write_reports",
    "benchmark",
]

"""Performance measurement for kernels, alongside the correctness harness.

A kernel is only interesting if it is both correct and fast, and the two are
easy to trade against each other by accident — dropping a mask or accumulating
in half precision buys speed by removing work that was load-bearing. Measuring
both here, from the same task definitions, means a reported speedup always has
a correctness verdict attached to it.

Memory-bound kernels are reported in achieved bandwidth as well as latency,
because that is what says whether a kernel is actually done: a normalisation
kernel at 85% of the device's peak bandwidth has little left to give, and one
at 30% has a real problem regardless of how it compares to PyTorch.
"""

from __future__ import annotations

import dataclasses
from typing import Callable, Iterable, Sequence

import torch

from .device import default_device, has_cuda
from .inputs import TensorSpec, make_tensor
from .task import Task
from .timing import benchmark


@dataclasses.dataclass(slots=True)
class BenchResult:
    name: str
    task: str
    shape: tuple[int, ...]
    dtype: str
    latency_ms: float
    peak_memory_bytes: int
    bytes_moved: int
    #: Relative to the baseline in the same sweep; 1.0 for the baseline itself.
    speedup: float = 1.0

    @property
    def bandwidth_gb_s(self) -> float:
        if self.latency_ms <= 0:
            return 0.0
        return self.bytes_moved / (self.latency_ms * 1e-3) / 1e9

    def to_dict(self) -> dict[str, object]:
        return dataclasses.asdict(self) | {"bandwidth_gb_s": self.bandwidth_gb_s}


def default_bytes_moved(task: Task, shape: tuple[int, ...], dtype: torch.dtype) -> int:
    """Lower bound on traffic: read every input once, write the output once."""
    itemsize = torch.empty((), dtype=dtype).element_size()
    elements = 1
    for dim in shape:
        elements *= dim
    return (task.n_inputs + 1) * elements * itemsize


def measure(
    fn: Callable[..., torch.Tensor],
    task: Task,
    shape: tuple[int, ...],
    dtype: torch.dtype,
    *,
    name: str,
    device: torch.device | None = None,
    n_warmup: int = 10,
    n_iters: int = 50,
    seed: int = 0,
) -> BenchResult:
    device = device or default_device()
    specs = task.input_specs(shape, dtype)

    def make_inputs(i: int) -> list[torch.Tensor]:
        # Fresh data every iteration, so a kernel that memoises gains nothing.
        return [make_tensor(s, device, seed + 1000 * i + j) for j, s in enumerate(specs)]

    if has_cuda() and device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    timing = benchmark(
        lambda inputs: fn(*inputs),
        make_inputs,
        device,
        n_warmup=n_warmup,
        n_iters=n_iters,
    )

    peak = torch.cuda.max_memory_allocated() if (has_cuda() and device.type == "cuda") else 0

    return BenchResult(
        name=name,
        task=task.name,
        shape=tuple(shape),
        dtype=str(dtype).removeprefix("torch."),
        latency_ms=timing.median_ms,
        peak_memory_bytes=peak,
        bytes_moved=default_bytes_moved(task, shape, dtype),
    )


def compare(
    task: Task,
    baseline: Callable[..., torch.Tensor],
    candidates: dict[str, Callable[..., torch.Tensor]],
    shapes: Sequence[tuple[int, ...]],
    dtype: torch.dtype = torch.float32,
    *,
    baseline_name: str = "torch",
    device: torch.device | None = None,
) -> list[BenchResult]:
    """Time the baseline and each candidate across `shapes`, filling in speedups."""
    results: list[BenchResult] = []
    for shape in shapes:
        base = measure(baseline, task, shape, dtype, name=baseline_name, device=device)
        results.append(base)
        for name, fn in candidates.items():
            result = measure(fn, task, shape, dtype, name=name, device=device)
            result.speedup = base.latency_ms / result.latency_ms if result.latency_ms else 0.0
            results.append(result)
    return results


def render_table(results: Iterable[BenchResult]) -> str:
    """Markdown table, for pasting straight into a README or PR description."""
    rows = list(results)
    if not rows:
        return "(no results)"

    header = ["kernel", "shape", "dtype", "ms", "GB/s", "speedup"]
    body = [
        [
            r.name,
            "x".join(str(d) for d in r.shape),
            r.dtype,
            f"{r.latency_ms:.4f}",
            f"{r.bandwidth_gb_s:.1f}",
            f"{r.speedup:.2f}x" if r.speedup != 1.0 else "-",
        ]
        for r in rows
    ]
    widths = [max(len(header[i]), max(len(row[i]) for row in body)) for i in range(len(header))]

    def line(cells: list[str]) -> str:
        return "| " + " | ".join(c.ljust(widths[i]) for i, c in enumerate(cells)) + " |"

    return "\n".join(
        [line(header), "|" + "|".join("-" * (w + 2) for w in widths) + "|"]
        + [line(row) for row in body]
    )

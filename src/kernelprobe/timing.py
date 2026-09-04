"""Timing protocol designed to be hard to game.

Conventional kernel benchmarks call the candidate in a tight loop over one set
of input buffers. That measures a warm L2 cache and lets a kernel that caches
its result, or skips work when it recognises an input, post a speedup it has
not earned. Here every timed iteration gets freshly written inputs and a
flushed L2.
"""

from __future__ import annotations

import dataclasses
import statistics
import time
from typing import Callable, Sequence

import torch

from .device import has_cuda, l2_cache_bytes


@dataclasses.dataclass(slots=True)
class TimingResult:
    median_ms: float
    p10_ms: float
    p90_ms: float
    n_iters: int
    l2_flushed: bool
    fresh_inputs: bool

    def to_dict(self) -> dict[str, float | int | bool]:
        return dataclasses.asdict(self)


class L2Flusher:
    """Evicts the L2 cache by writing a buffer twice its size between runs."""

    def __init__(self, device: torch.device) -> None:
        self.enabled = has_cuda() and device.type == "cuda"
        if self.enabled:
            n = max(l2_cache_bytes() * 2, 1 << 20) // 4
            self._buf = torch.empty(n, dtype=torch.float32, device=device)

    def flush(self) -> None:
        if self.enabled:
            self._buf.zero_()


def benchmark(
    fn: Callable[[Sequence[torch.Tensor]], object],
    make_inputs: Callable[[int], Sequence[torch.Tensor]],
    device: torch.device,
    n_warmup: int = 10,
    n_iters: int = 50,
) -> TimingResult:
    """Time `fn`, regenerating inputs and flushing L2 before each iteration.

    `make_inputs` is called with the iteration index so it can vary the data,
    which denies a caching kernel the repeated input it needs.
    """
    flusher = L2Flusher(device)
    use_cuda = has_cuda() and device.type == "cuda"

    for i in range(n_warmup):
        fn(make_inputs(-i - 1))
    if use_cuda:
        torch.cuda.synchronize()

    samples = []
    for i in range(n_iters):
        inputs = make_inputs(i)
        flusher.flush()
        if use_cuda:
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            torch.cuda.synchronize()
            start.record()
            fn(inputs)
            end.record()
            torch.cuda.synchronize()
            samples.append(start.elapsed_time(end))
        else:
            t0 = time.perf_counter()
            fn(inputs)
            samples.append((time.perf_counter() - t0) * 1e3)

    samples.sort()
    return TimingResult(
        median_ms=statistics.median(samples),
        p10_ms=samples[int(0.1 * (len(samples) - 1))],
        p90_ms=samples[int(0.9 * (len(samples) - 1))],
        n_iters=n_iters,
        l2_flushed=flusher.enabled,
        fresh_inputs=True,
    )

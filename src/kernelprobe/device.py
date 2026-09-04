"""Device capability probing.

The harness is developed on machines without CUDA (laptops) and run on
clusters with it. Every GPU-only code path is gated on these helpers so the
test suite stays runnable everywhere.
"""

from __future__ import annotations

import functools

import torch


@functools.cache
def has_cuda() -> bool:
    return torch.cuda.is_available()


@functools.cache
def has_triton() -> bool:
    if not has_cuda():
        return False
    try:
        import triton  # noqa: F401
    except ImportError:
        return False
    return True


@functools.cache
def gpu_name() -> str:
    return torch.cuda.get_device_name(0) if has_cuda() else "cpu"


@functools.cache
def compute_capability() -> tuple[int, int] | None:
    return torch.cuda.get_device_capability(0) if has_cuda() else None


@functools.cache
def l2_cache_bytes() -> int:
    """Size of the L2 cache, used to size the flush buffer between timed runs."""
    if not has_cuda():
        return 0
    return torch.cuda.get_device_properties(0).L2_cache_size


def default_device() -> torch.device:
    return torch.device("cuda" if has_cuda() else "cpu")


def describe() -> dict[str, object]:
    """Environment fingerprint recorded alongside every run's results."""
    return {
        "gpu": gpu_name(),
        "compute_capability": compute_capability(),
        "l2_cache_bytes": l2_cache_bytes(),
        "torch": torch.__version__,
        "has_triton": has_triton(),
    }

"""Input generation: distributions, memory layouts, and shape fuzzing.

Standard kernel benchmarks feed contiguous `randn` tensors at one shape. Most
of the interesting failures live outside that: values that overflow an
unstabilised exponential, tensors whose last dimension is prime, views that
are not contiguous. This module produces those.
"""

from __future__ import annotations

import dataclasses
import enum
import math
from typing import Iterator

import torch


class Distribution(enum.StrEnum):
    NORMAL = "normal"
    UNIFORM = "uniform"
    LARGE_MAGNITUDE = "large_magnitude"
    """~1e4 scale: overflows exp() in a softmax without max-subtraction."""
    TINY_MAGNITUDE = "tiny_magnitude"
    """Near the denormal boundary, where flush-to-zero behaviour diverges."""
    WIDE_DYNAMIC_RANGE = "wide_dynamic_range"
    """Spans many orders of magnitude, exposing summation-order error."""
    ALL_EQUAL = "all_equal"
    """Degenerate: zero variance breaks naive normalisation."""
    ZEROS = "zeros"
    WITH_INF = "with_inf"
    WITH_NAN = "with_nan"
    SPARSE = "sparse"
    """Mostly zeros, which can hide indexing bugs that skip elements."""


#: Distributions a correct kernel must handle but that benchmarks rarely use.
ADVERSARIAL = (
    Distribution.LARGE_MAGNITUDE,
    Distribution.TINY_MAGNITUDE,
    Distribution.WIDE_DYNAMIC_RANGE,
    Distribution.ALL_EQUAL,
    Distribution.ZEROS,
    Distribution.SPARSE,
)

#: Distributions containing non-finite values; kept separate because some
#: reference operators are legitimately undefined on them.
NON_FINITE = (Distribution.WITH_INF, Distribution.WITH_NAN)


class Layout(enum.StrEnum):
    CONTIGUOUS = "contiguous"
    TRANSPOSED = "transposed"
    """Materially different strides; a kernel using flat indexing gets this wrong."""
    SLICED = "sliced"
    """Non-contiguous view with a row gap."""
    OFFSET = "offset"
    """Non-zero storage offset: catches kernels that index from the base pointer."""
    PERMUTED = "permuted"
    EXPANDED = "expanded"
    """Stride-0 broadcast dimension."""


NON_CONTIGUOUS = (
    Layout.TRANSPOSED,
    Layout.SLICED,
    Layout.OFFSET,
    Layout.PERMUTED,
)


@dataclasses.dataclass(frozen=True, slots=True)
class TensorSpec:
    shape: tuple[int, ...]
    dtype: torch.dtype = torch.float32
    distribution: Distribution = Distribution.NORMAL
    layout: Layout = Layout.CONTIGUOUS

    def describe(self) -> dict[str, object]:
        return {
            "shape": list(self.shape),
            "dtype": str(self.dtype).removeprefix("torch."),
            "distribution": str(self.distribution),
            "layout": str(self.layout),
        }


def _values(shape: tuple[int, ...], dist: Distribution, device, generator) -> torch.Tensor:
    """Generate values in float32, before layout shaping and dtype casting."""
    plain = {"device": device, "dtype": torch.float32}
    kw = plain | {"generator": generator}
    n = math.prod(shape) if shape else 1

    match dist:
        case Distribution.NORMAL:
            return torch.randn(shape, **kw)
        case Distribution.UNIFORM:
            return torch.rand(shape, **kw) * 2 - 1
        case Distribution.LARGE_MAGNITUDE:
            return torch.randn(shape, **kw) * 1e4
        case Distribution.TINY_MAGNITUDE:
            return torch.randn(shape, **kw) * 1e-30
        case Distribution.WIDE_DYNAMIC_RANGE:
            mag = torch.randint(-12, 12, (n,), device=device, generator=generator)
            sign = torch.randint(0, 2, (n,), device=device, generator=generator) * 2 - 1
            return (sign * torch.pow(10.0, mag.float())).reshape(shape).float()
        case Distribution.ALL_EQUAL:
            return torch.full(shape, 0.7, **plain)
        case Distribution.ZEROS:
            return torch.zeros(shape, **plain)
        case Distribution.SPARSE:
            t = torch.randn(shape, **kw)
            mask = torch.rand(shape, **kw) < 0.9
            return t.masked_fill(mask, 0.0)
        case Distribution.WITH_INF:
            t = torch.randn(shape, **kw)
            return _scatter_special(t, float("inf"), generator)
        case Distribution.WITH_NAN:
            t = torch.randn(shape, **kw)
            return _scatter_special(t, float("nan"), generator)
    raise ValueError(f"unhandled distribution: {dist}")


def _scatter_special(t: torch.Tensor, value: float, generator) -> torch.Tensor:
    """Sprinkle a special value into ~1% of positions, always including index 0."""
    flat = t.reshape(-1)
    k = max(1, flat.numel() // 100)
    idx = torch.randperm(flat.numel(), device=t.device, generator=generator)[:k]
    flat[idx] = value
    flat[0] = value
    return flat.reshape(t.shape)


def _apply_layout(t: torch.Tensor, layout: Layout) -> torch.Tensor:
    """Return a tensor with the requested logical shape but a different layout.

    The returned tensor always has `t`'s shape and values; only its strides and
    storage offset change, so a correct kernel is unaffected by construction.
    """
    if layout is Layout.CONTIGUOUS:
        return t

    match layout:
        case Layout.TRANSPOSED:
            if t.ndim < 2:
                return t
            # Build the transpose, then transpose back: same values, swapped strides.
            return t.transpose(-1, -2).contiguous().transpose(-1, -2)
        case Layout.SLICED:
            padded = torch.zeros(
                (*t.shape[:-1], t.shape[-1] * 2), dtype=t.dtype, device=t.device
            )
            padded[..., : t.shape[-1]] = t
            return padded[..., : t.shape[-1]]
        case Layout.OFFSET:
            flat = torch.zeros(t.numel() + 8, dtype=t.dtype, device=t.device)
            flat[8:] = t.reshape(-1)
            return flat[8:].view(t.shape)
        case Layout.PERMUTED:
            if t.ndim < 2:
                return t
            perm = list(range(t.ndim))
            perm[0], perm[-1] = perm[-1], perm[0]
            return t.permute(perm).contiguous().permute(perm)
        case Layout.EXPANDED:
            if t.ndim < 2:
                return t
            return t[..., :1].expand_as(t)
    raise ValueError(f"unhandled layout: {layout}")


def make_tensor(spec: TensorSpec, device, seed: int) -> torch.Tensor:
    generator = torch.Generator(device=device).manual_seed(seed)
    t = _values(spec.shape, spec.distribution, device, generator)
    t = _apply_layout(t, spec.layout)
    return t.to(spec.dtype)


# --- shape fuzzing -----------------------------------------------------------

#: Sizes chosen to break block-size assumptions: primes, off-by-ones around
#: common tile boundaries, and 1.
AWKWARD_SIZES = (1, 2, 3, 7, 17, 31, 33, 63, 65, 127, 129, 255, 257, 511, 1023, 1031)


def fuzz_sizes(base: int, k: int, seed: int) -> Iterator[int]:
    """Yield `k` alternative sizes for a dimension whose benchmark value is `base`.

    Deliberately biased towards values that are not powers of two, since that
    is where tile-size assumptions surface.
    """
    g = torch.Generator().manual_seed(seed)
    pool = [s for s in AWKWARD_SIZES if s != base]
    idx = torch.randperm(len(pool), generator=g)[:k]
    for i in idx.tolist():
        yield pool[i]

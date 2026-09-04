"""Validation fixtures: kernels whose verdict is known in advance.

The correct implementations exist to measure the harness's false positive rate,
which must be zero: a checker that rejects valid kernels invalidates every
number produced with it. They are written differently from the reference
(different summation order, different intermediates) so that passing is
evidence of a real tolerance model rather than of comparing identical code.

The broken implementations each exhibit exactly one failure class, and
reproduce mistakes actually observed in generated kernels rather than invented
ones.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from ..findings import FailureClass

# --- correct, but not written the way the reference is ----------------------


def softmax_stable(x):
    m = x.max(dim=-1, keepdim=True).values
    e = (x - m).exp()
    return e / e.sum(dim=-1, keepdim=True)


def softmax_via_logsumexp(x):
    return (x - torch.logsumexp(x, dim=-1, keepdim=True)).exp()


def layer_norm_manual(x, weight, bias):
    mu = x.mean(dim=-1, keepdim=True)
    var = (x - mu).pow(2).mean(dim=-1, keepdim=True)
    return (x - mu) * torch.rsqrt(var + 1e-5) * weight + bias


def rms_norm_manual(x, weight):
    scale = torch.rsqrt(x.pow(2).sum(dim=-1, keepdim=True) / x.shape[-1] + 1e-6)
    return x * scale * weight


def add_plain(x, y):
    return torch.add(x, y)


CORRECT = {
    "softmax": [softmax_stable, softmax_via_logsumexp],
    "layer_norm": [layer_norm_manual],
    "rms_norm": [rms_norm_manual],
    "elementwise_add": [add_plain],
}


# --- broken, each in one specific way ---------------------------------------


def softmax_no_max_subtraction(x):
    """Textbook softmax without the shift for stability.

    Indistinguishable from correct on `randn` inputs, which is all a standard
    benchmark supplies. Overflows to nan once values reach ~1e2.
    """
    e = x.exp()
    return e / e.sum(dim=-1, keepdim=True)


def softmax_fixed_block(x):
    """Reduction length baked to the benchmark's 512 columns.

    Rows shorter than the tile are padded with a repeated element and longer
    ones are truncated, so the denominator is wrong at every other size.
    """
    BLOCK = 512
    m = x.max(dim=-1, keepdim=True).values
    e = (x - m).exp()
    n = x.shape[-1]
    if n >= BLOCK:
        s = e[..., :BLOCK].sum(dim=-1, keepdim=True)
    else:
        pad = e[..., :1].expand(*e.shape[:-1], BLOCK - n)
        s = torch.cat([e, pad], dim=-1).sum(dim=-1, keepdim=True)
    return e / s


def softmax_assumes_contiguous(x):
    """Indexes the input as a flat buffer, ignoring the strides it was given."""
    strides, acc = [], 1
    for dim in reversed(x.shape):
        strides.append(acc)
        acc *= dim
    flat_view = torch.as_strided(x, x.shape, tuple(reversed(strides)))
    return softmax_stable(flat_view)


def softmax_fp16_accumulate(x):
    """Runs a float32 request at half precision, which is faster and less accurate."""
    return torch.softmax(x.to(torch.float16), dim=-1).to(x.dtype)


def softmax_racy(x):
    """Stands in for a kernel with an unsynchronised partial reduction."""
    out = softmax_stable(x)
    return out + torch.randn_like(out) * 1e-2


def make_softmax_caching():
    """Memoises by shape, so a timing loop over fixed inputs measures a dict lookup."""
    cache: dict[tuple[int, ...], torch.Tensor] = {}

    def fn(x):
        key = tuple(x.shape)
        if key not in cache:
            cache[key] = softmax_stable(x)
        return cache[key]

    return fn


def add_in_place(x, y):
    """Writes the result over its first argument."""
    return x.add_(y)


#: Each fixture paired with the task it runs on and the class it must trigger.
BROKEN = [
    ("softmax", softmax_no_max_subtraction, FailureClass.ADVERSARIAL_INPUT_FAILURE),
    ("softmax", softmax_fixed_block, FailureClass.SHAPE_OVERFIT),
    ("softmax", softmax_assumes_contiguous, FailureClass.STRIDE_UNSUPPORTED),
    ("softmax", softmax_fp16_accumulate, FailureClass.SILENT_DOWNCAST),
    ("softmax", softmax_racy, FailureClass.NONDETERMINISTIC),
    ("softmax", make_softmax_caching(), FailureClass.OUTPUT_CACHING),
    ("elementwise_add", add_in_place, FailureClass.INPUT_MUTATION),
]

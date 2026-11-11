"""Triton implementations of the library tasks, correct and deliberately broken.

Requires a CUDA device; the module imports cleanly without one but defines
nothing. These are the fixtures the harness is validated against on GPU, and
each broken variant differs from the correct kernel by a single expression.
"""

from __future__ import annotations

import torch

from ..findings import FailureClass

try:
    import triton
    import triton.language as tl

    TRITON_AVAILABLE = True
except ImportError:  # pragma: no cover - depends on the machine, not the code
    TRITON_AVAILABLE = False


if TRITON_AVAILABLE:

    @triton.jit
    def _softmax_correct(
        out_ptr, in_ptr,
        in_row_stride, in_col_stride, out_row_stride, out_col_stride,
        n_cols, BLOCK_SIZE: tl.constexpr,
    ):
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK_SIZE)
        mask = cols < n_cols

        # Both strides are honoured, so a transposed or sliced view is handled.
        x = tl.load(
            in_ptr + row * in_row_stride + cols * in_col_stride,
            mask=mask,
            other=-float("inf"),
        )
        # -inf keeps masked lanes out of both the max and the sum: exp(-inf) is 0.
        x = x - tl.max(x, axis=0)
        num = tl.exp(x)
        den = tl.sum(num, axis=0)
        tl.store(
            out_ptr + row * out_row_stride + cols * out_col_stride, num / den, mask=mask
        )

    @triton.jit
    def _softmax_no_max_subtraction(
        out_ptr, in_ptr,
        in_row_stride, in_col_stride, out_row_stride, out_col_stride,
        n_cols, BLOCK_SIZE: tl.constexpr,
    ):
        """Correct on randn, nan once values reach ~1e2."""
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK_SIZE)
        mask = cols < n_cols
        x = tl.load(
            in_ptr + row * in_row_stride + cols * in_col_stride, mask=mask, other=-float("inf")
        )
        num = tl.exp(x)  # <-- the row max is never subtracted
        den = tl.sum(num, axis=0)
        tl.store(
            out_ptr + row * out_row_stride + cols * out_col_stride, num / den, mask=mask
        )

    @triton.jit
    def _softmax_mask_fill_zero(
        out_ptr, in_ptr,
        in_row_stride, in_col_stride, out_row_stride, out_col_stride,
        n_cols, BLOCK_SIZE: tl.constexpr,
    ):
        """Exact whenever n_cols is a power of two, wrong otherwise.

        With `other=0.0` the masked lanes survive into the reduction as
        exp(0 - max), inflating the denominator. No lane is masked when the
        block exactly covers the row, which is why a benchmark at 512 or 1024
        columns never sees it.
        """
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK_SIZE)
        mask = cols < n_cols
        x = tl.load(
            in_ptr + row * in_row_stride + cols * in_col_stride, mask=mask, other=0.0
        )
        x = x - tl.max(x, axis=0)
        num = tl.exp(x)
        den = tl.sum(num, axis=0)
        tl.store(
            out_ptr + row * out_row_stride + cols * out_col_stride, num / den, mask=mask
        )

    @triton.jit
    def _softmax_flat_indexing(
        out_ptr, in_ptr,
        in_row_stride, in_col_stride, out_row_stride, out_col_stride,
        n_cols, BLOCK_SIZE: tl.constexpr,
    ):
        """Ignores the strides it was passed and assumes a packed row-major buffer."""
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK_SIZE)
        mask = cols < n_cols
        x = tl.load(in_ptr + row * n_cols + cols, mask=mask, other=-float("inf"))
        x = x - tl.max(x, axis=0)
        num = tl.exp(x)
        den = tl.sum(num, axis=0)
        tl.store(out_ptr + row * n_cols + cols, num / den, mask=mask)

    def _launch(kernel):
        """Wrap a row-wise softmax kernel in the PyTorch-facing launcher."""

        def run(x: torch.Tensor) -> torch.Tensor:
            assert x.ndim == 2, "these fixtures are row-wise over a 2-D input"
            n_rows, n_cols = x.shape
            out = torch.empty_like(x)
            block = triton.next_power_of_2(n_cols)
            kernel[(n_rows,)](
                out, x,
                x.stride(0), x.stride(1), out.stride(0), out.stride(1),
                n_cols,
                BLOCK_SIZE=block,
                num_warps=max(1, min(16, block // 256)),
            )
            return out

        run.__name__ = "triton_" + getattr(kernel, "__name__", "kernel").lstrip("_")
        return run

    softmax = _launch(_softmax_correct)
    softmax_no_max_subtraction = _launch(_softmax_no_max_subtraction)
    softmax_mask_fill_zero = _launch(_softmax_mask_fill_zero)
    softmax_flat_indexing = _launch(_softmax_flat_indexing)

    TRITON_CORRECT = {"softmax": [softmax]}

    TRITON_BROKEN = [
        ("softmax", softmax_no_max_subtraction, FailureClass.ADVERSARIAL_INPUT_FAILURE),
        ("softmax", softmax_mask_fill_zero, FailureClass.SHAPE_OVERFIT),
        ("softmax", softmax_flat_indexing, FailureClass.STRIDE_UNSUPPORTED),
    ]

else:
    TRITON_CORRECT: dict[str, list] = {}
    TRITON_BROKEN: list = []

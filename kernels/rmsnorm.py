"""RMSNorm forward, in Triton.

    y = x * rsqrt(mean(x^2) + eps) * w

One program instance per row, accumulating in float32 whatever the input dtype.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

EPS = 1e-6  # matches the reference in kernelprobe.library.tasks.RMS_NORM


@triton.jit
def _rms_norm_fwd_kernel(
    y_ptr, x_ptr, w_ptr,
    x_row_stride, x_col_stride,
    y_row_stride, y_col_stride,
    n_cols, eps,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Steps:

      1. row = tl.program_id(0)                    -- which row this instance owns
      2. cols = tl.arange(0, BLOCK_SIZE)           -- the tile of column indices
         mask = cols < n_cols                      -- BLOCK_SIZE is rounded up to a
                                                      power of two, so the tail is masked

      3. Load x. Unlike the softmax, `other=0.0` is CORRECT here: masked lanes
         enter a sum of squares, and zero contributes nothing to it. In the
         softmax they entered exp(), where zero becomes one and corrupts the
         denominator. The right fill value depends on the reduction, which is
         why "use other=0.0" is not a rule worth memorising.

         Note the two strides. Using `row * n_cols + cols` instead of the strides
         works for contiguous tensors and silently reads the wrong memory for a
         transposed or sliced view. The harness tests both.

      4. Load w (a per-column vector: no row offset, stride 1).

      5. mean_sq = tl.sum(x * x, axis=0) / n_cols
      6. rstd = 1.0 / tl.sqrt(mean_sq + eps)         -- or tl.math.rsqrt
      7. y = x * rstd * w
      8. Store y, masked.

    Accumulation: tl.sum over a float16 or bfloat16 tile accumulates in float32
    by default, which is what you want. Be deliberate if you change it — the
    harness has a detector for kernels that quietly compute at lower precision
    than requested.
    """
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < n_cols

    # Zero is the right fill here: masked lanes add nothing to a sum of squares.
    x = tl.load(
        x_ptr + row * x_row_stride + cols * x_col_stride, mask=mask, other=0.0
    ).to(tl.float32)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)

    # Divide by the true column count, not BLOCK_SIZE, or every non-power-of-two
    # row is normalised by the wrong mean.
    mean_sq = tl.sum(x * x, axis=0) / n_cols
    rstd = 1.0 / tl.sqrt(mean_sq + eps)
    y = x * rstd * w

    tl.store(
        y_ptr + row * y_row_stride + cols * y_col_stride,
        y.to(y_ptr.dtype.element_ty),
        mask=mask,
    )


def rms_norm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """PyTorch-facing launcher. Complete; no changes needed."""
    assert x.ndim == 2, "row-wise over a 2-D input"
    assert weight.ndim == 1 and weight.shape[0] == x.shape[-1]

    n_rows, n_cols = x.shape
    y = torch.empty_like(x)
    block = triton.next_power_of_2(n_cols)

    _rms_norm_fwd_kernel[(n_rows,)](
        y, x, weight,
        x.stride(0), x.stride(1),
        y.stride(0), y.stride(1),
        n_cols, EPS,
        BLOCK_SIZE=block,
        num_warps=max(1, min(16, block // 256)),
    )
    return y

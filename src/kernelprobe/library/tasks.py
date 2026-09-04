"""Reference task definitions.

These use plain PyTorch so the harness can be developed and tested on a machine
without CUDA. On a GPU the candidates under test are Triton kernels; the task
definitions and the harness API are unchanged.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from ..inputs import Distribution, Layout, TensorSpec
from ..task import Task


def _row_param_specs(shape, dtype, distribution, layout, n_params: int):
    """A data tensor plus `n_params` per-feature vectors sized to the last dim."""
    return [TensorSpec(shape, dtype, distribution, layout)] + [
        TensorSpec((shape[-1],), dtype, Distribution.NORMAL, Layout.CONTIGUOUS)
        for _ in range(n_params)
    ]


def _layer_norm(x, weight, bias):
    return F.layer_norm(x, (x.shape[-1],), weight, bias, eps=1e-5)


def _rms_norm(x, weight):
    var = x.pow(2).mean(dim=-1, keepdim=True)
    return x * torch.rsqrt(var + 1e-6) * weight


SOFTMAX = Task(
    name="softmax",
    reference=lambda x: torch.softmax(x, dim=-1),
    benchmark_shape=(128, 512),
    n_inputs=1,
    dtypes=(torch.float32,),
)

LAYER_NORM = Task(
    name="layer_norm",
    reference=_layer_norm,
    benchmark_shape=(128, 512),
    dtypes=(torch.float32,),
    specs_fn=lambda s, d, dist, lay: _row_param_specs(s, d, dist, lay, 2),
)

RMS_NORM = Task(
    name="rms_norm",
    reference=_rms_norm,
    benchmark_shape=(128, 512),
    dtypes=(torch.float32,),
    specs_fn=lambda s, d, dist, lay: _row_param_specs(s, d, dist, lay, 1),
)

ELEMENTWISE_ADD = Task(
    name="elementwise_add",
    reference=lambda x, y: x + y,
    benchmark_shape=(128, 512),
    n_inputs=2,
    dtypes=(torch.float32,),
    supports_non_finite=True,
)

ALL_TASKS = (SOFTMAX, LAYER_NORM, RMS_NORM, ELEMENTWISE_ADD)

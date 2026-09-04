"""A task pairs a trusted reference implementation with how to feed it."""

from __future__ import annotations

import dataclasses
from typing import Callable, Sequence

import torch

from .inputs import Distribution, Layout, TensorSpec

SpecsFn = Callable[[tuple[int, ...], torch.dtype, Distribution, Layout], list[TensorSpec]]


@dataclasses.dataclass(frozen=True, slots=True)
class Task:
    name: str
    #: Trusted implementation, evaluated in float64 to produce ground truth.
    reference: Callable[..., torch.Tensor]
    #: The shape a conventional benchmark would use for this operator.
    benchmark_shape: tuple[int, ...]
    n_inputs: int = 1
    dtypes: Sequence[torch.dtype] = (torch.float32,)
    #: Whether inf/nan inputs are in the operator's domain. Skipped when not.
    supports_non_finite: bool = False
    #: Overrides the default "n_inputs tensors of the same shape" rule.
    specs_fn: SpecsFn | None = None

    def input_specs(
        self,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        distribution: Distribution = Distribution.NORMAL,
        layout: Layout = Layout.CONTIGUOUS,
    ) -> list[TensorSpec]:
        if self.specs_fn is not None:
            return self.specs_fn(shape, dtype, distribution, layout)
        return [
            TensorSpec(shape, dtype, distribution, layout) for _ in range(self.n_inputs)
        ]

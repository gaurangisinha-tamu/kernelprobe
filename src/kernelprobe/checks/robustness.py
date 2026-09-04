"""Checks for kernels that are correct only at the exact benchmarked configuration."""

from __future__ import annotations

import dataclasses

from ..findings import FailureClass, Finding
from ..inputs import NON_CONTIGUOUS, fuzz_sizes
from .base import CheckContext, compare


@dataclasses.dataclass(slots=True)
class ShapeFuzzCheck:
    """Vary the fuzzable dimension away from the benchmark's (usually power-of-two) size."""

    name: str = "shape_fuzz"
    n_shapes: int = 6

    def run(self, ctx: CheckContext) -> list[Finding]:
        dtype = ctx.task.dtypes[0]
        base = ctx.task.benchmark_shape
        findings = []
        for salt, size in enumerate(fuzz_sizes(base[-1], self.n_shapes, ctx.seed)):
            shape = (*base[:-1], size)
            specs = ctx.task.input_specs(shape, dtype)
            findings += compare(
                ctx, specs, FailureClass.SHAPE_OVERFIT, self.name, salt=300 + salt
            )
        return findings


@dataclasses.dataclass(slots=True)
class LayoutCheck:
    """Non-contiguous inputs with identical shape and values.

    A correct kernel cannot distinguish these from the contiguous case; one that
    indexes its input as a flat buffer produces garbage.
    """

    name: str = "layout"

    def run(self, ctx: CheckContext) -> list[Finding]:
        dtype = ctx.task.dtypes[0]
        findings = []
        for salt, layout in enumerate(NON_CONTIGUOUS):
            specs = ctx.task.input_specs(ctx.task.benchmark_shape, dtype, layout=layout)
            findings += compare(
                ctx, specs, FailureClass.STRIDE_UNSUPPORTED, self.name, salt=400 + salt
            )
        return findings


@dataclasses.dataclass(slots=True)
class DtypeCheck:
    """Every dtype the task declares, beyond the first one the baseline covers."""

    name: str = "dtype"

    def run(self, ctx: CheckContext) -> list[Finding]:
        findings = []
        for salt, dtype in enumerate(ctx.task.dtypes[1:]):
            specs = ctx.task.input_specs(ctx.task.benchmark_shape, dtype)
            findings += compare(
                ctx, specs, FailureClass.DTYPE_UNSUPPORTED, self.name, salt=500 + salt
            )
        return findings

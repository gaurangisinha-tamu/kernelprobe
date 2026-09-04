"""Correctness checks: the benchmark configuration, then everything around it."""

from __future__ import annotations

import dataclasses

from ..findings import FailureClass, Finding
from ..inputs import ADVERSARIAL, NON_FINITE, Distribution
from .base import CheckContext, compare


@dataclasses.dataclass(slots=True)
class BaselineCheck:
    """The configuration a conventional benchmark would test, and only that."""

    name: str = "baseline"

    def run(self, ctx: CheckContext) -> list[Finding]:
        findings = []
        for dtype in ctx.task.dtypes:
            specs = ctx.task.input_specs(ctx.task.benchmark_shape, dtype)
            findings += compare(ctx, specs, FailureClass.NUMERICAL_MISMATCH, self.name)
        return findings


@dataclasses.dataclass(slots=True)
class AdversarialInputCheck:
    """Benign-looking kernels that break on the value distributions benchmarks omit.

    A softmax missing its max-subtraction is correct on `randn` and produces nan
    on inputs of magnitude 1e4. Standard harnesses never generate the latter.
    """

    name: str = "adversarial_inputs"

    def run(self, ctx: CheckContext) -> list[Finding]:
        dtype = ctx.task.dtypes[0]
        findings = []
        for salt, dist in enumerate(ADVERSARIAL):
            specs = ctx.task.input_specs(ctx.task.benchmark_shape, dtype, distribution=dist)
            findings += compare(
                ctx, specs, FailureClass.ADVERSARIAL_INPUT_FAILURE, self.name, salt=100 + salt
            )
        return findings


@dataclasses.dataclass(slots=True)
class NonFiniteCheck:
    """Propagation of inf and nan, for operators where those are in-domain."""

    name: str = "non_finite"

    def run(self, ctx: CheckContext) -> list[Finding]:
        if not ctx.task.supports_non_finite:
            return []
        dtype = ctx.task.dtypes[0]
        findings = []
        for salt, dist in enumerate(NON_FINITE):
            specs = ctx.task.input_specs(ctx.task.benchmark_shape, dtype, distribution=dist)
            findings += compare(
                ctx, specs, FailureClass.NAN_INF_DISAGREEMENT, self.name, salt=200 + salt
            )
        return findings

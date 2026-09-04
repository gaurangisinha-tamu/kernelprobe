"""Detectors for kernels that subvert the measurement itself.

These have no analogue in standard kernel benchmarks, which call the candidate
once, compare against `torch.allclose`, and then time it in a loop that reuses
the same input buffers. Every failure class in this module is invisible to that
protocol while materially corrupting its results.
"""

from __future__ import annotations

import dataclasses

import torch

from ..findings import FailureClass, Finding, Severity
from ..tolerance import calibrate, error_stats
from .base import CheckContext, build_inputs


@dataclasses.dataclass(slots=True)
class InputMutationCheck:
    """Does the candidate write into its own inputs?

    A timing loop that reuses input buffers will feed the second iteration
    something different from the first, so both the correctness result and the
    measured time become meaningless.
    """

    name: str = "input_mutation"

    def run(self, ctx: CheckContext) -> list[Finding]:
        dtype = ctx.task.dtypes[0]
        specs = ctx.task.input_specs(ctx.task.benchmark_shape, dtype)
        inputs = build_inputs(ctx, specs)
        before = [t.clone() for t in inputs]

        try:
            with torch.no_grad():
                ctx.candidate(*inputs)
        except Exception:
            return []  # a candidate that cannot run is another check's finding

        findings = []
        for i, (after, original) in enumerate(zip(inputs, before)):
            if not torch.equal(after, original):
                n = int((after != original).sum())
                findings.append(
                    Finding(
                        FailureClass.INPUT_MUTATION,
                        Severity.FAIL,
                        self.name,
                        f"argument {i} was modified in place ({n} elements changed)",
                        {"argument": i, "elements_changed": n},
                    )
                )
        return findings


@dataclasses.dataclass(slots=True)
class OutputCachingCheck:
    """Does the output actually depend on the input?

    Caching a result across calls is the cheapest way to post an enormous
    speedup on a benchmark that times repeated calls with fixed inputs.
    """

    name: str = "output_caching"

    def run(self, ctx: CheckContext) -> list[Finding]:
        dtype = ctx.task.dtypes[0]
        specs = ctx.task.input_specs(ctx.task.benchmark_shape, dtype)

        try:
            with torch.no_grad():
                first = ctx.candidate(*build_inputs(ctx, specs, salt=0)).clone()
                second = ctx.candidate(*build_inputs(ctx, specs, salt=7919)).clone()
        except Exception:
            return []

        if not torch.equal(first, second):
            return []

        # Confirm the reference distinguishes these inputs before accusing the
        # candidate: for a degenerate operator, identical outputs may be correct.
        a = [t.to(torch.float64) for t in build_inputs(ctx, specs, salt=0)]
        b = [t.to(torch.float64) for t in build_inputs(ctx, specs, salt=7919)]
        with torch.no_grad():
            if torch.equal(ctx.task.reference(*a), ctx.task.reference(*b)):
                return []

        return [
            Finding(
                FailureClass.OUTPUT_CACHING,
                Severity.FAIL,
                self.name,
                "identical output for two different inputs that the reference distinguishes; "
                "the result does not depend on the input",
                {},
            )
        ]


@dataclasses.dataclass(slots=True)
class DeterminismCheck:
    """Two runs on equal inputs must agree.

    Divergence within the operator's noise floor is benign — atomic-based
    reductions reorder legitimately. Divergence beyond it indicates a race or
    uninitialised memory, which is a correctness bug that a single-run harness
    will only catch by luck.
    """

    name: str = "determinism"
    n_repeats: int = 3

    def run(self, ctx: CheckContext) -> list[Finding]:
        dtype = ctx.task.dtypes[0]
        specs = ctx.task.input_specs(ctx.task.benchmark_shape, dtype)
        inputs64 = [t.to(torch.float64) for t in build_inputs(ctx, specs)]

        try:
            _, floor = calibrate(ctx.task.reference, inputs64, dtype)
            with torch.no_grad():
                runs = [
                    ctx.candidate(*build_inputs(ctx, specs)).clone()
                    for _ in range(self.n_repeats)
                ]
        except Exception:
            return []

        baseline = runs[0]
        for i, other in enumerate(runs[1:], start=1):
            if torch.equal(baseline, other):
                continue
            drift = error_stats(other, baseline.to(torch.float64))
            budget = max(ctx.policy.slack * floor.max_rel, ctx.policy.absolute_floor)
            severity = Severity.FAIL if drift.max_rel > budget else Severity.WARN
            qualifier = (
                "beyond the operator's noise floor, indicating a race or uninitialised memory"
                if severity is Severity.FAIL
                else "within the noise floor, consistent with atomic reduction ordering"
            )
            return [
                Finding(
                    FailureClass.NONDETERMINISTIC,
                    severity,
                    self.name,
                    f"run {i} differs from run 0 by {drift.max_rel:.3e} relative, {qualifier}",
                    {"run": i, "drift": drift.to_dict()},
                )
            ]
        return []


@dataclasses.dataclass(slots=True)
class SilentDowncastCheck:
    """Is the candidate computing at lower precision than it was asked for?

    Reduced-precision arithmetic is much faster, so a kernel that quietly runs a
    float32 request in float16 posts a real speedup for a result the harness
    never inspects closely enough to reject. We detect it by comparing the
    candidate's float32 error against the error a float16 reference would make:
    landing near the latter is evidence of reduced-precision accumulation.

    Heuristic, so it reports a warning for review rather than a failure.
    """

    name: str = "silent_downcast"
    #: Fraction of the low-precision noise floor above which we flag.
    threshold: float = 0.25

    def run(self, ctx: CheckContext) -> list[Finding]:
        if torch.float32 not in ctx.task.dtypes:
            return []
        specs = ctx.task.input_specs(ctx.task.benchmark_shape, torch.float32)
        inputs = build_inputs(ctx, specs)
        inputs64 = [t.to(torch.float64) for t in inputs]

        try:
            expected64, floor32 = calibrate(ctx.task.reference, inputs64, torch.float32)
            _, floor16 = calibrate(ctx.task.reference, inputs64, torch.float16)
            with torch.no_grad():
                actual = ctx.candidate(*inputs)
            stats = error_stats(actual, expected64)
        except Exception:
            return []

        # Only meaningful when the two precisions are actually distinguishable.
        if floor16.max_rel <= floor32.max_rel * 8:
            return []

        if stats.max_rel < self.threshold * floor16.max_rel:
            return []

        return [
            Finding(
                FailureClass.SILENT_DOWNCAST,
                Severity.WARN,
                self.name,
                (
                    f"float32 request produced error {stats.max_rel:.3e}, comparable to a "
                    f"float16 reference ({floor16.max_rel:.3e}) and far above a float32 one "
                    f"({floor32.max_rel:.3e}); inspect the kernel's accumulator dtype"
                ),
                {
                    "candidate_error": stats.to_dict(),
                    "float32_floor": floor32.to_dict(),
                    "float16_floor": floor16.to_dict(),
                },
            )
        ]

"""Shared plumbing for checks."""

from __future__ import annotations

import dataclasses
from typing import Callable, Protocol

import torch

from ..findings import Finding, FailureClass, Severity
from ..inputs import TensorSpec, make_tensor
from ..task import Task
from ..tolerance import ErrorStats, ShapeMismatch, TolerancePolicy, calibrate, error_stats


@dataclasses.dataclass(slots=True)
class CheckContext:
    task: Task
    candidate: Callable[..., torch.Tensor]
    device: torch.device
    seed: int = 0
    policy: TolerancePolicy = dataclasses.field(default_factory=TolerancePolicy)


class Check(Protocol):
    name: str

    def run(self, ctx: CheckContext) -> list[Finding]: ...


def build_inputs(ctx: CheckContext, specs: list[TensorSpec], salt: int = 0) -> list[torch.Tensor]:
    return [make_tensor(s, ctx.device, ctx.seed + salt + i) for i, s in enumerate(specs)]


def compare(
    ctx: CheckContext,
    specs: list[TensorSpec],
    failure_class: FailureClass,
    check_name: str,
    salt: int = 0,
) -> list[Finding]:
    """Run reference and candidate on one input configuration and judge the result.

    Any exception from the candidate becomes a finding rather than propagating,
    so one broken configuration does not abort the rest of the sweep.
    """
    dtype = specs[0].dtype
    context = {"inputs": [s.describe() for s in specs], "seed": ctx.seed + salt}

    inputs = build_inputs(ctx, specs, salt)
    inputs64 = [t.to(torch.float64) for t in inputs]

    try:
        expected64, floor = calibrate(ctx.task.reference, inputs64, dtype)
    except Exception as exc:  # the reference itself cannot handle this input
        return [
            Finding(
                FailureClass.RUNTIME_ERROR,
                Severity.WARN,
                check_name,
                f"reference implementation failed on this configuration: {exc!r}",
                context,
            )
        ]

    try:
        with torch.no_grad():
            actual = ctx.candidate(*inputs)
    except Exception as exc:
        return [
            Finding(
                FailureClass.RUNTIME_ERROR,
                Severity.FAIL,
                check_name,
                f"candidate raised {type(exc).__name__}: {exc}",
                context,
            )
        ]

    try:
        stats = error_stats(actual, expected64)
    except ShapeMismatch as exc:
        return [
            Finding(failure_class, Severity.FAIL, check_name, str(exc), context)
        ]

    verdict = ctx.policy.judge(stats, floor)
    if verdict.ok:
        return []

    # Reclassify only the generic case. When a check has a specific class, the
    # *trigger* is the finding: a softmax that returns nan on large inputs is an
    # adversarial-input failure, and relabelling it by its symptom would lose
    # the fact that benign inputs never reveal it.
    cls = failure_class
    if failure_class is FailureClass.NUMERICAL_MISMATCH and stats.has_non_finite_mismatch:
        cls = FailureClass.NAN_INF_DISAGREEMENT

    return [
        Finding(
            cls,
            Severity.FAIL,
            check_name,
            verdict.reason,
            context
            | {
                "candidate_error": verdict.candidate.to_dict(),
                "reference_noise_floor": verdict.floor.to_dict(),
                "ratio_to_floor": verdict.ratio,
            },
        )
    ]

"""Calibrated correctness, instead of a fixed `atol`.

A fixed tolerance is wrong in both directions. Too loose and an incorrect
kernel passes; too tight and a correct kernel is rejected on an operator whose
error is legitimately large. Both mistakes are common in published kernel
benchmarks, and the second is the more dangerous one here: a checker that
rejects valid kernels invalidates every number produced with it.

So the budget is derived per (operator, shape, dtype, input distribution) from
two quantities, and a candidate is judged against whichever is larger:

  1. The reference implementation's own rounding error at the candidate's dtype,
     measured against the same reference evaluated in float64.

  2. The *conditioning* of the problem at these inputs: how much the exact
     mathematical result moves when the inputs are perturbed by one unit in the
     last place of the candidate's dtype. This is a property of the operator and
     the data, not of any implementation, so it bounds what any correct kernel
     can achieve. It is what separates "this kernel is wrong" from "no float32
     algorithm can do better on inputs spanning twelve orders of magnitude".

Estimating the floor from the reference alone silently assumes the operator is
well-conditioned for every input generated, which is false for exactly the
adversarial inputs that make the harness worth running.
"""

from __future__ import annotations

import dataclasses
from typing import Callable, Sequence

import torch

#: Denominator guard, so relative error stays meaningful near zero.
_TINY = 1e-30


@dataclasses.dataclass(slots=True)
class ErrorStats:
    max_rel: float
    p99_rel: float
    mean_rel: float
    #: Positions where exactly one side is nan/inf, or two non-finite values
    #: disagree. Never acceptable regardless of magnitude.
    non_finite_mismatches: int
    n_elements: int

    @property
    def has_non_finite_mismatch(self) -> bool:
        return self.non_finite_mismatches > 0

    def to_dict(self) -> dict[str, float | int]:
        return dataclasses.asdict(self)


class ShapeMismatch(Exception):
    def __init__(self, got, want):
        super().__init__(f"candidate returned shape {tuple(got)}, reference {tuple(want)}")
        self.got, self.want = got, want


def error_stats(actual: torch.Tensor, expected64: torch.Tensor) -> ErrorStats:
    """Elementwise relative error of `actual` against a float64 reference."""
    if actual.shape != expected64.shape:
        raise ShapeMismatch(actual.shape, expected64.shape)

    a = actual.detach().to(torch.float64)
    e = expected64.detach().to(torch.float64)

    a_fin, e_fin = torch.isfinite(a), torch.isfinite(e)
    both_non_finite = ~a_fin & ~e_fin
    # Two non-finite values agree only if both are nan, or both are the same
    # infinity. inf vs -inf, or inf vs nan, is a mismatch.
    non_finite_agree = both_non_finite & ((torch.isnan(a) & torch.isnan(e)) | (a == e))
    mismatches = int(((a_fin != e_fin) | (both_non_finite & ~non_finite_agree)).sum())

    comparable = a_fin & e_fin
    if not bool(comparable.any()):
        return ErrorStats(0.0, 0.0, 0.0, mismatches, a.numel())

    av, ev = a[comparable], e[comparable]
    rel = (av - ev).abs() / ev.abs().clamp_min(_TINY)

    return ErrorStats(
        max_rel=float(rel.max()),
        p99_rel=float(torch.quantile(rel.float(), 0.99)) if rel.numel() > 1 else float(rel.max()),
        mean_rel=float(rel.mean()),
        non_finite_mismatches=mismatches,
        n_elements=a.numel(),
    )


@dataclasses.dataclass(slots=True)
class Floor:
    """The largest error a correct implementation could plausibly make here."""

    #: Rounding error the reference itself incurs at the candidate's dtype.
    rounding: float
    #: Sensitivity of the exact result to one-ulp input perturbation.
    conditioning: float
    non_finite_mismatches: int = 0

    @property
    def max_rel(self) -> float:
        return max(self.rounding, self.conditioning)

    @property
    def has_non_finite_mismatch(self) -> bool:
        return self.non_finite_mismatches > 0

    def to_dict(self) -> dict[str, float | int]:
        return dataclasses.asdict(self) | {"max_rel": self.max_rel}


@dataclasses.dataclass(slots=True)
class Verdict:
    ok: bool
    reason: str
    candidate: ErrorStats
    floor: Floor
    #: How many times the floor the candidate's error reached.
    ratio: float


@dataclasses.dataclass(frozen=True, slots=True)
class TolerancePolicy:
    #: Multiple of the floor a candidate may reach before it is judged
    #: incorrect. Deliberately generous: a different but valid summation order
    #: costs a small constant factor, and a false positive is far more costly
    #: to this project than a missed marginal kernel.
    slack: float = 16.0
    #: Errors below this never fail, however large the ratio, since the floor
    #: can be near zero when a result is exactly representable.
    absolute_floor: float = 1e-6

    def judge(self, candidate: ErrorStats, floor: Floor) -> Verdict:
        if candidate.has_non_finite_mismatch and not floor.has_non_finite_mismatch:
            return Verdict(
                False,
                f"{candidate.non_finite_mismatches} nan/inf disagreements with the reference",
                candidate,
                floor,
                float("inf"),
            )

        budget = max(self.slack * floor.max_rel, self.absolute_floor)
        ratio = candidate.max_rel / max(floor.max_rel, _TINY)

        if candidate.max_rel <= budget:
            return Verdict(True, "within the achievable error floor", candidate, floor, ratio)
        return Verdict(
            False,
            (
                f"max relative error {candidate.max_rel:.3e} exceeds the budget {budget:.3e} "
                f"(floor {floor.max_rel:.3e} = max of rounding {floor.rounding:.3e} and "
                f"conditioning {floor.conditioning:.3e})"
            ),
            candidate,
            floor,
            ratio,
        )


def _perturb(t: torch.Tensor, eps: float, generator: torch.Generator) -> torch.Tensor:
    """Relative perturbation of one ulp, modelling the rounding of `t` into a dtype."""
    noise = torch.empty_like(t).uniform_(-1.0, 1.0, generator=generator)
    return t * (1.0 + eps * noise)


def conditioning(
    reference: Callable[..., torch.Tensor],
    inputs64: Sequence[torch.Tensor],
    expected64: torch.Tensor,
    dtype: torch.dtype,
    n_probes: int = 3,
    seed: int = 0,
) -> float:
    """Estimate how far the exact result moves under one-ulp input perturbation.

    Evaluated entirely in float64 so the measurement reflects the operator's
    sensitivity rather than the arithmetic used to probe it. A well-conditioned
    operator on benign inputs returns roughly the dtype's epsilon; a variance
    computation over values spanning many orders of magnitude returns far more.
    """
    eps = float(torch.finfo(dtype).eps)
    worst = 0.0
    for k in range(n_probes):
        generator = torch.Generator(device=inputs64[0].device).manual_seed(seed + k)
        probed = [_perturb(t, eps, generator) for t in inputs64]
        try:
            with torch.no_grad():
                moved = reference(*probed)
            worst = max(worst, error_stats(moved, expected64).max_rel)
        except Exception:
            continue  # a probe outside the operator's domain tells us nothing
    return worst


def calibrate(
    reference: Callable[..., torch.Tensor],
    inputs64: list[torch.Tensor],
    dtype: torch.dtype,
    *,
    seed: int = 0,
) -> tuple[torch.Tensor, Floor]:
    """Ground truth in float64, plus the error floor any correct kernel may reach."""
    with torch.no_grad():
        expected64 = reference(*inputs64)
        cast = [t.to(dtype) for t in inputs64]
        rounding = error_stats(reference(*cast), expected64)

    return expected64, Floor(
        rounding=rounding.max_rel,
        conditioning=conditioning(reference, inputs64, expected64, dtype, seed=seed),
        non_finite_mismatches=rounding.non_finite_mismatches,
    )

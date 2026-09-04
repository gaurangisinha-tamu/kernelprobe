"""Run a suite of checks over a candidate and collect the report."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Iterable, Sequence

import torch

from .checks import Check, CheckContext, default_suite
from .device import default_device, describe
from .findings import CandidateReport
from .task import Task
from .tolerance import TolerancePolicy


def evaluate(
    task: Task,
    candidate: Callable[..., torch.Tensor],
    *,
    candidate_name: str = "candidate",
    checks: Sequence[Check] | None = None,
    device: torch.device | None = None,
    seed: int = 0,
    policy: TolerancePolicy | None = None,
) -> CandidateReport:
    ctx = CheckContext(
        task=task,
        candidate=candidate,
        device=device or default_device(),
        seed=seed,
        policy=policy or TolerancePolicy(),
    )
    report = CandidateReport(
        task=task.name, candidate=candidate_name, environment=describe()
    )
    for check in checks if checks is not None else default_suite():
        report.findings.extend(check.run(ctx))
    return report


def write_reports(reports: Iterable[CandidateReport], path: str | Path) -> Path:
    """Write one JSON object per line, for downstream taxonomy aggregation."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as fh:
        for report in reports:
            fh.write(json.dumps(report.to_dict()) + "\n")
    return path

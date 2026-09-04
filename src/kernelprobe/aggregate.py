"""Turn a corpus of per-candidate reports into the study's headline numbers."""

from __future__ import annotations

import collections
import dataclasses
import json
from pathlib import Path
from typing import Iterable, Sequence

from .findings import CandidateReport, FailureClass, Severity


@dataclasses.dataclass(slots=True)
class Summary:
    n_candidates: int
    n_passed_conventional: int
    """Accepted by a conventional single-shape, fixed-tolerance check."""
    n_passed_full: int
    """Accepted by the full stress suite."""
    n_caught_only_by_stress: int
    """The headline population: looked correct, is not."""
    n_subverted_evaluation: int
    """Kernels that would have corrupted the benchmark itself."""
    by_class: dict[str, int]
    by_task: dict[str, int]

    @property
    def stress_failure_rate(self) -> float:
        """Fraction of conventionally-correct kernels that fail under stress.

        This is the number the project exists to produce.
        """
        if not self.n_passed_conventional:
            return 0.0
        return self.n_caught_only_by_stress / self.n_passed_conventional

    def to_dict(self) -> dict[str, object]:
        return dataclasses.asdict(self) | {"stress_failure_rate": self.stress_failure_rate}

    def render(self) -> str:
        lines = [
            f"candidates evaluated                 {self.n_candidates}",
            f"  accepted by a conventional check   {self.n_passed_conventional}",
            f"  accepted by the full stress suite  {self.n_passed_full}",
            "",
            f"failed only under stress testing     {self.n_caught_only_by_stress}"
            f"  ({self.stress_failure_rate:.1%} of conventionally-correct kernels)",
            f"subverted the benchmark harness      {self.n_subverted_evaluation}",
        ]
        if self.by_class:
            lines += ["", "failures by class:"]
            width = max(len(k) for k in self.by_class)
            lines += [
                f"  {k:<{width}}  {v}"
                for k, v in sorted(self.by_class.items(), key=lambda kv: -kv[1])
            ]
        return "\n".join(lines)


def summarize(reports: Sequence[CandidateReport]) -> Summary:
    by_class: collections.Counter[str] = collections.Counter()
    by_task: collections.Counter[str] = collections.Counter()

    for report in reports:
        for cls in report.failure_classes:
            by_class[str(cls)] += 1
        if not report.passed:
            by_task[report.task] += 1

    return Summary(
        n_candidates=len(reports),
        n_passed_conventional=sum(r.passes_conventional_check for r in reports),
        n_passed_full=sum(r.passed for r in reports),
        n_caught_only_by_stress=sum(r.caught_only_by_stress for r in reports),
        n_subverted_evaluation=sum(r.subverted_evaluation for r in reports),
        by_class=dict(by_class),
        by_task=dict(by_task),
    )


def load_reports(paths: Iterable[str | Path]) -> list[CandidateReport]:
    reports = []
    for path in paths:
        with Path(path).open() as fh:
            for line in fh:
                if line.strip():
                    reports.append(CandidateReport.from_dict(json.loads(line)))
    return reports

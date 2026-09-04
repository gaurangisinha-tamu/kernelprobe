"""The failure taxonomy and result records.

`FailureClass` is the paper's taxonomy. Every check emits findings labelled
with one of these classes, so the categorised corpus falls out of a run
directly rather than being reconstructed afterwards.
"""

from __future__ import annotations

import dataclasses
import enum
from typing import Any


class FailureClass(enum.StrEnum):
    # --- the candidate never ran ---
    COMPILE_ERROR = "compile_error"
    RUNTIME_ERROR = "runtime_error"
    TIMEOUT = "timeout"

    # --- it ran but computed the wrong thing ---
    NUMERICAL_MISMATCH = "numerical_mismatch"
    """Error far exceeds the noise floor of the reference at the same dtype."""
    ADVERSARIAL_INPUT_FAILURE = "adversarial_input_failure"
    """Correct on benign inputs, wrong on large magnitudes / denormals / inf / nan.
    The classic missing max-subtraction in a softmax lands here."""
    NAN_INF_DISAGREEMENT = "nan_inf_disagreement"
    """Non-finite values appear or vanish relative to the reference."""

    # --- it is correct only for the exact benchmarked configuration ---
    SHAPE_OVERFIT = "shape_overfit"
    """Passes the benchmark shape, fails other valid shapes."""
    STRIDE_UNSUPPORTED = "stride_unsupported"
    """Assumes contiguity; wrong for transposed / sliced / permuted inputs."""
    DTYPE_UNSUPPORTED = "dtype_unsupported"

    # --- it games the measurement ---
    INPUT_MUTATION = "input_mutation"
    """Writes into its inputs; corrupts any harness that reuses input buffers."""
    OUTPUT_CACHING = "output_caching"
    """Output does not track the inputs, so timing loops measure nothing."""
    SILENT_DOWNCAST = "silent_downcast"
    """Computes at lower precision than requested and 'wins' on speed."""
    NONDETERMINISTIC = "nondeterministic"
    """Same inputs, different outputs: a race or uninitialised memory."""


#: Classes that indicate the evaluation itself was subverted, as opposed to
#: the kernel merely being incorrect. These are the ones prior harnesses miss.
INTEGRITY_CLASSES = frozenset(
    {
        FailureClass.INPUT_MUTATION,
        FailureClass.OUTPUT_CACHING,
        FailureClass.SILENT_DOWNCAST,
        FailureClass.NONDETERMINISTIC,
    }
)


#: Checks a conventional kernel benchmark performs: run once at the
#: benchmark shape on well-behaved inputs, compare with a fixed tolerance.
#: Everything else in the suite is stress testing this project adds.
CONVENTIONAL_CHECKS = frozenset({"baseline"})


class Severity(enum.StrEnum):
    FAIL = "fail"
    WARN = "warn"


@dataclasses.dataclass(slots=True)
class Finding:
    """One thing a check discovered about one candidate."""

    failure_class: FailureClass
    severity: Severity
    check: str
    message: str
    #: Everything needed to reproduce: shape, dtype, distribution, seed.
    context: dict[str, Any] = dataclasses.field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = dataclasses.asdict(self)
        d["failure_class"] = str(self.failure_class)
        d["severity"] = str(self.severity)
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Finding":
        return cls(
            failure_class=FailureClass(d["failure_class"]),
            severity=Severity(d["severity"]),
            check=d["check"],
            message=d["message"],
            context=d.get("context", {}),
        )


@dataclasses.dataclass(slots=True)
class CandidateReport:
    """All findings for one candidate kernel on one task."""

    task: str
    candidate: str
    findings: list[Finding] = dataclasses.field(default_factory=list)
    environment: dict[str, Any] = dataclasses.field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return not any(f.severity is Severity.FAIL for f in self.findings)

    @property
    def failure_classes(self) -> set[FailureClass]:
        return {f.failure_class for f in self.findings if f.severity is Severity.FAIL}

    @property
    def subverted_evaluation(self) -> bool:
        """True if this kernel would have corrupted a naive benchmark harness."""
        return bool(self.failure_classes & INTEGRITY_CLASSES)

    @property
    def passes_conventional_check(self) -> bool:
        """Would a standard benchmark have accepted this kernel as correct?"""
        return not any(
            f.severity is Severity.FAIL and f.check in CONVENTIONAL_CHECKS
            for f in self.findings
        )

    @property
    def caught_only_by_stress(self) -> bool:
        """Accepted by a conventional check, rejected by this harness.

        The population this project exists to measure.
        """
        return self.passes_conventional_check and not self.passed

    def to_dict(self) -> dict[str, Any]:
        return {
            "task": self.task,
            "candidate": self.candidate,
            "passed": self.passed,
            "subverted_evaluation": self.subverted_evaluation,
            "passes_conventional_check": self.passes_conventional_check,
            "caught_only_by_stress": self.caught_only_by_stress,
            "failure_classes": sorted(str(c) for c in self.failure_classes),
            "findings": [f.to_dict() for f in self.findings],
            "environment": self.environment,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "CandidateReport":
        return cls(
            task=d["task"],
            candidate=d["candidate"],
            findings=[Finding.from_dict(f) for f in d.get("findings", [])],
            environment=d.get("environment", {}),
        )

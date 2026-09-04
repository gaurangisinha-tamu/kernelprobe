"""Evaluate one candidate, in this process, reporting JSON on stdout.

Invoked as a subprocess by `sandbox.evaluate_source`. Kept deliberately small:
anything that survives to print a report has not crashed the interpreter, and
anything that does crash it is handled by the parent.
"""

from __future__ import annotations

import json
import sys
import traceback
import types

from .findings import CandidateReport, FailureClass, Finding, Severity
from .registry import get_task
from .runner import evaluate


def load_from_source(source: str, entrypoint: str):
    """Execute candidate source in a fresh module namespace and pull out its entrypoint."""
    module = types.ModuleType("candidate_under_test")
    exec(compile(source, "<candidate>", "exec"), module.__dict__)
    try:
        return module.__dict__[entrypoint]
    except KeyError:
        raise AttributeError(f"source defines no {entrypoint!r}") from None


def main() -> int:
    job = json.load(sys.stdin)
    name = job.get("name", "candidate")

    def fail(failure_class: FailureClass, message: str) -> int:
        report = CandidateReport(task=job.get("task", "?"), candidate=name)
        report.findings.append(
            Finding(failure_class, Severity.FAIL, "load", message, {})
        )
        json.dump(report.to_dict(), sys.stdout)
        return 0

    try:
        task = get_task(job["task"])
    except KeyError as exc:
        return fail(FailureClass.RUNTIME_ERROR, str(exc))

    try:
        candidate = load_from_source(job["source"], job["entrypoint"])
    except Exception:
        # Import-time failures include Triton compilation errors, which surface
        # when the kernel is JIT-compiled rather than when the file is parsed.
        return fail(FailureClass.COMPILE_ERROR, traceback.format_exc(limit=6).strip())

    report = evaluate(task, candidate, candidate_name=name, seed=job.get("seed", 0))
    json.dump(report.to_dict(), sys.stdout)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

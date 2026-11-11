"""Evaluate one candidate, in this process, reporting JSON on stdout.

Invoked as a subprocess by `sandbox.evaluate_source`. Kept deliberately small:
anything that survives to print a report has not crashed the interpreter, and
anything that does crash it is handled by the parent.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import traceback
from pathlib import Path

from .findings import CandidateReport, FailureClass, Finding, Severity
from .registry import get_task
from .runner import evaluate


def load_from_source(source: str, entrypoint: str, directory: Path):
    """Import candidate source as a real module file and pull out its entrypoint.

    The source is written to disk rather than exec'd from a string because
    `@triton.jit` reads a kernel's source back with `inspect.getsourcelines`,
    which fails for code with no backing file. A harness that exec's strings
    therefore reports every Triton candidate as a compile error.
    """
    path = directory / "candidate_under_test.py"
    path.write_text(source)
    spec = importlib.util.spec_from_file_location("candidate_under_test", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    try:
        return getattr(module, entrypoint)
    except AttributeError:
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

    # The file must outlive evaluation, not just import: Triton may consult
    # the source again when it compiles each new specialisation.
    with tempfile.TemporaryDirectory(prefix="kernelprobe-") as tmp:
        try:
            candidate = load_from_source(job["source"], job["entrypoint"], Path(tmp))
        except Exception:
            # Import-time failures include Triton decoration errors; errors in
            # the kernel body surface later, at first launch, as runtime errors.
            return fail(FailureClass.COMPILE_ERROR, traceback.format_exc(limit=6).strip())

        report = evaluate(task, candidate, candidate_name=name, seed=job.get("seed", 0))
    json.dump(report.to_dict(), sys.stdout)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Run a candidate in its own process.

Generated kernels do things that end a process: illegal memory access aborts
the CUDA context, an unmasked load segfaults, a miscomputed grid hangs. None of
those can be caught with `try`, so evaluation of untrusted code happens in a
subprocess whose death is itself a result.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from .findings import CandidateReport, FailureClass, Finding, Severity

_SRC_ROOT = str(Path(__file__).resolve().parent.parent)


def _crash_report(task: str, name: str, failure_class: FailureClass, message: str) -> CandidateReport:
    report = CandidateReport(task=task, candidate=name)
    report.findings.append(Finding(failure_class, Severity.FAIL, "sandbox", message, {}))
    return report


def evaluate_source(
    task: str,
    source: str,
    entrypoint: str,
    *,
    name: str = "candidate",
    seed: int = 0,
    timeout: float = 300.0,
) -> CandidateReport:
    """Evaluate candidate `source` against `task`, isolated from this process."""
    job = json.dumps(
        {"task": task, "source": source, "entrypoint": entrypoint, "name": name, "seed": seed}
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [_SRC_ROOT, env.get("PYTHONPATH", "")]))

    try:
        proc = subprocess.run(
            [sys.executable, "-m", "kernelprobe.worker"],
            input=job,
            capture_output=True,
            text=True,
            timeout=timeout,
            env=env,
        )
    except subprocess.TimeoutExpired:
        return _crash_report(
            task,
            name,
            FailureClass.TIMEOUT,
            f"did not terminate within {timeout:g}s; likely a hung grid or an unbounded loop",
        )

    if proc.returncode != 0 or not proc.stdout.strip():
        tail = (proc.stderr or "").strip().splitlines()[-12:]
        return _crash_report(
            task,
            name,
            FailureClass.RUNTIME_ERROR,
            f"worker exited with code {proc.returncode}\n" + "\n".join(tail),
        )

    try:
        return CandidateReport.from_dict(json.loads(proc.stdout))
    except (json.JSONDecodeError, KeyError) as exc:
        return _crash_report(
            task, name, FailureClass.RUNTIME_ERROR, f"unparseable worker output: {exc}"
        )

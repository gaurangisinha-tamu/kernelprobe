"""Correctness of the kernels in `kernels/`, on GPU.

Skipped without CUDA. These run the full stress suite rather than a single
allclose at one shape, so a kernel passing here handles non-contiguous inputs,
prime column counts and degenerate value distributions too.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from kernelprobe.device import has_triton
from kernelprobe.findings import Severity
from kernelprobe.sandbox import evaluate_source

KERNELS = Path(__file__).resolve().parent.parent / "kernels"

pytestmark = pytest.mark.skipif(not has_triton(), reason="needs a CUDA device with Triton")

CASES = [
    ("rmsnorm.py", "rms_norm", "rms_norm"),
]


@pytest.mark.parametrize("filename,entrypoint,task", CASES, ids=[c[1] for c in CASES])
def test_kernel_passes_the_stress_suite(filename, entrypoint, task):
    report = evaluate_source(
        task, (KERNELS / filename).read_text(), entrypoint, name=entrypoint
    )
    assert report.passed, "\n".join(
        f"{f.check}/{f.failure_class}: {f.message}"
        for f in report.findings
        if f.severity is Severity.FAIL
    )

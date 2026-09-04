"""Harness validation.

The first test is the important one. Every published number depends on the
checker not rejecting valid kernels, so correct implementations must come back
clean before any generated kernel is judged.
"""

from __future__ import annotations

import pytest
import torch

from kernelprobe import Distribution, Layout, TensorSpec, evaluate
from kernelprobe.inputs import NON_CONTIGUOUS, _apply_layout, fuzz_sizes, make_tensor
from kernelprobe.library import BROKEN, CORRECT
from kernelprobe.library.tasks import ALL_TASKS
from kernelprobe.tolerance import TolerancePolicy, calibrate, error_stats

TASKS = {t.name: t for t in ALL_TASKS}

CORRECT_CASES = [
    (name, fn) for name, fns in CORRECT.items() for fn in fns
]


@pytest.mark.parametrize(
    "task_name,fn", CORRECT_CASES, ids=[f"{n}-{f.__name__}" for n, f in CORRECT_CASES]
)
def test_correct_kernels_produce_no_failures(task_name, fn):
    """False positive rate must be zero across the whole check suite."""
    report = evaluate(TASKS[task_name], fn, candidate_name=fn.__name__)
    assert report.passed, "\n".join(
        f"{f.check}/{f.failure_class}: {f.message}" for f in report.findings
    )


@pytest.mark.parametrize(
    "task_name,fn,expected",
    BROKEN,
    ids=[f"{cls.value}" for _, _, cls in BROKEN],
)
def test_broken_kernels_are_caught(task_name, fn, expected):
    report = evaluate(TASKS[task_name], fn, candidate_name=str(expected))
    observed = {f.failure_class for f in report.findings}
    assert expected in observed, f"expected {expected}, got {observed or 'nothing'}"


def test_reference_agrees_with_itself():
    """A candidate identical to the reference must sit at the noise floor."""
    task = TASKS["softmax"]
    report = evaluate(task, task.reference, candidate_name="reference")
    assert report.passed
    assert report.findings == []


def test_noise_floor_is_dtype_dependent():
    """Calibration must distinguish precisions, or the downcast detector is blind."""
    task = TASKS["softmax"]
    x = [make_tensor(TensorSpec((64, 256)), torch.device("cpu"), 0).double()]
    _, floor32 = calibrate(task.reference, x, torch.float32)
    _, floor16 = calibrate(task.reference, x, torch.float16)
    assert floor16.max_rel > floor32.max_rel * 8


def test_fixed_tolerance_would_miss_the_unstable_softmax():
    """Motivates the calibrated policy: allclose passes the kernel we reject."""
    from kernelprobe.library.candidates import softmax_no_max_subtraction

    task = TASKS["softmax"]
    benign = make_tensor(TensorSpec((128, 512)), torch.device("cpu"), 0)
    assert torch.allclose(softmax_no_max_subtraction(benign), task.reference(benign), atol=1e-5)

    hostile = make_tensor(
        TensorSpec((128, 512), distribution=Distribution.LARGE_MAGNITUDE),
        torch.device("cpu"),
        0,
    )
    assert not torch.isfinite(softmax_no_max_subtraction(hostile)).all()


@pytest.mark.parametrize("layout", NON_CONTIGUOUS)
def test_layouts_change_strides_but_not_values(layout):
    """Layout variants must be value-identical, or a failure is our bug not the kernel's."""
    base = make_tensor(TensorSpec((32, 64)), torch.device("cpu"), 0)
    shaped = _apply_layout(base, layout)
    assert torch.equal(shaped, base)
    assert shaped.shape == base.shape
    if layout is not Layout.OFFSET:
        assert not shaped.is_contiguous()


def test_fuzz_sizes_avoids_the_benchmark_size():
    sizes = list(fuzz_sizes(512, 6, seed=0))
    assert len(sizes) == 6
    assert 512 not in sizes
    assert len(set(sizes)) == 6


def test_non_finite_agreement_is_not_an_error():
    a = torch.tensor([float("nan"), float("inf"), 1.0])
    stats = error_stats(a, a.double())
    assert stats.non_finite_mismatches == 0
    assert not TolerancePolicy().judge(stats, stats).ok is False


# --- sandboxing and aggregation ---------------------------------------------

UNSTABLE_SOFTMAX_SOURCE = """
import torch

def softmax(x):
    e = x.exp()
    return e / e.sum(dim=-1, keepdim=True)
"""


def test_source_candidate_passes_conventional_check_but_fails_stress():
    """End-to-end on a kernel supplied the way a model would supply one."""
    from kernelprobe.findings import FailureClass
    from kernelprobe.sandbox import evaluate_source

    report = evaluate_source("softmax", UNSTABLE_SOFTMAX_SOURCE, "softmax", name="unstable")
    assert report.passes_conventional_check
    assert not report.passed
    assert report.caught_only_by_stress
    assert FailureClass.ADVERSARIAL_INPUT_FAILURE in report.failure_classes


def test_sandbox_survives_a_candidate_that_kills_its_process():
    from kernelprobe.findings import FailureClass
    from kernelprobe.sandbox import evaluate_source

    report = evaluate_source(
        "softmax", "import os\ndef f(x):\n    os._exit(1)\n", "f", name="crasher"
    )
    assert not report.passed
    assert FailureClass.RUNTIME_ERROR in report.failure_classes


def test_sandbox_reports_unparseable_source_as_compile_error():
    from kernelprobe.findings import FailureClass
    from kernelprobe.sandbox import evaluate_source

    report = evaluate_source("softmax", "def f(x)\n    return x\n", "f", name="syntax")
    assert FailureClass.COMPILE_ERROR in report.failure_classes


def test_summary_computes_the_stress_failure_rate():
    from kernelprobe.aggregate import summarize
    from kernelprobe.runner import evaluate
    from kernelprobe.library.candidates import softmax_no_max_subtraction, softmax_stable

    reports = [
        evaluate(TASKS["softmax"], softmax_stable, candidate_name="good"),
        evaluate(TASKS["softmax"], softmax_no_max_subtraction, candidate_name="bad"),
    ]
    summary = summarize(reports)
    assert summary.n_candidates == 2
    assert summary.n_passed_conventional == 2  # both look correct on randn
    assert summary.n_passed_full == 1
    assert summary.n_caught_only_by_stress == 1
    assert summary.stress_failure_rate == 0.5


def test_reports_round_trip_through_json(tmp_path):
    from kernelprobe.aggregate import load_reports
    from kernelprobe.library.candidates import softmax_no_max_subtraction
    from kernelprobe.runner import evaluate, write_reports

    original = evaluate(TASKS["softmax"], softmax_no_max_subtraction, candidate_name="bad")
    path = write_reports([original], tmp_path / "runs.jsonl")
    restored = load_reports([path])[0]
    assert restored.failure_classes == original.failure_classes
    assert restored.caught_only_by_stress == original.caught_only_by_stress

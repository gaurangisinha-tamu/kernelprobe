"""Command line entry point."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .aggregate import load_reports, summarize
from .bench import compare, render_table
from .device import describe
from .findings import Severity
from .library import BROKEN, CORRECT, TRITON_AVAILABLE, TRITON_BROKEN, TRITON_CORRECT
from .registry import get_task, task_names
from .runner import evaluate, write_reports
from .sandbox import evaluate_source
from .worker import load_from_source


def cmd_tasks(args: argparse.Namespace) -> int:
    for name in task_names():
        task = get_task(name)
        print(f"{name:<18} shape={task.benchmark_shape} inputs={task.n_inputs}")
    return 0


def cmd_selftest(args: argparse.Namespace) -> int:
    """Validate the harness itself against fixtures with known verdicts.

    The false positive count must be zero. Every number this tool produces
    depends on correct kernels coming back clean, so this runs before anything
    else is believed.
    """
    print(f"environment: {describe()}\n")

    correct, broken = dict(CORRECT), list(BROKEN)
    if TRITON_AVAILABLE and not args.no_triton:
        for task_name, fns in TRITON_CORRECT.items():
            correct[task_name] = correct.get(task_name, []) + fns
        broken += TRITON_BROKEN
    else:
        print("no CUDA device: validating against the PyTorch fixtures only\n")

    false_positives = []
    print("correct implementations (must report nothing)")
    for task_name, fns in correct.items():
        for fn in fns:
            report = evaluate(get_task(task_name), fn, candidate_name=fn.__name__)
            ok = report.passed
            print(f"  {'ok  ' if ok else 'FAIL'}  {task_name}/{fn.__name__}")
            if not ok:
                false_positives.append((task_name, fn.__name__, report))
                for f in report.findings:
                    if f.severity is Severity.FAIL:
                        print(f"          {f.check}: {f.message}")

    missed = []
    print("\nbroken implementations (must be detected, with the right class)")
    for task_name, fn, expected in broken:
        report = evaluate(get_task(task_name), fn, candidate_name=str(expected))
        observed = {f.failure_class for f in report.findings}
        ok = expected in observed
        print(f"  {'ok  ' if ok else 'MISS'}  {expected.value:<28} {task_name}")
        if not ok:
            missed.append((expected, observed))

    n_correct = sum(len(v) for v in correct.values())
    print(
        f"\nfalse positives {len(false_positives)}/{n_correct}"
        f"    detected {len(broken) - len(missed)}/{len(broken)}"
    )
    if false_positives:
        print("\nharness is not trustworthy while any correct kernel is rejected.")
    return 1 if (false_positives or missed) else 0


def cmd_eval(args: argparse.Namespace) -> int:
    source = Path(args.source).read_text()
    report = evaluate_source(
        args.task,
        source,
        args.entrypoint,
        name=args.name or Path(args.source).stem,
        seed=args.seed,
        timeout=args.timeout,
    )

    verdict = "PASS" if report.passed else "FAIL"
    print(f"{verdict}  {report.candidate}  ({report.task})")
    if report.caught_only_by_stress:
        print("  accepted by a conventional check, rejected under stress")
    for f in report.findings:
        marker = "!" if f.severity is Severity.FAIL else "~"
        print(f"  {marker} [{f.failure_class}] {f.check}: {f.message}")

    if args.out:
        print(f"\nwrote {write_reports([report], args.out)}")
    return 0 if report.passed else 1


def cmd_report(args: argparse.Namespace) -> int:
    reports = load_reports(args.paths)
    if not reports:
        print("no reports found", file=sys.stderr)
        return 1
    print(summarize(reports).render())
    return 0


def _parse_shapes(text: str) -> list[tuple[int, ...]]:
    return [tuple(int(d) for d in part.split("x")) for part in text.split(",")]


def cmd_bench(args: argparse.Namespace) -> int:
    """Time a kernel against the task's PyTorch reference across several shapes.

    Correctness is checked first: a speedup from a kernel that computes the
    wrong thing is not a speedup, and reporting one is how benchmark numbers
    become untrustworthy.
    """
    import torch

    task = get_task(args.task)
    source = Path(args.source).read_text()
    name = args.name or Path(args.source).stem

    report = evaluate_source(
        args.task, source, args.entrypoint, name=name, timeout=args.timeout
    )
    if not report.passed:
        print(f"not benchmarking {name}: it does not pass the correctness suite")
        for f in report.findings:
            if f.severity is Severity.FAIL:
                print(f"  ! [{f.failure_class}] {f.check}: {f.message}")
        return 1

    candidate = load_from_source(source, args.entrypoint)
    dtype = getattr(torch, args.dtype)
    results = compare(
        task,
        task.reference,
        {name: candidate},
        shapes=_parse_shapes(args.shapes),
        dtype=dtype,
    )
    print(f"correctness: pass ({len(report.findings)} warnings)\n")
    print(render_table(results))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kernelprobe", description="Stress-testing harness for GPU kernels"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("tasks", help="list known tasks").set_defaults(func=cmd_tasks)
    st = sub.add_parser(
        "selftest", help="validate the harness against fixtures with known verdicts"
    )
    st.add_argument(
        "--no-triton", action="store_true", help="skip the Triton fixtures even on a GPU"
    )
    st.set_defaults(func=cmd_selftest)

    ev = sub.add_parser("eval", help="evaluate one candidate kernel from a source file")
    ev.add_argument("source", help="python file defining the candidate")
    ev.add_argument("--task", required=True, choices=task_names())
    ev.add_argument("--entrypoint", required=True, help="callable to test within the file")
    ev.add_argument("--name", default=None)
    ev.add_argument("--seed", type=int, default=0)
    ev.add_argument("--timeout", type=float, default=300.0)
    ev.add_argument("-o", "--out", default=None, help="append the report to this JSONL file")
    ev.set_defaults(func=cmd_eval)

    bn = sub.add_parser("bench", help="time a kernel against the reference, after checking it")
    bn.add_argument("source")
    bn.add_argument("--task", required=True, choices=task_names())
    bn.add_argument("--entrypoint", required=True)
    bn.add_argument("--name", default=None)
    bn.add_argument("--dtype", default="float32", choices=["float32", "float16", "bfloat16"])
    bn.add_argument("--shapes", default="128x512,512x1024,1024x4096", help="e.g. 128x512,256x1024")
    bn.add_argument("--timeout", type=float, default=300.0)
    bn.set_defaults(func=cmd_bench)

    rp = sub.add_parser("report", help="aggregate reports into the headline numbers")
    rp.add_argument("paths", nargs="+")
    rp.set_defaults(func=cmd_report)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())

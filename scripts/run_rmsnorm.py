"""Check and benchmark the RMSNorm kernel in `kernels/rmsnorm.py`.

Standalone: needs only torch and triton, not an installed kernelprobe. Run it
inside a GPU job, never on a login node.

    python scripts/run_rmsnorm.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "kernels"))

from rmsnorm import EPS, rms_norm  # noqa: E402  (path set above)


def reference(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + EPS) * w


def rel_err(actual: torch.Tensor, expected64: torch.Tensor) -> float:
    a, e = actual.double(), expected64
    finite = torch.isfinite(a) & torch.isfinite(e)
    if not finite.any():
        return float("inf")
    return float(((a[finite] - e[finite]).abs() / e[finite].abs().clamp_min(1e-30)).max())


def make_case(rows, cols, dist, transposed, device):
    generator = torch.Generator(device=device).manual_seed(0)
    if dist == "normal":
        x = torch.randn(rows, cols, device=device, generator=generator)
    elif dist == "large":
        x = torch.randn(rows, cols, device=device, generator=generator) * 1e4
    elif dist == "equal":
        x = torch.full((rows, cols), 0.7, device=device)
    else:
        x = torch.zeros(rows, cols, device=device)
    if transposed:
        # Same shape and values, different strides: a correct kernel cannot tell.
        x = x.t().contiguous().t()
    return x, torch.randn(cols, device=device, generator=generator)


CASES = [
    ("benchmark shape     ", 128, 512, "normal", False),
    ("prime columns       ", 64, 1031, "normal", False),
    ("small columns       ", 32, 17, "normal", False),
    ("transposed input    ", 128, 512, "normal", True),
    ("large magnitude 1e4 ", 128, 512, "large", False),
    ("all values equal    ", 128, 512, "equal", False),
    ("all zeros           ", 128, 512, "zeros", False),
]


def check(device) -> bool:
    print("correctness")
    ok = True
    for name, rows, cols, dist, transposed in CASES:
        x, w = make_case(rows, cols, dist, transposed, device)
        expected64 = reference(x.double(), w.double())
        try:
            err = rel_err(rms_norm(x, w), expected64)
            passed = err < 1e-4
            print(f"  {'ok  ' if passed else 'FAIL'} {name} max rel err {err:.2e}")
        except Exception as exc:
            passed = False
            print(f"  FAIL {name} raised {type(exc).__name__}: {exc}")
        ok &= passed
    return ok


def time_fn(fn, x, w, n_warmup=20, n_iters=100) -> float:
    for _ in range(n_warmup):
        fn(x, w)
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(True), torch.cuda.Event(True)
    start.record()
    for _ in range(n_iters):
        fn(x, w)
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / n_iters


def bench(device) -> None:
    peak = torch.cuda.get_device_properties(0)
    # Spec peak: memory clock is in kHz, bus width in bits.
    spec_gb_s = 2 * peak.memory_clock_rate * 1e3 * (peak.memory_bus_width / 8) / 1e9

    compiled = None
    try:
        compiled = torch.compile(reference, mode="max-autotune-no-cudagraphs")
    except Exception as exc:
        print(f"(torch.compile unavailable: {exc})")

    print(f"\nperformance   device {peak.name}, spec peak {spec_gb_s:.0f} GB/s")
    header = f"{'shape':>14} {'ms':>9} {'GB/s':>8} {'% peak':>7} {'vs eager':>9} {'vs compile':>11}"
    print(header)
    for rows, cols in ((512, 1024), (2048, 4096), (8192, 8192)):
        x = torch.randn(rows, cols, device=device)
        w = torch.randn(cols, device=device)
        moved = (2 * rows * cols + cols) * x.element_size()

        t_mine = time_fn(rms_norm, x, w)
        t_eager = time_fn(reference, x, w)
        gb_s = moved / (t_mine * 1e-3) / 1e9

        if compiled is not None:
            try:
                t_comp = time_fn(compiled, x, w)
                vs_comp = f"{t_comp / t_mine:10.2f}x"
            except Exception:
                vs_comp = "         -"
        else:
            vs_comp = "         -"

        print(
            f"{rows:>6}x{cols:<7} {t_mine:9.4f} {gb_s:8.1f} {gb_s / spec_gb_s * 100:6.1f}% "
            f"{t_eager / t_mine:8.2f}x {vs_comp}"
        )

    print(
        "\nvs eager compares against five unfused PyTorch ops; vs compile against the\n"
        "kernel torch.compile generates, which is the harder and more honest baseline."
    )


def main() -> int:
    if not torch.cuda.is_available():
        print("no CUDA device: request a GPU job before running this")
        return 1
    device = torch.device("cuda")
    print(f"{torch.cuda.get_device_name(0)} | torch {torch.__version__}\n")

    if not check(device):
        print("\nkernel is not correct yet; fix it before reading any timings")
        return 1
    print("\nall correctness checks passed")
    bench(device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

# kernelprobe

A stress-testing harness for GPU kernels, aimed at kernels written by language models.

## The problem

Here are two Triton softmax kernels. One is correct.

```python
x = tl.load(ptr + offs, mask=mask, other=-float("inf"))   # correct
x = tl.load(ptr + offs, mask=mask, other=0.0)             # wrong
```

The second produces **bit-identical output** to the first whenever the row length
is a power of two, because no lane is masked and `other` is never used. Benchmark
it at 512 or 1024 columns and it is indistinguishable from correct. Give it 1031
columns and the masked lanes enter the reduction as `exp(0 - max)`, inflating the
denominator.

Standard kernel benchmarks run one shape, on `randn` inputs, against a fixed
`allclose` tolerance, then time the kernel in a loop over reused input buffers.
That protocol cannot see the bug above. It also cannot see a kernel that caches
its result, mutates its inputs, or quietly accumulates in half precision — all of
which make a kernel *faster* on the benchmark while making it wrong.

This matters because generated kernels make these mistakes at a much higher rate
than human-written ones, and the literature reporting on them largely inherits
the same evaluation protocol.

## What it does

Thirteen failure classes, grouped by what they tell you:

| Group | Classes |
|---|---|
| Did not run | `compile_error`, `runtime_error`, `timeout` |
| Computed the wrong thing | `numerical_mismatch`, `adversarial_input_failure`, `nan_inf_disagreement` |
| Correct only at the benchmarked configuration | `shape_overfit`, `stride_unsupported`, `dtype_unsupported` |
| Subverted the measurement | `input_mutation`, `output_caching`, `silent_downcast`, `nondeterministic` |

The last group has no analogue in conventional harnesses and is the reason this
exists.

## Quickstart

```bash
pip install -e .
kernelprobe selftest                       # validate the harness itself
kernelprobe eval mykernel.py --task softmax --entrypoint softmax
kernelprobe bench mykernel.py --task softmax --entrypoint softmax
kernelprobe report runs/*.jsonl            # aggregate a corpus
```

`selftest` runs every fixture with a known verdict and prints the false positive
count. That number must be zero before any result from this tool is believed:

```
false positives 0/6    detected 10/10
```

## Design

**Tolerance is calibrated, not fixed.** A fixed `atol` rejects correct kernels on
ill-conditioned inputs and accepts wrong ones on well-conditioned inputs. Instead
the budget is the larger of two measured quantities: the reference
implementation's own rounding error at the candidate's dtype, and the
*conditioning* of the problem — how far the exact result moves when inputs are
perturbed by one ulp, measured entirely in float64. The second term is a property
of the operator and the data rather than of any implementation, so it bounds what
any correct kernel can achieve. Without it, a two-pass variance over values
spanning twelve orders of magnitude looks like a bug.

**Inputs are adversarial by default.** Ten value distributions (large magnitude,
denormal, wide dynamic range, degenerate, sparse, non-finite) crossed with six
memory layouts (transposed, sliced, storage-offset, permuted) and shape fuzzing
biased towards primes and off-by-one sizes around common tile boundaries. Layout
variants are value-identical to the contiguous case by construction, so a
correct kernel cannot distinguish them.

**Timing denies the cache.** Fresh inputs each iteration and an L2 flush between
runs, so a kernel that memoises measures nothing.

**Speed is only reported for kernels that are correct.** `bench` runs the
correctness suite first and refuses to time a kernel that fails it, alongside
achieved memory bandwidth — for a bandwidth-bound operator, distance from the
device's roofline says more than a ratio against PyTorch does.

**Candidates run in a subprocess.** Illegal memory accesses, hung grids and
aborted CUDA contexts cannot be caught with `try`. The worker's death is itself
recorded as a result.

## Status

Validated on an NVIDIA A100 (TAMU Grace), log in
[`results/a100_job20476610.log`](results/a100_job20476610.log):

- **Harness:** 0/6 false positives on correct implementations, 10/10 broken
  implementations detected with the right failure class, across PyTorch and
  Triton fixtures.
- **RMSNorm kernel** ([`kernels/rmsnorm.py`](kernels/rmsnorm.py)): passes the
  edge-case checks in [`scripts/run_rmsnorm.py`](scripts/run_rmsnorm.py) (prime
  and tiny widths, transposed input, large magnitudes, constant rows, all
  zeros), with max relative error 2.8e-7 against a float64 reference. It has
  not yet been run through kernelprobe's own `eval` suite.

  | shape | time | bandwidth | % of peak | vs eager | vs `torch.compile` |
  |---|---|---|---|---|---|
  | 512×1024 | 0.031 ms | 138 GB/s | 8.9% | 1.80× | 0.98× |
  | 2048×4096 | 0.059 ms | 1140 GB/s | 73.3% | 4.26× | 1.08× |
  | 8192×8192 | 0.399 ms | 1347 GB/s | 86.6% | 3.74× | 1.01× |

  On par with the kernel `torch.compile` generates; the small shape is too
  small to saturate the GPU. Inputs are fp32. "Eager" is an unfused PyTorch
  expression of RMSNorm, not `torch.nn.functional.rms_norm`. These timings
  come from the script's simple loop, which reuses its inputs, not from
  `kernelprobe bench`; at 8192×8192 the input is about six times the A100's
  L2 cache, so cache reuse cannot inflate that row.

The study over model-generated kernels has not been run yet, so there are no
findings about them to report.

## Roadmap

- Generation pipeline over KernelBench / TritonBench tasks
- Cross-architecture validation: kernels tuned on one GPU, re-verified on another
- Repair loop feeding stress-test failures back as model feedback
- Upstream the stress tests to KernelBench

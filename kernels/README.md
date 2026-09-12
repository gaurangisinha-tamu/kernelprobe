# kernels

Kernels written for this project, as opposed to the fixtures in
`src/kernelprobe/library/` which exist to validate the harness.

Each file has a complete PyTorch-facing launcher and a `@triton.jit` body to
fill in. The launcher is boilerplate — grid computation, stride extraction,
output allocation — and is done. The kernel body is the part worth writing.

## Workflow

```bash
# on a GPU node
pytest tests/test_kernels.py -q                     # correctness, skipped without CUDA
kernelprobe bench kernels/rmsnorm.py --task rms_norm --entrypoint rms_norm
```

The stub stores zeros, so the tests fail until the kernel is written. That is
the intended loop: run the tests, read which check failed, fix the kernel.
The harness checks more than a tutorial does — non-contiguous inputs, prime
column counts, degenerate value distributions — so passing it means the kernel
is actually right, not right at one shape.

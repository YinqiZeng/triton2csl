# TB-11_welford: upstream

| Function | Upstream file |
|---|---|
| `triton_red_fused_native_layer_norm_0` | [`tritonbench/operators/welford/triton_welford.py`](https://github.com/meta-pytorch/tritonbench/blob/8ecb9aaa4c5c2cfd96d44a865377b52acac9969a/tritonbench/operators/welford/triton_welford.py) |
| `welford_reduce, welford_combine, welford` | `torch/_inductor/runtime/triton_helpers.py` (PyTorch 2.15.0) |

TritonBench commit `8ecb9aa`. License: `licenses/LICENSE.tritonbench` (BSD-3-Clause), `licenses/LICENSE.pytorch` (BSD-3-Clause).

## Changes

- Removed the `@triton.autotune` search; the test cases fix the block sizes.
- Copied the three `welford*` helpers in from PyTorch, so the kernel has no PyTorch-internal import.
- `libdevice.rsqrt` (GPU math library) replaced by `tl.rsqrt`.

## Notes

- Same result as `TB-09_layer_norm`, but mean and variance come from one pass with Welford's running update, and the partial results merge with a three-value reduction.
- The kernel does not mask rows, so `S` must be a multiple of `XBLOCK`.

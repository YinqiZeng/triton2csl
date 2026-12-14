# TB-25_grouped_gemm: upstream

| Function | Upstream file |
|---|---|
| `grouped_matmul_kernel` | [`tritonbench/operators/grouped_gemm/kernels.py`](https://github.com/meta-pytorch/tritonbench/blob/8ecb9aaa4c5c2cfd96d44a865377b52acac9969a/tritonbench/operators/grouped_gemm/kernels.py) |

TritonBench commit `8ecb9aa`. License: `licenses/LICENSE.tritonbench` (BSD-3-Clause).

## Changes

- Removed the `@triton.autotune` search; the test cases fix the block sizes.

## Notes

- The kernel masks nothing, so every `M`, `N`, `K` must be a multiple of its block size.
- `NUM_SMS` programs share all tiles of all problems round-robin. On the GPU that is the number of cores.
- The kernel gets arrays of pointers to the matrices. The case data stores the matrices themselves as `a0, b0, a1, b1, ...`.

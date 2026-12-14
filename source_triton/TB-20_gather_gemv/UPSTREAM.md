# TB-20_gather_gemv: upstream

| Function | Upstream file |
|---|---|
| `triton_red_fused_mv_0` | [`tritonbench/operators/gather_gemv/triton_gather_gemv.py`](https://github.com/meta-pytorch/tritonbench/blob/8ecb9aaa4c5c2cfd96d44a865377b52acac9969a/tritonbench/operators/gather_gemv/triton_gather_gemv.py) |

TritonBench commit `8ecb9aa`. License: `licenses/LICENSE.tritonbench` (BSD-3-Clause).

## Changes

- Removed the `@triton.autotune` search; the test cases fix the block sizes.

## Notes

- The kernel masks nothing, so `S` must be a multiple of `RBLOCK` and `2 * S` a multiple of `XBLOCK`.
- The number of matrices (8) is fixed in the kernel.
- Upstream uses a bf16 vector and int64 indices; the cases use fp32 and int32.

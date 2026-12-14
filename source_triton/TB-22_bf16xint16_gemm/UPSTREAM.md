# TB-22_bf16xint16_gemm: upstream

| Function | Upstream file |
|---|---|
| `bf16xint16_matmul_kernel` | [`tritonbench/operators/bf16xint16_gemm/kernel.py`](https://github.com/meta-pytorch/tritonbench/blob/8ecb9aaa4c5c2cfd96d44a865377b52acac9969a/tritonbench/operators/bf16xint16_gemm/kernel.py) |

TritonBench commit `8ecb9aa`. License: `licenses/LICENSE.tritonbench` (BSD-3-Clause).

## Changes

- Removed the `@triton.autotune` search; the test cases fix the block sizes.
- The float side takes the type of `a`, and the output the type of `c`. Upstream fixes both to bf16, which the CPU interpreter cannot compute correctly; the cases use fp32.
- Removed the `TRANSPOSE` option (int16 on the left side).

## Notes

- The folder keeps the upstream name although the float side is fp32 here.
- The tests set `GROUP_SIZE_M = 1`. Upstream reorders tiles in groups to help the GPU's L2 cache; that does not change the result.
- `atol` is 1.0 because the outputs are around 1e5 (int16 weights).

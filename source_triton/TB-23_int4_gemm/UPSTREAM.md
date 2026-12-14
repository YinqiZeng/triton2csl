# TB-23_int4_gemm: upstream

| Function | Upstream file |
|---|---|
| `matmul_kernel` | [`tritonbench/operators/int4_gemm/kernel.py`](https://github.com/meta-pytorch/tritonbench/blob/8ecb9aaa4c5c2cfd96d44a865377b52acac9969a/tritonbench/operators/int4_gemm/kernel.py) |

TritonBench commit `8ecb9aa`. License: `licenses/LICENSE.tritonbench` (BSD-3-Clause).

## Changes

- Removed the `@triton.autotune` search; the test cases fix the block sizes.
- The unpacked weights take the type of `a`, and the output the type of `c`. Upstream fixes both to bf16, which the CPU interpreter cannot compute correctly; the cases use fp32.

## Notes

- `K` must be a multiple of `BLOCK_SIZE_K` (the kernel asserts it).
- The tests set `GROUP_SIZE_M = 1`. Upstream reorders tiles in groups to help the GPU's L2 cache; that does not change the result.
- `w_packed` is stored row by row. Upstream stores it column by column, which only changes the strides passed in.

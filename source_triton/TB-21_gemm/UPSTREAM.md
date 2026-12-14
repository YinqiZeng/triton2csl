# TB-21_gemm: upstream

| Function | Upstream file |
|---|---|
| `matmul_kernel` | [`tritonbench/operators/gemm/triton_matmul.py`](https://github.com/meta-pytorch/tritonbench/blob/8ecb9aaa4c5c2cfd96d44a865377b52acac9969a/tritonbench/operators/gemm/triton_matmul.py) |

TritonBench commit `8ecb9aa`. License: `licenses/LICENSE.tritonbench` (BSD-3-Clause).

## Changes

- Removed the `@triton.autotune` search; the test cases fix the block sizes.
- Output keeps the type of `c_ptr`. Upstream always converts to fp16; the cases use fp32.
- Removed the optional leaky-ReLU and the `tl.assume` hints.

## Notes

- The tests set `GROUP_M = 1`. Upstream reorders tiles in groups to help the GPU's L2 cache; that does not change the result.

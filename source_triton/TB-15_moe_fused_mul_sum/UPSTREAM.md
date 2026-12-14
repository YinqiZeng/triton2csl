# TB-15_moe_fused_mul_sum: upstream

| Function | Upstream file |
|---|---|
| `moe_fused_mul_sum_kernel` | [`tritonbench/operators/moe_fused_mul_sum/kernels.py`](https://github.com/meta-pytorch/tritonbench/blob/8ecb9aaa4c5c2cfd96d44a865377b52acac9969a/tritonbench/operators/moe_fused_mul_sum/kernels.py) |

TritonBench commit `8ecb9aa`. License: `licenses/LICENSE.tritonbench` (BSD-3-Clause), `licenses/LICENSE.vllm` (Apache-2.0).

## Changes

- None: the kernel is verbatim. The function that picks block sizes from the GPU model is not copied.

## Notes

- Upstream runs this in bf16; the cases use fp32.
- TritonBench's file is adapted from vLLM and keeps vLLM's Apache-2.0 header.

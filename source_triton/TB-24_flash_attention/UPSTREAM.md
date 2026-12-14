# TB-24_flash_attention: upstream

| Function | Upstream file |
|---|---|
| `_attn_fwd_base_opt, _attn_fwd_compute (merged into _attn_fwd)` | [`tritonbench/kernels/triton_fused_attention.py`](https://github.com/meta-pytorch/tritonbench/blob/8ecb9aaa4c5c2cfd96d44a865377b52acac9969a/tritonbench/kernels/triton_fused_attention.py) |
| `_attn_fwd_inner, _attn_fwd_iteration, _attn_fwd_key_range` | [`tritonbench/kernels/triton_fused_attention.py`](https://github.com/meta-pytorch/tritonbench/blob/8ecb9aaa4c5c2cfd96d44a865377b52acac9969a/tritonbench/kernels/triton_fused_attention.py) |

TritonBench commit `8ecb9aa`. License: `licenses/LICENSE.tritonbench` (BSD-3-Clause).

## Changes

- Removed the `@triton.autotune` search; the test cases fix the block sizes.
- Forward pass only.
- Removed the GPU-specific paths: TMA descriptors, warp specialization, loop-schedule hints and fp8 values. What is left is the `base_opt` path.
- Merged `_attn_fwd_base_opt` and `_attn_fwd_compute` into one `_attn_fwd`.
- Q, K, V and the output share one set of strides (they have the same shape).
- Dropped the `M` output (log of the softmax denominator), which only the backward pass uses.
- The softmax weights stay fp32. Upstream converts them to bf16 before the product with V.

## Notes

- K and V are not masked, so `N_CTX` must be a multiple of `BLOCK_N` (and of `BLOCK_M` when causal).
- Same online-softmax idea as `TP-09_simple_flashattention`, but with real head dimensions, several heads, and an optional causal mask.

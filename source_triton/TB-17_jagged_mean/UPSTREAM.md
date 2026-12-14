# TB-17_jagged_mean: upstream

| Function | Upstream file |
|---|---|
| `triton_jagged_mean_kernel_variable_length_loop_sum_then_buffer` | [`tritonbench/operators/jagged_mean/kernels.py`](https://github.com/meta-pytorch/tritonbench/blob/8ecb9aaa4c5c2cfd96d44a865377b52acac9969a/tritonbench/operators/jagged_mean/kernels.py) |

TritonBench commit `8ecb9aa`. License: `licenses/LICENSE.tritonbench` (BSD-3-Clause).

## Changes

- Removed the `@triton.autotune` search; the test cases fix the block sizes.

## Notes

- Upstream has four variants of this kernel. This one loops only over each sequence's real length; the `simple_fused` ones loop to the longest length and mask.
- Every sequence needs at least one element: the kernel divides by the length.

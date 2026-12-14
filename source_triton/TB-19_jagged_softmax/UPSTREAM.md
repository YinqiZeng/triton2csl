# TB-19_jagged_softmax: upstream

| Function | Upstream file |
|---|---|
| `triton_jagged_softmax_kernel_variable_length_loop_buffer_then_sum` | [`tritonbench/operators/jagged_softmax/kernels.py`](https://github.com/meta-pytorch/tritonbench/blob/8ecb9aaa4c5c2cfd96d44a865377b52acac9969a/tritonbench/operators/jagged_softmax/kernels.py) |

TritonBench commit `8ecb9aa`. License: `licenses/LICENSE.tritonbench` (BSD-3-Clause).

## Changes

- Removed the `@triton.autotune` search; the test cases fix the block sizes.

## Notes

- Upstream has two other variants (`simple_fused`, `tile`). This one loops over each sequence's real length three times: max, sum of exp, divide.

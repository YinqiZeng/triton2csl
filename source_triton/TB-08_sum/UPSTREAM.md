# TB-08_sum: upstream

| Function | Upstream file |
|---|---|
| `triton_sum_kernel_scalar_result` | [`tritonbench/operators/sum/kernels.py`](https://github.com/meta-pytorch/tritonbench/blob/8ecb9aaa4c5c2cfd96d44a865377b52acac9969a/tritonbench/operators/sum/kernels.py) |

TritonBench commit `8ecb9aa`. License: `licenses/LICENSE.tritonbench` (BSD-3-Clause).

## Changes

- None: the kernel is verbatim.

## Notes

- Upstream sizes the block to hold the whole vector when it can, which gives one program. The cases use smaller blocks so the programs really combine through `tl.atomic_add`.
- Upstream has five more kernels that sum along one axis. That is what `TP-07_long_sum` already covers.

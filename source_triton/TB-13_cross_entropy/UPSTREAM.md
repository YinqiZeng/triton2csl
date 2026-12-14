# TB-13_cross_entropy: upstream

| Function | Upstream file |
|---|---|
| `liger_cross_entropy_kernel` | [`tritonbench/operators/cross_entropy/liger_cross_entropy.py`](https://github.com/meta-pytorch/tritonbench/blob/8ecb9aaa4c5c2cfd96d44a865377b52acac9969a/tritonbench/operators/cross_entropy/liger_cross_entropy.py) |

TritonBench commit `8ecb9aa`. License: `licenses/LICENSE.tritonbench` (BSD-3-Clause), `licenses/LICENSE.Liger-Kernel` (BSD-2-Clause).

## Changes

- Removed the optional features that TritonBench does not turn on: class weights, soft-capping, z-loss, and the sum/none reductions (mean is kept).
- Shortened the comments.

## Notes

- TritonBench's file is itself a copy of Liger-Kernel's kernel.
- The kernel overwrites its input `x` with the gradient; `grad` is that array after the kernel.
- The losses are per row, already divided by the number of rows kept. PyTorch's mean loss is their sum.

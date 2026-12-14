# TB-18_softmax: upstream

| Function | Upstream file |
|---|---|
| `Operator.softmax_kernel_multirow` | [`tritonbench/operators/softmax/operator.py`](https://github.com/meta-pytorch/tritonbench/blob/8ecb9aaa4c5c2cfd96d44a865377b52acac9969a/tritonbench/operators/softmax/operator.py) |

TritonBench commit `8ecb9aa`. License: `licenses/LICENSE.tritonbench` (BSD-3-Clause).

## Changes

- None: the kernel is verbatim (upstream it is a method of the `Operator` class).

## Notes

- Upstream also has a one-row-per-program kernel. It is this one with `ROWS_PER_PROGRAM = 1` (case `onerow`).

# TB-09_layer_norm: upstream

| Function | Upstream file |
|---|---|
| `_layer_norm_fwd_fused` | [`tritonbench/operators/layer_norm/tutorial.py`](https://github.com/meta-pytorch/tritonbench/blob/8ecb9aaa4c5c2cfd96d44a865377b52acac9969a/tritonbench/operators/layer_norm/tutorial.py) |

TritonBench commit `8ecb9aa`. License: `licenses/LICENSE.tritonbench` (BSD-3-Clause).

## Changes

- None: the kernel is verbatim. Forward pass only.

## Notes

- TritonBench's other backend, `triton_fused_layer_norm`, accepts a bias but never adds it, so this one (`triton_layer_norm`'s tutorial file) is used instead.

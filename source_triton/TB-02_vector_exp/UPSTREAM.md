# TB-02_vector_exp: upstream

| Function | Upstream file |
|---|---|
| `triton_exp_kernel` | [`tritonbench/operators/vector_exp/kernels.py`](https://github.com/meta-pytorch/tritonbench/blob/8ecb9aaa4c5c2cfd96d44a865377b52acac9969a/tritonbench/operators/vector_exp/kernels.py) |

TritonBench commit `8ecb9aa`. License: `licenses/LICENSE.tritonbench` (BSD-3-Clause).

## Changes

- Forward pass only.
- Removed the optional `profile_mem` timer code (GPU clock reads).

## Notes

- Checked with a relative tolerance only, because the outputs span many orders of magnitude.

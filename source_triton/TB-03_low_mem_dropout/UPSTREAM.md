# TB-03_low_mem_dropout: upstream

| Function | Upstream file |
|---|---|
| `_triton_dropout` | [`tritonbench/operators/low_mem_dropout/kernels.py`](https://github.com/meta-pytorch/tritonbench/blob/8ecb9aaa4c5c2cfd96d44a865377b52acac9969a/tritonbench/operators/low_mem_dropout/kernels.py) |

TritonBench commit `8ecb9aa`. License: `licenses/LICENSE.tritonbench` (BSD-3-Clause).

## Changes

- None: the kernel is verbatim.

## Notes

- Upstream also has `_seeded_triton_dropout`, which draws the mask inside the kernel with `tl.rand` (Philox). It is not included: checking it would need a bit-exact Philox on the CSL side.

# TB-10_rms_norm: upstream

| Function | Upstream file |
|---|---|
| `_rms_rows` | [`tritonbench/operators/rms_norm/fused_triton.py`](https://github.com/meta-pytorch/tritonbench/blob/8ecb9aaa4c5c2cfd96d44a865377b52acac9969a/tritonbench/operators/rms_norm/fused_triton.py) |

TritonBench commit `8ecb9aa`. License: `licenses/LICENSE.tritonbench` (BSD-3-Clause).

## Changes

- Forward pass only. Upstream `_rms_rows` also handles the backward pass (`DY`, `DW`, `BC` arguments); those branches are removed.
- Removed the `Reduced` branch, which upstream uses only for fp16/bf16 inputs (the variance is then computed in a separate pass).
- `R` is always written (upstream skips it when no gradient is needed).

## Notes

- Upstream calls this kernel only on a Blackwell GPU and silently falls back to plain PyTorch everywhere else, including CPU. The test here always calls the kernel.

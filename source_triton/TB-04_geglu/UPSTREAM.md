# TB-04_geglu: upstream

| Function | Upstream file |
|---|---|
| `_geglu_tanh_forward_kernel` | [`src/liger_kernel/ops/geglu.py`](https://github.com/linkedin/Liger-Kernel/blob/0669dc360d28556261b81905e2eed53f48ba66a2/src/liger_kernel/ops/geglu.py) |

TritonBench commit `8ecb9aa`, Liger-Kernel commit `0669dc3`. License: `licenses/LICENSE.Liger-Kernel` (BSD-2-Clause).

## Changes

- Forward pass only.
- `tanh` comes from the GPU math library upstream, which the CPU interpreter cannot run. Replaced by `1 - 2 / (1 + exp(2x))`.

## Notes

- TritonBench times a whole MLP (two linear layers, GEGLU, one linear layer). Only the GEGLU step is a Triton kernel, so only that step is here.

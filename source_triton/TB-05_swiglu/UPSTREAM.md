# TB-05_swiglu: upstream

| Function | Upstream file |
|---|---|
| `silu, _swiglu_forward_kernel` | [`src/liger_kernel/ops/swiglu.py`](https://github.com/linkedin/Liger-Kernel/blob/0669dc360d28556261b81905e2eed53f48ba66a2/src/liger_kernel/ops/swiglu.py) |

TritonBench commit `8ecb9aa`, Liger-Kernel commit `0669dc3`. License: `licenses/LICENSE.Liger-Kernel` (BSD-2-Clause).

## Changes

- Forward pass only.
- Dropped `.to(tl.float32)` on `gate_multiplier`: the CPU interpreter passes it as a plain Python float, and it is fp32 already.

## Notes

- TritonBench times a whole MLP (two linear layers, SwiGLU, one linear layer). Only the SwiGLU step is a Triton kernel, so only that step is here.

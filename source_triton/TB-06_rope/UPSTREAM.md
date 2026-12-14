# TB-06_rope: upstream

| Function | Upstream file |
|---|---|
| `_triton_rope` | [`src/liger_kernel/ops/rope.py`](https://github.com/linkedin/Liger-Kernel/blob/0669dc360d28556261b81905e2eed53f48ba66a2/src/liger_kernel/ops/rope.py) |

TritonBench commit `8ecb9aa`, Liger-Kernel commit `0669dc3`. License: `licenses/LICENSE.Liger-Kernel` (BSD-2-Clause).

## Changes

- None: the kernel is verbatim. The tests use the forward pass (`BACKWARD_PASS=False`).

## Notes

- The kernel rotates `q` and `k` in place; `q_out` and `k_out` are the arrays after the kernel.
- Layout here is `[batch, seq, heads, head_dim]`, which is what the kernel reads. TritonBench passes `[batch, heads, seq, head_dim]` and Liger transposes it first.

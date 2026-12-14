# TB-14_embedding: upstream

| Function | Upstream file |
|---|---|
| `embedding_forward_kernel` | [`src/liger_kernel/ops/experimental/embedding.py`](https://github.com/linkedin/Liger-Kernel/blob/0669dc360d28556261b81905e2eed53f48ba66a2/src/liger_kernel/ops/experimental/embedding.py) |

TritonBench commit `8ecb9aa`, Liger-Kernel commit `0669dc3`. License: `licenses/LICENSE.Liger-Kernel` (BSD-2-Clause).

## Changes

- None: the kernel is verbatim. Forward pass only.

## Notes

- The indices are int32 here (TritonBench uses int64). The check is exact, because the kernel only copies values.

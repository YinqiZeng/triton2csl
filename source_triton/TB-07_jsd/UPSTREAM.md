# TB-07_jsd: upstream

| Function | Upstream file |
|---|---|
| `_jsd_kernel` | [`src/liger_kernel/ops/jsd.py`](https://github.com/linkedin/Liger-Kernel/blob/0669dc360d28556261b81905e2eed53f48ba66a2/src/liger_kernel/ops/jsd.py) |

TritonBench commit `8ecb9aa`, Liger-Kernel commit `0669dc3`. License: `licenses/LICENSE.Liger-Kernel` (BSD-2-Clause).

## Changes

- None: the kernel is verbatim.

## Notes

- The kernel writes the loss per element; Liger sums it afterwards in PyTorch. The case data holds the per-element values.

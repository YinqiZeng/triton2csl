# TB-12_kl_div: upstream

| Function | Upstream file |
|---|---|
| `_kldiv_kernel_forward` | [`src/liger_kernel/ops/kl_div.py`](https://github.com/linkedin/Liger-Kernel/blob/0669dc360d28556261b81905e2eed53f48ba66a2/src/liger_kernel/ops/kl_div.py) |

TritonBench commit `8ecb9aa`, Liger-Kernel commit `0669dc3`. License: `licenses/LICENSE.Liger-Kernel` (BSD-2-Clause).

## Changes

- The kernel is verbatim. Forward pass only.
- Kept only the two reduction constants the kernel reads.

## Notes

- The kernel writes one loss per row; Liger averages over rows afterwards in PyTorch. The case data holds the per-row losses.

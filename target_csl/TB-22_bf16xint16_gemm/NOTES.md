# TB-22 bf16xint16 gemm — Triton → CSL

## v0 mapping

The source is `source_triton/TB-22_bf16xint16_gemm/kernel.py`. The layout follows
`gemv-08-routes-3` from the Cerebras SDK tutorials.

Each PE owns one (M tile, N tile) pair. The host replicates A across PE
columns and B across PE rows. The source uses a group size of one. Local
column updates follow the SDK gemm-collectives_2d example. Each multiply-add
covers the valid rows only. The K loop advances by the source block size,
and the host checks that all masked output cells remain zero.

The source tests use f32 activations. Signed int16 weights travel over the 16-bit memcpy path and convert to f32 on the PE.

## Verification

Run `eval/TB-22_bf16xint16_gemm/run.sh` for all cases. The host checks the committed
Triton case outputs at their original tolerances. See [results](../../eval/TB-22_bf16xint16_gemm/REPORT.md)
for per-case simulator cycles including host transfers.

## Who did what

The Triton kernel comes from upstream (see UPSTREAM.md in the source folder).
Codex translated v0 and adapted the repository's evaluation workflow.

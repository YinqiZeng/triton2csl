# TB-15 moe fused mul sum — Triton → CSL

## v0 mapping

The source is `source_triton/TB-15_moe_fused_mul_sum/kernel.py`. The layout follows
`gemv-08-routes-3` from the Cerebras SDK tutorials.

PE (pid_k, pid_m) owns a BLOCK_M by BLOCK_K output tile. It loops over top_k and skips negative entries in the optional 64-entry expert map before accumulating weighted vectors. Only the valid token and feature ranges are written.

## Verification

Run `eval/TB-15_moe_fused_mul_sum/run.sh` for all cases. The host checks the committed
Triton case outputs at their original tolerances. See [results](../../eval/TB-15_moe_fused_mul_sum/REPORT.md)
for per-case simulator cycles including host transfers.

## Who did what

The Triton kernel comes from upstream (see UPSTREAM.md in the source folder).
Codex translated v0 and adapted the repository's evaluation workflow.

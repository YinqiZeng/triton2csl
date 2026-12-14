# TB-12 kl div — Triton → CSL

## v0 mapping

The source is `source_triton/TB-12_kl_div/kernel.py`. The layout follows
`gemv-05-multiple-pes` from the Cerebras SDK tutorials.

One PE accumulates the KL loss of a row in BLOCK_SIZE chunks. The compile-time log_target flag selects the exponential or clamped logarithm path.

## Verification

Run `eval/TB-12_kl_div/run.sh` for all cases. The host checks the committed
Triton case outputs at their original tolerances. See [results](../../eval/TB-12_kl_div/REPORT.md)
for per-case simulator cycles including host transfers.

## Who did what

The Triton kernel comes from upstream (see UPSTREAM.md in the source folder).
Codex translated v0 and adapted the repository's evaluation workflow.

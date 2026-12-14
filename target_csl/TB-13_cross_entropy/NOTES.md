# TB-13 cross entropy — Triton → CSL

## v0 mapping

The source is `source_triton/TB-13_cross_entropy/kernel.py`. The layout follows
`gemv-05-multiple-pes` from the Cerebras SDK tutorials.

One PE owns each row. It updates the maximum and exponential sum in BLOCK_SIZE chunks, preserves the target logit, and writes gradients over x. Ignored labels produce zeros. Smoothing and the nonignored count are runtime inputs.

## Verification

Run `eval/TB-13_cross_entropy/run.sh` for all cases. The host checks the committed
Triton case outputs at their original tolerances. See [results](../../eval/TB-13_cross_entropy/REPORT.md)
for per-case simulator cycles including host transfers.

## Who did what

The Triton kernel comes from upstream (see UPSTREAM.md in the source folder).
Codex translated v0 and adapted the repository's evaluation workflow.

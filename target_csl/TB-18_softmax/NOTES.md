# TB-18 softmax — Triton → CSL

## v0 mapping

The source is `source_triton/TB-18_softmax/kernel.py`. The layout follows
`gemv-05-multiple-pes` from the Cerebras SDK tutorials.

A PE stores ROWS_PER_PROGRAM rows of stride BLOCK_SIZE. Only real columns participate in the maximum and exponential sum. Subtracting the row maximum keeps the large-logit case stable.

## Verification

Run `eval/TB-18_softmax/run.sh` for all cases. The host checks the committed
Triton case outputs at their original tolerances. See [results](../../eval/TB-18_softmax/REPORT.md)
for per-case simulator cycles including host transfers.

## Who did what

The Triton kernel comes from upstream (see UPSTREAM.md in the source folder).
Codex translated v0 and adapted the repository's evaluation workflow.

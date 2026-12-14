# TB-19 jagged softmax — Triton → CSL

## v0 mapping

The source is `source_triton/TB-19_jagged_softmax/kernel.py`. The layout follows
`gemv-05-multiple-pes` from the Cerebras SDK tutorials.

The flat PE index selects one sequence and one BLOCK_SIZE_M column tile. Each PE uses the two supplied offsets to read its sequence from a replicated column slice in BLOCK_SIZE_RAGGED chunks. Each column uses its own maximum and exponential sum. The host removes zero padding and restores the original sequence order.

## Verification

Run `eval/TB-19_jagged_softmax/run.sh` for all cases. The host checks the committed
Triton case outputs at their original tolerances. See [results](../../eval/TB-19_jagged_softmax/REPORT.md)
for per-case simulator cycles including host transfers.

## Who did what

The Triton kernel comes from upstream (see UPSTREAM.md in the source folder).
Codex translated v0 and adapted the repository's evaluation workflow.

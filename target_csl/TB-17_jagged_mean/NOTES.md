# TB-17 jagged mean — Triton → CSL

## v0 mapping

The source is `source_triton/TB-17_jagged_mean/kernel.py`. The layout follows
`gemv-05-multiple-pes` from the Cerebras SDK tutorials.

The flat PE index selects one sequence and one BLOCK_SIZE_M column tile. Each PE uses the two supplied offsets to read its sequence from a replicated column slice in BLOCK_SIZE_RAGGED chunks. The mean divides each column sum by the sequence length. The source uses nonempty sequences.

## Verification

Run `eval/TB-17_jagged_mean/run.sh` for all cases. The host checks the committed
Triton case outputs at their original tolerances. See [results](../../eval/TB-17_jagged_mean/REPORT.md)
for per-case simulator cycles including host transfers.

## Who did what

The Triton kernel comes from upstream (see UPSTREAM.md in the source folder).
Codex translated v0 and adapted the repository's evaluation workflow.

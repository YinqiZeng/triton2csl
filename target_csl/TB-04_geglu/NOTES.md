# TB-04 geglu — Triton → CSL

## v0 mapping

The source is `source_triton/TB-04_geglu/kernel.py`. The layout follows
`gemv-05-multiple-pes` from the Cerebras SDK tutorials.

One PE handles one row. Only the first N lanes of BLOCK_SIZE are active. The tanh GELU gate uses the equivalent sigmoid of twice the cubic argument.

## Verification

Run `eval/TB-04_geglu/run.sh` for all cases. The host checks the committed
Triton case outputs at their original tolerances. See [results](../../eval/TB-04_geglu/REPORT.md)
for per-case simulator cycles including host transfers.

## Who did what

The Triton kernel comes from upstream (see UPSTREAM.md in the source folder).
Codex translated v0 and adapted the repository's evaluation workflow.

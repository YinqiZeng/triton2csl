# TB-01 vector add — Triton → CSL

## v0 mapping

The source is `source_triton/TB-01_vector_add/kernel.py`. The layout follows
`gemv-05-multiple-pes` from the Cerebras SDK tutorials.

Each PE owns one BLOCK_SIZE tile. The layout clips the last tile to N and the host checks that padding stays zero. Each lane adds the corresponding elements of x and y.

## Verification

Run `eval/TB-01_vector_add/run.sh` for all cases. The host checks the committed
Triton case outputs at their original tolerances. See [results](../../eval/TB-01_vector_add/REPORT.md)
for per-case simulator cycles including host transfers.

## Who did what

The Triton kernel comes from upstream (see UPSTREAM.md in the source folder).
Codex translated v0 and adapted the repository's evaluation workflow.

# TB-14 embedding — Triton → CSL

## v0 mapping

The source is `source_triton/TB-14_embedding/kernel.py`. The layout follows
`gemv-08-routes-3` from the Cerebras SDK tutorials.

PE (pid_n, pid_m) owns a BLOCK_SIZE_M by BLOCK_SIZE_N output tile. Each PE gets all vocabulary rows for its column slice and uses its local indices to gather rows. Ragged rows and columns stay zero. The check requires bit-exact output.

## Verification

Run `eval/TB-14_embedding/run.sh` for all cases. The host checks the committed
Triton case outputs at their original tolerances. See [results](../../eval/TB-14_embedding/REPORT.md)
for per-case simulator cycles including host transfers.

## Who did what

The Triton kernel comes from upstream (see UPSTREAM.md in the source folder).
Codex translated v0 and adapted the repository's evaluation workflow.

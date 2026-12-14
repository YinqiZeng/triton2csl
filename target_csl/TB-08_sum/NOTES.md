# TB-08 sum — Triton → CSL

## v0 mapping

The source is `source_triton/TB-08_sum/kernel.py`. The layout follows
`gemv-08-routes-3` from the Cerebras SDK tutorials.

Each PE sums its valid BLOCK_SIZE_M lanes. The alternating colors from TP-07 carry one running total east in place of tl.atomic_add. A single PE skips the fabric entirely. The host reads one scalar from the last PE.

## Verification

Run `eval/TB-08_sum/run.sh` for all cases. The host checks the committed
Triton case outputs at their original tolerances. See [results](../../eval/TB-08_sum/REPORT.md)
for per-case simulator cycles including host transfers.

## Who did what

The Triton kernel comes from upstream (see UPSTREAM.md in the source folder).
Codex translated v0 and adapted the repository's evaluation workflow.

# TB-07 jsd — Triton → CSL

## v0 mapping

The source is `source_triton/TB-07_jsd/kernel.py`. The layout follows
`gemv-05-multiple-pes` from the Cerebras SDK tutorials.

One PE visits a row in BLOCK_SIZE chunks. Each PE checks the ignore label and chooses forward KL, reverse KL or the mixture formula from beta. Loss and gradient both use the count of nonignored rows supplied by the launch.

## Verification

Run `eval/TB-07_jsd/run.sh` for all cases. The host checks the committed
Triton case outputs at their original tolerances. See [results](../../eval/TB-07_jsd/REPORT.md)
for per-case simulator cycles including host transfers.

## Who did what

The Triton kernel comes from upstream (see UPSTREAM.md in the source folder).
Codex translated v0 and adapted the repository's evaluation workflow.

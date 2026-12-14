# TB-06 rope — Triton → CSL

## v0 mapping

The source is `source_triton/TB-06_rope/kernel.py`. The layout follows
`gemv-05-multiple-pes` from the Cerebras SDK tutorials.

PE b*S+s holds all query and key heads of one token. The host broadcasts the sine and cosine tables across batches. Each head rotates pairs separated by rd/2 in place, preserving the suffix from rd to hd.

## Verification

Run `eval/TB-06_rope/run.sh` for all cases. The host checks the committed
Triton case outputs at their original tolerances. See [results](../../eval/TB-06_rope/REPORT.md)
for per-case simulator cycles including host transfers.

## Who did what

The Triton kernel comes from upstream (see UPSTREAM.md in the source folder).
Codex translated v0 and adapted the repository's evaluation workflow.

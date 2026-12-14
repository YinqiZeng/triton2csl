# TB-10 rms norm — Triton → CSL

## v0 mapping

The source is `source_triton/TB-10_rms_norm/kernel.py`. The layout follows
`gemv-05-multiple-pes` from the Cerebras SDK tutorials.

Each PE holds BM rows with physical stride BN. It computes a reciprocal RMS over N columns for each valid row and applies the shared weight. The host checks y, r and the masked rows and columns.

## Verification

Run `eval/TB-10_rms_norm/run.sh` for all cases. The host checks the committed
Triton case outputs at their original tolerances. See [results](../../eval/TB-10_rms_norm/REPORT.md)
for per-case simulator cycles including host transfers.

## Who did what

The Triton kernel comes from upstream (see UPSTREAM.md in the source folder).
Codex translated v0 and adapted the repository's evaluation workflow.

# TB-09 layer norm — Triton → CSL

## v0 mapping

The source is `source_triton/TB-09_layer_norm/kernel.py`. The layout follows
`gemv-05-multiple-pes` from the Cerebras SDK tutorials.

One PE owns a row and iterates over BLOCK_SIZE chunks three times. Lane sums give the mean, centered squares give the variance, and the final pass applies the replicated weight and bias. The host also checks mean and reciprocal standard deviation.

## Verification

Run `eval/TB-09_layer_norm/run.sh` for all cases. The host checks the committed
Triton case outputs at their original tolerances. See [results](../../eval/TB-09_layer_norm/REPORT.md)
for per-case simulator cycles including host transfers.

## Who did what

The Triton kernel comes from upstream (see UPSTREAM.md in the source folder).
Codex translated v0 and adapted the repository's evaluation workflow.

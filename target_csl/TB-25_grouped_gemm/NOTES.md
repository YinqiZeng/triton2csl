# TB-25 grouped gemm — Triton → CSL

## v0 mapping

The source is `source_triton/TB-25_grouped_gemm/kernel.py`. The layout follows
`gemv-05-multiple-pes` from the Cerebras SDK tutorials.

The PE row has NUM_SMS workers. Each receives all problem shapes and the
concatenated A and B arrays. Offsets into local memory replace GPU pointer
arrays. Each PE starts at its own ID and advances by NUM_SMS across the
entire group, including boundaries between matrices.

The local multiply uses the SDK gemm-collectives_2d vector multiply-add
pattern along output rows. The source requires full tiles in every dimension.
The host interleaves the workers' output slots, checks any unused slots for
zeros and compares every reconstructed matrix to its own expected output.

## Verification

Run `eval/TB-25_grouped_gemm/run.sh` for all cases. The host checks the committed
Triton case outputs at their original tolerances. See [results](../../eval/TB-25_grouped_gemm/REPORT.md)
for per-case simulator cycles including host transfers.

## Who did what

The Triton kernel comes from upstream (see UPSTREAM.md in the source folder).
Codex translated v0 and adapted the repository's evaluation workflow.

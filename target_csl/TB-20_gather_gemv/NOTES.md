# TB-20 gather gemv — Triton → CSL

## v0 mapping

The source is `source_triton/TB-20_gather_gemv/kernel.py`. The layout follows
`gemv-08-routes-3` from the Cerebras SDK tutorials.

Each PE row owns XBLOCK consecutive outputs. Each column covers one RBLOCK
iteration of the inner product. The host replicates x down the columns and
packs the corresponding rows of all eight candidate matrices. Their signed
8-bit values convert exactly to the f32 transfer format.

The PE reads the matrix index for each output and wraps negative indices
before gathering the weights. A two-color eastward chain, adapted from TP-07,
adds the partial dot products. Only the rightmost column returns results.
A single column completes locally.

## Verification

Run `eval/TB-20_gather_gemv/run.sh` for all cases. The host checks the committed
Triton case outputs at their original tolerances. See [results](../../eval/TB-20_gather_gemv/REPORT.md)
for per-case simulator cycles including host transfers.

## Who did what

The Triton kernel comes from upstream (see UPSTREAM.md in the source folder).
Codex translated v0 and adapted the repository's evaluation workflow.

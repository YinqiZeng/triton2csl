# TB-24 flash attention — Triton → CSL

## v0 mapping

The source is `source_triton/TB-24_flash_attention/kernel.py`. The layout follows
`gemv-08-routes-3` from the Cerebras SDK tutorials.

PE coordinates match (query tile, batch × head). The host replicates each
head's K and V across its PE row. K is transposed within each BLOCK_N tile
to vectorize the query dot products across key positions.

The PE keeps one BLOCK_N score vector and updates the running maximum,
denominator and weighted value sum for each query. Natural exponentials
with the original inverse square root scale replace the source's equivalent
base-two formulation. Causal mode skips future blocks and masks the diagonal
block before both reductions. As in the source, BLOCK_N divides N_CTX.

## Verification

Run `eval/TB-24_flash_attention/run.sh` for all cases. The host checks the committed
Triton case outputs at their original tolerances. See [results](../../eval/TB-24_flash_attention/REPORT.md)
for per-case simulator cycles including host transfers.

## Who did what

The Triton kernel comes from upstream (see UPSTREAM.md in the source folder).
Codex translated v0 and adapted the repository's evaluation workflow.

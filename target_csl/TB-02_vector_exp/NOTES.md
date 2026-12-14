# TB-02 vector exp — Triton → CSL

## v0 mapping

The source is `source_triton/TB-02_vector_exp/kernel.py`. The layout follows
`gemv-05-multiple-pes` from the Cerebras SDK tutorials.

Each PE owns one BLOCK_SIZE tile. The layout clips the last tile to N and the host checks that padding stays zero. The SDK exponential operates on each valid f32 input.

## Verification

Run `eval/TB-02_vector_exp/run.sh` for all cases. The host checks the committed
Triton case outputs at their original tolerances. See [results](../../eval/TB-02_vector_exp/REPORT.md)
for per-case simulator cycles including host transfers.

## Who did what

The Triton kernel comes from upstream (see UPSTREAM.md in the source folder).
Codex translated v0 and adapted the repository's evaluation workflow.

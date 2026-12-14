# TB-11 welford — Triton → CSL

## v0 mapping

The source is `source_triton/TB-11_welford/kernel.py`. The layout follows
`gemv-05-multiple-pes` from the Cerebras SDK tutorials.

Each PE holds XBLOCK rows. It evaluates Welford updates down each RBLOCK lane and combines the nonempty states in lane order. The second pass applies weight and bias. The host checks all three outputs.

## Verification

Run `eval/TB-11_welford/run.sh` for all cases. The host checks the committed
Triton case outputs at their original tolerances. See [results](../../eval/TB-11_welford/REPORT.md)
for per-case simulator cycles including host transfers.

## Who did what

The Triton kernel comes from upstream (see UPSTREAM.md in the source folder).
Codex translated v0 and adapted the repository's evaluation workflow.

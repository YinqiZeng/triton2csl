# TB-17_jagged_mean: evaluation

Triton source: [`source_triton/TB-17_jagged_mean`](../../source_triton/TB-17_jagged_mean) · CSL: [`target_csl/TB-17_jagged_mean`](../../target_csl/TB-17_jagged_mean) · design notes: [`NOTES.md`](../../target_csl/TB-17_jagged_mean/NOTES.md)

**4/4 pass.** Latest result per version and case (rerun: `eval/TB-17_jagged_mean/run.sh`, or `eval/TB-17_jagged_mean/run.sh -v <version> -c <case>`).
sim_cycles covers the whole simulated run, including memcpy in and out.

| version | case | arch | status | sim_cycles | date |
|---|---|---|---|--:|---|
| v0 | default | wse3 | PASS | 12552 | 2026-12-14 |
| v0 | exact | wse3 | PASS | 9526 | 2026-12-14 |
| v0 | onecol | wse3 | PASS | 11277 | 2026-12-14 |
| v0 | skewed | wse3 | PASS | 28278 | 2026-12-14 |

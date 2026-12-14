# TP-07_long_sum: evaluation

Triton source: [`source_triton/TP-07_long_sum`](../../source_triton/TP-07_long_sum) · CSL: [`target_csl/TP-07_long_sum`](../../target_csl/TP-07_long_sum) · design notes: [`NOTES.md`](../../target_csl/TP-07_long_sum/NOTES.md)

**6/6 pass.** Latest result per version and case (rerun: `eval/TP-07_long_sum/run.sh`, or `eval/TP-07_long_sum/run.sh -v <version> -c <case>`).
sim_cycles covers the whole simulated run, including memcpy in and out.

| version | case | arch | status | sim_cycles | date |
|---|---|---|---|--:|---|
| v0 | exact | wse3 | PASS | 5049 | 2026-12-12 |
| v0 | large | wse3 | PASS | 36781 | 2026-12-12 |
| v0 | onecol | wse3 | PASS | 2899 | 2026-12-12 |
| v0 | onerow | wse3 | PASS | 5060 | 2026-12-12 |
| v0 | p07 | wse3 | PASS | 3494 | 2026-12-12 |
| v0 | ragged | wse3 | PASS | 3617 | 2026-12-12 |

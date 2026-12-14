# TB-08_sum: evaluation

Triton source: [`source_triton/TB-08_sum`](../../source_triton/TB-08_sum) · CSL: [`target_csl/TB-08_sum`](../../target_csl/TB-08_sum) · design notes: [`NOTES.md`](../../target_csl/TB-08_sum/NOTES.md)

**4/4 pass.** Latest result per version and case (rerun: `eval/TB-08_sum/run.sh`, or `eval/TB-08_sum/run.sh -v <version> -c <case>`).
sim_cycles covers the whole simulated run, including memcpy in and out.

| version | case | arch | status | sim_cycles | date |
|---|---|---|---|--:|---|
| v0 | default | wse3 | PASS | 8574 | 2026-12-14 |
| v0 | ragged | wse3 | PASS | 2951 | 2026-12-14 |
| v0 | single | wse3 | PASS | 5531 | 2026-12-14 |
| v0 | tiny | wse3 | PASS | 2174 | 2026-12-14 |

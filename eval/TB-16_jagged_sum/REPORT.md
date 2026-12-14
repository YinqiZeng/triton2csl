# TB-16_jagged_sum: evaluation

Triton source: [`source_triton/TB-16_jagged_sum`](../../source_triton/TB-16_jagged_sum) · CSL: [`target_csl/TB-16_jagged_sum`](../../target_csl/TB-16_jagged_sum) · design notes: [`NOTES.md`](../../target_csl/TB-16_jagged_sum/NOTES.md)

**4/4 pass.** Latest result per version and case (rerun: `eval/TB-16_jagged_sum/run.sh`, or `eval/TB-16_jagged_sum/run.sh -v <version> -c <case>`).
sim_cycles covers the whole simulated run, including memcpy in and out.

| version | case | arch | status | sim_cycles | date |
|---|---|---|---|--:|---|
| v0 | default | wse3 | PASS | 11714 | 2026-12-14 |
| v0 | empty | wse3 | PASS | 10107 | 2026-12-14 |
| v0 | exact | wse3 | PASS | 8688 | 2026-12-14 |
| v0 | skewed | wse3 | PASS | 26583 | 2026-12-14 |

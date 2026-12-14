# TB-01_vector_add: evaluation

Triton source: [`source_triton/TB-01_vector_add`](../../source_triton/TB-01_vector_add) · CSL: [`target_csl/TB-01_vector_add`](../../target_csl/TB-01_vector_add) · design notes: [`NOTES.md`](../../target_csl/TB-01_vector_add/NOTES.md)

**4/4 pass.** Latest result per version and case (rerun: `eval/TB-01_vector_add/run.sh`, or `eval/TB-01_vector_add/run.sh -v <version> -c <case>`).
sim_cycles covers the whole simulated run, including memcpy in and out.

| version | case | arch | status | sim_cycles | date |
|---|---|---|---|--:|---|
| v0 | default | wse3 | PASS | 97309 | 2026-12-14 |
| v0 | exact | wse3 | PASS | 10318 | 2026-12-14 |
| v0 | ragged | wse3 | PASS | 5746 | 2026-12-14 |
| v0 | tiny | wse3 | PASS | 3578 | 2026-12-14 |

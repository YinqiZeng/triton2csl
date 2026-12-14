# TB-02_vector_exp: evaluation

Triton source: [`source_triton/TB-02_vector_exp`](../../source_triton/TB-02_vector_exp) · CSL: [`target_csl/TB-02_vector_exp`](../../target_csl/TB-02_vector_exp) · design notes: [`NOTES.md`](../../target_csl/TB-02_vector_exp/NOTES.md)

**4/4 pass.** Latest result per version and case (rerun: `eval/TB-02_vector_exp/run.sh`, or `eval/TB-02_vector_exp/run.sh -v <version> -c <case>`).
sim_cycles covers the whole simulated run, including memcpy in and out.

| version | case | arch | status | sim_cycles | date |
|---|---|---|---|--:|---|
| v0 | default | wse3 | PASS | 174535 | 2026-12-14 |
| v0 | exact | wse3 | PASS | 13514 | 2026-12-14 |
| v0 | ragged | wse3 | PASS | 5338 | 2026-12-14 |
| v0 | wide | wse3 | PASS | 7907 | 2026-12-14 |

# TB-14_embedding: evaluation

Triton source: [`source_triton/TB-14_embedding`](../../source_triton/TB-14_embedding) · CSL: [`target_csl/TB-14_embedding`](../../target_csl/TB-14_embedding) · design notes: [`NOTES.md`](../../target_csl/TB-14_embedding/NOTES.md)

**4/4 pass.** Latest result per version and case (rerun: `eval/TB-14_embedding/run.sh`, or `eval/TB-14_embedding/run.sh -v <version> -c <case>`).
sim_cycles covers the whole simulated run, including memcpy in and out.

| version | case | arch | status | sim_cycles | date |
|---|---|---|---|--:|---|
| v0 | default | wse3 | PASS | 112059 | 2026-12-14 |
| v0 | one | wse3 | PASS | 12824 | 2026-12-14 |
| v0 | ragged | wse3 | PASS | 46341 | 2026-12-14 |
| v0 | small_v | wse3 | PASS | 21115 | 2026-12-14 |

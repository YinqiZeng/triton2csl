# TB-06_rope: evaluation

Triton source: [`source_triton/TB-06_rope`](../../source_triton/TB-06_rope) · CSL: [`target_csl/TB-06_rope`](../../target_csl/TB-06_rope) · design notes: [`NOTES.md`](../../target_csl/TB-06_rope/NOTES.md)

**4/4 pass.** Latest result per version and case (rerun: `eval/TB-06_rope/run.sh`, or `eval/TB-06_rope/run.sh -v <version> -c <case>`).
sim_cycles covers the whole simulated run, including memcpy in and out.

| version | case | arch | status | sim_cycles | date |
|---|---|---|---|--:|---|
| v0 | batch | wse3 | PASS | 19575 | 2026-12-14 |
| v0 | default | wse3 | PASS | 24316 | 2026-12-14 |
| v0 | partial | wse3 | PASS | 14469 | 2026-12-14 |
| v0 | ragged | wse3 | PASS | 13156 | 2026-12-14 |

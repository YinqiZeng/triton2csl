# TB-03_low_mem_dropout: evaluation

Triton source: [`source_triton/TB-03_low_mem_dropout`](../../source_triton/TB-03_low_mem_dropout) · CSL: [`target_csl/TB-03_low_mem_dropout`](../../target_csl/TB-03_low_mem_dropout) · design notes: [`NOTES.md`](../../target_csl/TB-03_low_mem_dropout/NOTES.md)

**4/4 pass.** Latest result per version and case (rerun: `eval/TB-03_low_mem_dropout/run.sh`, or `eval/TB-03_low_mem_dropout/run.sh -v <version> -c <case>`).
sim_cycles covers the whole simulated run, including memcpy in and out.

| version | case | arch | status | sim_cycles | date |
|---|---|---|---|--:|---|
| v0 | default | wse3 | PASS | 179182 | 2026-12-14 |
| v0 | half | wse3 | PASS | 10419 | 2026-12-14 |
| v0 | keepall | wse3 | PASS | 11073 | 2026-12-14 |
| v0 | ragged | wse3 | PASS | 8510 | 2026-12-14 |

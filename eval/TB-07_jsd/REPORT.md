# TB-07_jsd: evaluation

Triton source: [`source_triton/TB-07_jsd`](../../source_triton/TB-07_jsd) · CSL: [`target_csl/TB-07_jsd`](../../target_csl/TB-07_jsd) · design notes: [`NOTES.md`](../../target_csl/TB-07_jsd/NOTES.md)

**5/5 pass.** Latest result per version and case (rerun: `eval/TB-07_jsd/run.sh`, or `eval/TB-07_jsd/run.sh -v <version> -c <case>`).
sim_cycles covers the whole simulated run, including memcpy in and out.

| version | case | arch | status | sim_cycles | date |
|---|---|---|---|--:|---|
| v0 | blocks | wse3 | PASS | 143913 | 2026-12-14 |
| v0 | default | wse3 | PASS | 149024 | 2026-12-14 |
| v0 | fwdkl | wse3 | PASS | 42449 | 2026-12-14 |
| v0 | ignore | wse3 | PASS | 41956 | 2026-12-14 |
| v0 | revkl | wse3 | PASS | 43023 | 2026-12-14 |

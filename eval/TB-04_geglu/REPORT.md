# TB-04_geglu: evaluation

Triton source: [`source_triton/TB-04_geglu`](../../source_triton/TB-04_geglu) · CSL: [`target_csl/TB-04_geglu`](../../target_csl/TB-04_geglu) · design notes: [`NOTES.md`](../../target_csl/TB-04_geglu/NOTES.md)

**4/4 pass.** Latest result per version and case (rerun: `eval/TB-04_geglu/run.sh`, or `eval/TB-04_geglu/run.sh -v <version> -c <case>`).
sim_cycles covers the whole simulated run, including memcpy in and out.

| version | case | arch | status | sim_cycles | date |
|---|---|---|---|--:|---|
| v0 | default | wse3 | PASS | 35826 | 2026-12-14 |
| v0 | exact | wse3 | PASS | 22152 | 2026-12-14 |
| v0 | onerow | wse3 | PASS | 14714 | 2026-12-14 |
| v0 | tall | wse3 | PASS | 10870 | 2026-12-14 |

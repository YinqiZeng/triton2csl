# TB-10_rms_norm: evaluation

Triton source: [`source_triton/TB-10_rms_norm`](../../source_triton/TB-10_rms_norm) · CSL: [`target_csl/TB-10_rms_norm`](../../target_csl/TB-10_rms_norm) · design notes: [`NOTES.md`](../../target_csl/TB-10_rms_norm/NOTES.md)

**4/4 pass.** Latest result per version and case (rerun: `eval/TB-10_rms_norm/run.sh`, or `eval/TB-10_rms_norm/run.sh -v <version> -c <case>`).
sim_cycles covers the whole simulated run, including memcpy in and out.

| version | case | arch | status | sim_cycles | date |
|---|---|---|---|--:|---|
| v0 | default | wse3 | PASS | 213754 | 2026-12-14 |
| v0 | exact | wse3 | PASS | 20660 | 2026-12-14 |
| v0 | onerow | wse3 | PASS | 59537 | 2026-12-14 |
| v0 | ragged | wse3 | PASS | 58312 | 2026-12-14 |

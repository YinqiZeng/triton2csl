# TB-18_softmax: evaluation

Triton source: [`source_triton/TB-18_softmax`](../../source_triton/TB-18_softmax) · CSL: [`target_csl/TB-18_softmax`](../../target_csl/TB-18_softmax) · design notes: [`NOTES.md`](../../target_csl/TB-18_softmax/NOTES.md)

**5/5 pass.** Latest result per version and case (rerun: `eval/TB-18_softmax/run.sh`, or `eval/TB-18_softmax/run.sh -v <version> -c <case>`).
sim_cycles covers the whole simulated run, including memcpy in and out.

| version | case | arch | status | sim_cycles | date |
|---|---|---|---|--:|---|
| v0 | default | wse3 | PASS | 131359 | 2026-12-14 |
| v0 | exact | wse3 | PASS | 41301 | 2026-12-14 |
| v0 | onerow | wse3 | PASS | 155254 | 2026-12-14 |
| v0 | ragged | wse3 | PASS | 49941 | 2026-12-14 |
| v0 | stable | wse3 | PASS | 54705 | 2026-12-14 |

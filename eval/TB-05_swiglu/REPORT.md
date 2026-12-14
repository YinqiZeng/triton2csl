# TB-05_swiglu: evaluation

Triton source: [`source_triton/TB-05_swiglu`](../../source_triton/TB-05_swiglu) · CSL: [`target_csl/TB-05_swiglu`](../../target_csl/TB-05_swiglu) · design notes: [`NOTES.md`](../../target_csl/TB-05_swiglu/NOTES.md)

**4/4 pass.** Latest result per version and case (rerun: `eval/TB-05_swiglu/run.sh`, or `eval/TB-05_swiglu/run.sh -v <version> -c <case>`).
sim_cycles covers the whole simulated run, including memcpy in and out.

| version | case | arch | status | sim_cycles | date |
|---|---|---|---|--:|---|
| v0 | default | wse3 | PASS | 35865 | 2026-12-14 |
| v0 | exact | wse3 | PASS | 22567 | 2026-12-14 |
| v0 | scaled | wse3 | PASS | 19627 | 2026-12-14 |
| v0 | tall | wse3 | PASS | 12384 | 2026-12-14 |

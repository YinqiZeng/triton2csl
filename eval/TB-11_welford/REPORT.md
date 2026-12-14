# TB-11_welford: evaluation

Triton source: [`source_triton/TB-11_welford`](../../source_triton/TB-11_welford) · CSL: [`target_csl/TB-11_welford`](../../target_csl/TB-11_welford) · design notes: [`NOTES.md`](../../target_csl/TB-11_welford/NOTES.md)

**4/4 pass.** Latest result per version and case (rerun: `eval/TB-11_welford/run.sh`, or `eval/TB-11_welford/run.sh -v <version> -c <case>`).
sim_cycles covers the whole simulated run, including memcpy in and out.

| version | case | arch | status | sim_cycles | date |
|---|---|---|---|--:|---|
| v0 | blocks | wse3 | PASS | 50318 | 2026-12-14 |
| v0 | default | wse3 | PASS | 62911 | 2026-12-14 |
| v0 | multi | wse3 | PASS | 101998 | 2026-12-14 |
| v0 | onerow | wse3 | PASS | 101095 | 2026-12-14 |

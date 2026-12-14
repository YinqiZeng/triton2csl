# TB-20_gather_gemv: evaluation

Triton source: [`source_triton/TB-20_gather_gemv`](../../source_triton/TB-20_gather_gemv) · CSL: [`target_csl/TB-20_gather_gemv`](../../target_csl/TB-20_gather_gemv) · design notes: [`NOTES.md`](../../target_csl/TB-20_gather_gemv/NOTES.md)

**4/4 pass.** Latest result per version and case (rerun: `eval/TB-20_gather_gemv/run.sh`, or `eval/TB-20_gather_gemv/run.sh -v <version> -c <case>`).
sim_cycles covers the whole simulated run, including memcpy in and out.

| version | case | arch | status | sim_cycles | date |
|---|---|---|---|--:|---|
| v0 | default | wse3 | PASS | 73240 | 2026-12-14 |
| v0 | neg | wse3 | PASS | 24971 | 2026-12-14 |
| v0 | oneblk | wse3 | PASS | 95391 | 2026-12-14 |
| v0 | same | wse3 | PASS | 21419 | 2026-12-14 |

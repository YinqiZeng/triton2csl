# TB-23_int4_gemm: evaluation

Triton source: [`source_triton/TB-23_int4_gemm`](../../source_triton/TB-23_int4_gemm) · CSL: [`target_csl/TB-23_int4_gemm`](../../target_csl/TB-23_int4_gemm) · design notes: [`NOTES.md`](../../target_csl/TB-23_int4_gemm/NOTES.md)

**4/4 pass.** Latest result per version and case (rerun: `eval/TB-23_int4_gemm/run.sh`, or `eval/TB-23_int4_gemm/run.sh -v <version> -c <case>`).
sim_cycles covers the whole simulated run, including memcpy in and out.

| version | case | arch | status | sim_cycles | date |
|---|---|---|---|--:|---|
| v0 | default | wse3 | PASS | 112165 | 2026-12-14 |
| v0 | exact | wse3 | PASS | 29855 | 2026-12-14 |
| v0 | onetile | wse3 | PASS | 59058 | 2026-12-14 |
| v0 | ragged | wse3 | PASS | 31885 | 2026-12-14 |

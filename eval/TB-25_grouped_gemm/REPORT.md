# TB-25_grouped_gemm: evaluation

Triton source: [`source_triton/TB-25_grouped_gemm`](../../source_triton/TB-25_grouped_gemm) · CSL: [`target_csl/TB-25_grouped_gemm`](../../target_csl/TB-25_grouped_gemm) · design notes: [`NOTES.md`](../../target_csl/TB-25_grouped_gemm/NOTES.md)

**4/4 pass.** Latest result per version and case (rerun: `eval/TB-25_grouped_gemm/run.sh`, or `eval/TB-25_grouped_gemm/run.sh -v <version> -c <case>`).
sim_cycles covers the whole simulated run, including memcpy in and out.

| version | case | arch | status | sim_cycles | date |
|---|---|---|---|--:|---|
| v0 | default | wse3 | PASS | 93349 | 2026-12-14 |
| v0 | equal | wse3 | PASS | 158552 | 2026-12-14 |
| v0 | single | wse3 | PASS | 97283 | 2026-12-14 |
| v0 | skewed | wse3 | PASS | 196210 | 2026-12-14 |

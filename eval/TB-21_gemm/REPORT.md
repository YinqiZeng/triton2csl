# TB-21_gemm: evaluation

Triton source: [`source_triton/TB-21_gemm`](../../source_triton/TB-21_gemm) · CSL: [`target_csl/TB-21_gemm`](../../target_csl/TB-21_gemm) · design notes: [`NOTES.md`](../../target_csl/TB-21_gemm/NOTES.md)

**4/4 pass.** Latest result per version and case (rerun: `eval/TB-21_gemm/run.sh`, or `eval/TB-21_gemm/run.sh -v <version> -c <case>`).
sim_cycles covers the whole simulated run, including memcpy in and out.

| version | case | arch | status | sim_cycles | date |
|---|---|---|---|--:|---|
| v0 | default | wse3 | PASS | 123649 | 2026-12-14 |
| v0 | exact | wse3 | PASS | 32129 | 2026-12-14 |
| v0 | onetile | wse3 | PASS | 54938 | 2026-12-14 |
| v0 | ragged | wse3 | PASS | 28161 | 2026-12-14 |

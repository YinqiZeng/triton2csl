# TB-22_bf16xint16_gemm: evaluation

Triton source: [`source_triton/TB-22_bf16xint16_gemm`](../../source_triton/TB-22_bf16xint16_gemm) · CSL: [`target_csl/TB-22_bf16xint16_gemm`](../../target_csl/TB-22_bf16xint16_gemm) · design notes: [`NOTES.md`](../../target_csl/TB-22_bf16xint16_gemm/NOTES.md)

**4/4 pass.** Latest result per version and case (rerun: `eval/TB-22_bf16xint16_gemm/run.sh`, or `eval/TB-22_bf16xint16_gemm/run.sh -v <version> -c <case>`).
sim_cycles covers the whole simulated run, including memcpy in and out.

| version | case | arch | status | sim_cycles | date |
|---|---|---|---|--:|---|
| v0 | default | wse3 | PASS | 123632 | 2026-12-14 |
| v0 | exact | wse3 | PASS | 32357 | 2026-12-14 |
| v0 | onetile | wse3 | PASS | 51951 | 2026-12-14 |
| v0 | ragged | wse3 | PASS | 28347 | 2026-12-14 |

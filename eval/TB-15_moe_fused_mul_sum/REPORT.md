# TB-15_moe_fused_mul_sum: evaluation

Triton source: [`source_triton/TB-15_moe_fused_mul_sum`](../../source_triton/TB-15_moe_fused_mul_sum) · CSL: [`target_csl/TB-15_moe_fused_mul_sum`](../../target_csl/TB-15_moe_fused_mul_sum) · design notes: [`NOTES.md`](../../target_csl/TB-15_moe_fused_mul_sum/NOTES.md)

**4/4 pass.** Latest result per version and case (rerun: `eval/TB-15_moe_fused_mul_sum/run.sh`, or `eval/TB-15_moe_fused_mul_sum/run.sh -v <version> -c <case>`).
sim_cycles covers the whole simulated run, including memcpy in and out.

| version | case | arch | status | sim_cycles | date |
|---|---|---|---|--:|---|
| v0 | default | wse3 | PASS | 28477 | 2026-12-14 |
| v0 | map | wse3 | PASS | 27936 | 2026-12-14 |
| v0 | onetok | wse3 | PASS | 13222 | 2026-12-14 |
| v0 | ragged | wse3 | PASS | 24204 | 2026-12-14 |

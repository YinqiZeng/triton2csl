# TB-24_flash_attention: evaluation

Triton source: [`source_triton/TB-24_flash_attention`](../../source_triton/TB-24_flash_attention) · CSL: [`target_csl/TB-24_flash_attention`](../../target_csl/TB-24_flash_attention) · design notes: [`NOTES.md`](../../target_csl/TB-24_flash_attention/NOTES.md)

**5/5 pass.** Latest result per version and case (rerun: `eval/TB-24_flash_attention/run.sh`, or `eval/TB-24_flash_attention/run.sh -v <version> -c <case>`).
sim_cycles covers the whole simulated run, including memcpy in and out.

| version | case | arch | status | sim_cycles | date |
|---|---|---|---|--:|---|
| v0 | batch | wse3 | PASS | 161277 | 2026-12-14 |
| v0 | causal | wse3 | PASS | 328318 | 2026-12-14 |
| v0 | default | wse3 | PASS | 297479 | 2026-12-14 |
| v0 | oneblk | wse3 | PASS | 81526 | 2026-12-14 |
| v0 | smalln | wse3 | PASS | 929308 | 2026-12-14 |

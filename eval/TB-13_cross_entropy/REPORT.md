# TB-13_cross_entropy: evaluation

Triton source: [`source_triton/TB-13_cross_entropy`](../../source_triton/TB-13_cross_entropy) · CSL: [`target_csl/TB-13_cross_entropy`](../../target_csl/TB-13_cross_entropy) · design notes: [`NOTES.md`](../../target_csl/TB-13_cross_entropy/NOTES.md)

**5/5 pass.** Latest result per version and case (rerun: `eval/TB-13_cross_entropy/run.sh`, or `eval/TB-13_cross_entropy/run.sh -v <version> -c <case>`).
sim_cycles covers the whole simulated run, including memcpy in and out.

| version | case | arch | status | sim_cycles | date |
|---|---|---|---|--:|---|
| v0 | blocks | wse3 | PASS | 108940 | 2026-12-14 |
| v0 | default | wse3 | PASS | 108913 | 2026-12-14 |
| v0 | ignore | wse3 | PASS | 58486 | 2026-12-14 |
| v0 | smooth | wse3 | PASS | 58568 | 2026-12-14 |
| v0 | stable | wse3 | PASS | 45871 | 2026-12-14 |

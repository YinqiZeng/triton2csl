# TP-09_simple_flashattention: evaluation

Triton source: [`source_triton/TP-09_simple_flashattention`](../../source_triton/TP-09_simple_flashattention) · CSL: [`target_csl/TP-09_simple_flashattention`](../../target_csl/TP-09_simple_flashattention) · design notes: [`NOTES.md`](../../target_csl/TP-09_simple_flashattention/NOTES.md)

**8/8 pass.** Latest result per version and case (rerun: `eval/TP-09_simple_flashattention/run.sh`, or `eval/TP-09_simple_flashattention/run.sh -v <version> -c <case>`).
sim_cycles covers the whole simulated run, including memcpy in and out.

| version | case | arch | status | sim_cycles | date |
|---|---|---|---|--:|---|
| v0 | exact | wse3 | PASS | 116097 | 2026-12-12 |
| v0 | onecol | wse3 | PASS | 20604 | 2026-12-12 |
| v0 | p09 | wse3 | PASS | 403446 | 2026-12-12 |
| v0 | p09_b16 | wse3 | PASS | 63498 | 2026-12-12 |
| v0 | p09_b32 | wse3 | PASS | 132744 | 2026-12-12 |
| v0 | ragged | wse3 | PASS | 40768 | 2026-12-12 |
| v0 | stable | wse3 | PASS | 43605 | 2026-12-12 |
| v0 | tiny | wse3 | PASS | 7838 | 2026-12-12 |

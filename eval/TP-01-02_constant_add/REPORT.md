# TP-01-02_constant_add: evaluation

Triton source: [`source_triton/TP-01-02_constant_add`](../../source_triton/TP-01-02_constant_add) · CSL: [`target_csl/TP-01-02_constant_add`](../../target_csl/TP-01-02_constant_add) · design notes: [`NOTES.md`](../../target_csl/TP-01-02_constant_add/NOTES.md)

**7/7 pass.** Latest result per version and case (rerun: `eval/TP-01-02_constant_add/run.sh`, or `eval/TP-01-02_constant_add/run.sh -v <version> -c <case>`).
sim_cycles covers the whole simulated run, including memcpy in and out.

| version | case | arch | status | sim_cycles | date |
|---|---|---|---|--:|---|
| v0 | exact | wse3 | PASS | 3597 | 2026-12-12 |
| v0 | large | wse3 | PASS | 7806 | 2026-12-12 |
| v0 | odd | wse3 | PASS | 3882 | 2026-12-12 |
| v0 | p01 | wse3 | PASS | 4342 | 2026-12-12 |
| v0 | p02 | wse3 | PASS | 4706 | 2026-12-12 |
| v0 | single | wse3 | PASS | 18066 | 2026-12-12 |
| v0 | tiny | wse3 | PASS | 2594 | 2026-12-12 |

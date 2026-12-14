# TB-09_layer_norm: evaluation

Triton source: [`source_triton/TB-09_layer_norm`](../../source_triton/TB-09_layer_norm) · CSL: [`target_csl/TB-09_layer_norm`](../../target_csl/TB-09_layer_norm) · design notes: [`NOTES.md`](../../target_csl/TB-09_layer_norm/NOTES.md)

**4/4 pass.** Latest result per version and case (rerun: `eval/TB-09_layer_norm/run.sh`, or `eval/TB-09_layer_norm/run.sh -v <version> -c <case>`).
sim_cycles covers the whole simulated run, including memcpy in and out.

| version | case | arch | status | sim_cycles | date |
|---|---|---|---|--:|---|
| v0 | blocks | wse3 | PASS | 48504 | 2026-12-14 |
| v0 | default | wse3 | PASS | 71032 | 2026-12-14 |
| v0 | exact | wse3 | PASS | 31564 | 2026-12-14 |
| v0 | onerow | wse3 | PASS | 94795 | 2026-12-14 |

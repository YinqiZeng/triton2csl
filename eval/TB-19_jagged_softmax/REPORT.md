# TB-19_jagged_softmax: evaluation

Triton source: [`source_triton/TB-19_jagged_softmax`](../../source_triton/TB-19_jagged_softmax) · CSL: [`target_csl/TB-19_jagged_softmax`](../../target_csl/TB-19_jagged_softmax) · design notes: [`NOTES.md`](../../target_csl/TB-19_jagged_softmax/NOTES.md)

**4/4 pass.** Latest result per version and case (rerun: `eval/TB-19_jagged_softmax/run.sh`, or `eval/TB-19_jagged_softmax/run.sh -v <version> -c <case>`).
sim_cycles covers the whole simulated run, including memcpy in and out.

| version | case | arch | status | sim_cycles | date |
|---|---|---|---|--:|---|
| v0 | default | wse3 | PASS | 83880 | 2026-12-14 |
| v0 | exact | wse3 | PASS | 46894 | 2026-12-14 |
| v0 | onecol | wse3 | PASS | 77195 | 2026-12-14 |
| v0 | skewed | wse3 | PASS | 270949 | 2026-12-14 |

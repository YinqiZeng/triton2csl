# TB-12_kl_div: evaluation

Triton source: [`source_triton/TB-12_kl_div`](../../source_triton/TB-12_kl_div) · CSL: [`target_csl/TB-12_kl_div`](../../target_csl/TB-12_kl_div) · design notes: [`NOTES.md`](../../target_csl/TB-12_kl_div/NOTES.md)

**4/4 pass.** Latest result per version and case (rerun: `eval/TB-12_kl_div/run.sh`, or `eval/TB-12_kl_div/run.sh -v <version> -c <case>`).
sim_cycles covers the whole simulated run, including memcpy in and out.

| version | case | arch | status | sim_cycles | date |
|---|---|---|---|--:|---|
| v0 | blocks | wse3 | PASS | 35495 | 2026-12-14 |
| v0 | default | wse3 | PASS | 41628 | 2026-12-14 |
| v0 | logtgt | wse3 | PASS | 20325 | 2026-12-14 |
| v0 | onerow | wse3 | PASS | 73811 | 2026-12-14 |

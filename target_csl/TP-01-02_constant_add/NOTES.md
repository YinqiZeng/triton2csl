# TP-01-02 constant add: Triton → CSL

Source: `source_triton/TP-01-02_constant_add/kernel.py` (Triton-Puzzles Puzzle 2; Puzzle 1 is the case N0 == B0).
CSL template: SDK example `gemv-05-multiple-pes` (same program on a row of PEs, no communication).

## Mapping

| Triton | CSL |
|---|---|
| `grid = (cdiv(N0, B0),)` | `width = cdiv(N0, B0)` PEs in one row (`layout.csl`) |
| `pid = tl.program_id(0)` | the PE's x coordinate in the `@set_tile_code` loop |
| `offs = pid*B0 + tl.arange(0, B0)` | each PE owns a `[B0]f32` block; the host sends `x_pad[pid*B0:(pid+1)*B0]` |
| `mask = offs < N0` | `n_valid = min(B0, N0 - pid*B0)`, computed at compile time; DSDs cover only `n_valid` elements |
| `tl.load` / `tl.store` | `memcpy_h2d` / `memcpy_d2h` (host) + DSD reads and writes (device) |
| `x + 10.0` | `@fadds(z_dsd, x_dsd, 10.0)` |

`run.py` also checks the mask: padding slots `z[N0:]` must stay 0.

## Who did what

- Triton: upstream solution.
- CSL v0_direct: human + AI (written 2026-12-08 in `~/Home/Cerebras/Triton_mirror/p02-constant-add-block`, moved here).

## Versions and results

Simulator cycles are for the whole run, including memcpy in and out (`results/summary.csv`).

| Version | Change | wse3: p02 (200/32) | wse3: large (1000/64) |
|---|---|---|---|
| v0_direct | direct mirror of the Triton tiling | 4706 | 7806 |
| v1_optimized | not started | | |

All 7 cases pass on wse3 (SDK 2.10.1). The earlier mirror was also checked on wse2 with 200/32.

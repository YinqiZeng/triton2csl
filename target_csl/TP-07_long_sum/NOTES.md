# TP-07 long sum: Triton → CSL

Source: `source_triton/TP-07_long_sum/kernel.py` (Triton-Puzzles Puzzle 7). `z[i] = sum_j x[i, j]`.
CSL template: SDK example `gemv-08-routes-3`. We keep its **West→East reduction chain** (two colors in a
checkerboard) and drop its `x` broadcast down the columns (long sum has no vector to broadcast).

## Why this puzzle and this template

TP-01-02 had no PE-to-PE traffic. In Puzzle 7, each Triton program runs a sequential `for` loop over the
long axis and adds into `acc`. On the WSE we unroll that loop **across PEs**: each PE column handles one
loop iteration (one `B1`-wide chunk), and `acc +=` becomes partial sums flowing east over the fabric.
That is exactly the second half of gemv-08 (`reduce` task: left column sends, middle columns
`@fadds(out, y, in)`, right column `@fadds(y, y, in)`).

## Mapping

| Triton | CSL |
|---|---|
| `grid = (cdiv(N0, B0),)`, `pid_0` | PE row `py`, `H = cdiv(N0, B0)` rows |
| `for t in range(0, T, B1)` | PE column `px`, `W = cdiv(T, B1)` columns; iteration `t = px*B1` |
| `rows = pid_0*B0 + arange(B0)` | each PE holds `B0` rows |
| `cols = t + arange(B1)` | each PE holds a `[B0 x B1]` tile of `x` (row-major) |
| `mask = (rows < N0) & (cols < T)` | `rows_valid = min(B0, N0 - py*B0)`, `cols_valid = min(B1, T - px*B1)`, set at compile time in `layout.csl` |
| `tl.load(..., mask, 0.0)` | host pads `x` with 0 to `[H*B0, W*B1]`; DSDs cover only the valid part |
| `tl.sum(x, axis=1)` | `cols_valid` calls of `@fadds(z_dsd, z_dsd, col_dsd)`; `col_dsd` walks one tile column (stride `B1`), see note below |
| `acc += ...` across loop iterations | West→East chain: column 0 sends `partial[B0]`, middle columns add and forward, last column keeps `z` |
| `tl.store(z_ptr + rows, acc, rows < N0)` | host `memcpy_d2h` of `z` from the right PE column only, then drops the padded rows |

Note on the row reduction: a DSD `@fadds` adds element-wise, it does not reduce a vector to a scalar.
Options for `tl.sum(axis=1)` on one PE: (a) a scalar loop over `cols_valid`; (b) a 2D tensor-access DSD
walking a column of the tile, accumulating the `B1` columns into a `[B0]` vector with `cols_valid`
`@fadds` calls (works because the tile is `B0 x B1`); (c) `@fmacs` with a ones-vector. v0 picks (b): it's
a direct translation and keeps the reduction inside DSD ops.

Edge cases the cases cover: `onecol` (W == 1: no fabric traffic at all, the single column is both left and
right, so the template's left/middle/right branch needs a fourth "only" case), `onerow` (H == 1), and
ragged rows/columns (`p07`, `ragged`). Padding rows of `z` must stay 0.

## Template → TP-07 changes (done)

- `layout.csl`: params `N0, T, B0, B1`; rectangle `W x H`; kept the checkerboard (renamed
  `acc_color_1/2`); dropped `x_color` and its routes; passes `px`, `W`, `rows_valid`, `cols_valid` per PE.
- `pe_program.csl`: `x: [B0*B1]f32` (row-major tile), `z: [B0]f32`. `compute()` runs `local_row_sums()`
  and then `reduce_east()` directly. There is no `recv_x` wavelet-triggered task and no separate `reduce`
  task. Fabric DSDs have extent `rows_valid`, the same for every PE in a row. `W == 1` skips the fabric
  and goes straight to the exit task.
- `run.py`: pads `x` to `[H*B0, W*B1]` and reshapes it to `(py, px, B0, B1)` tiles. It sends them to all
  `W x H` PEs, reads `z` back from column `W-1`, and checks that padded rows stay 0.
- `commands.sh`: 2D fabric dims `(W+7) x (H+2)`, params from `meta.json`.

## Who did what

- Triton: upstream solution (TP-07 cases written 2026-12-08, all 6 pass in the interpreter).
- CSL v0_direct: AI (Claude), written and verified 2026-12-08.

## Versions and results

| Version | Change | wse3: p07 (4x200, 1/32) | wse3: large (32x1000, 8/64) |
|---|---|---|---|
| v0_direct | direct mirror of the Triton tiling | 3494 | 36781 |
| v1_optimized | not started | | |

Cycles are for the whole simulated run, including memcpy (`results/summary.csv`). All 6 cases pass on
wse3 (SDK 2.10.1); `p07` also passes on wse2. Other wse3 cycle counts: exact 5049, ragged 3617,
onecol 2899, onerow 5060.

Ideas for v1 (not measured yet): the cycle counts include memcpy, so first measure kernel-only cycles
with the `<time>` module. Things to try for `large`:
- the local reduction is 64 short `@fadds` (8 elements each), one per tile column. Storing the tile
  column-major, or using a 2D DSD, could cut the per-op overhead.
- the last column waits for a chain W-1 hops long. A tree reduction, or starting the send before the local
  sums finish, could shorten it.

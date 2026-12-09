# TP-09 simple flash attention: Triton → CSL

Source: `source_triton/TP-09_simple_flashattention/kernel.py` (Triton-Puzzles Puzzle 9).
`z[i] = sum_j softmax_j(q[i] * k[j]) * v[j]`, with scalar q, k, v, computed in one pass using online softmax.
CSL template: SDK example `gemv-08-routes-3`. It has both fabric patterns this kernel needs:

| gemv-08 | TP-09 |
|---|---|
| top row broadcasts `x` SOUTH down each column | top row sends this column's `[k \| v]` SOUTH |
| (none) | column 0 sends this row's `q` EAST (same multicast pattern, turned sideways) |
| WEST→EAST chain of partial `Ax` (checkerboard colors) | WEST→EAST chain of online-softmax state `[m \| s \| acc]` |
| right column holds `y` | right column computes `z = acc / s` |

## Mapping

| Triton | CSL |
|---|---|
| `grid = (cdiv(N0, B0),)`, `pid_0` | PE row `py`, `H = cdiv(N0, B0)` rows, B0 queries each |
| `for t in range(0, T, B0)` | PE column `px`, `W = cdiv(T, B0)` columns, B0 keys each |
| `qi < N0`, `kj < T` | `rows_valid = min(B0, N0 - py*B0)`, `cols_valid = min(B0, T - px*B0)`, set per PE at compile time in `layout.csl` (no position index sent over the fabric) |
| `q = tl.load(q_ptr + qi, qi < N0, 0.0)` | host pads q with 0 and copies block `py` into the column-0 PE of row `py`; it is sent EAST along the row |
| `k, v = tl.load(...kj, kj < T, 0.0)` | host copies `[k \| v]` block `px` into the top PE of column `px`; it is sent SOUTH down the column (v goes with k: `v[j]` scales column j of x) |
| `x = q[:, None] * k[None, :]` | tile stored column-major `X[j*B0 + i]`; one `@fmuls(col_j, q, k[j])` per key column |
| `tl.where(kj < T, x, -inf)` | the loops only visit columns `j < cols_valid`. Skipping a column has the same effect as -inf: it adds nothing to the max, and exp(-inf) = 0 adds nothing to s or acc |
| `tl.max(x, axis=1)` | `@fmovs(m, col_0)`, then `@fmaxs(m, m, col_j)` per column |
| `p = tl.exp(x - m[:, None])` | `@fsubs(col_j, col_j, m)` per column, then one `@map(math.exp_f32, ...)` over the valid part of the tile |
| `tl.sum(p, axis=1)`, `tl.sum(p * v, axis=1)` | `@fadds(s, s, col_j)` and `@fmacs(acc, acc, col_j, v[j])` per column |
| loop-carried `m, s, acc` with `alpha = exp(m - m_new)` | each PE computes its block's `(m, s, acc)` alone (start m = -inf, so alpha drops out). Then the online-softmax **merge** runs along the row: `m = max(m_w, m)`, `s = s_w·e^(m_w-m_new) + s·e^(m-m_new)`, `acc` likewise. Column 0 doesn't merge, because merging with m = -inf gives NaN |
| `tl.store(z_ptr + qi, acc / s, qi < N0)` | last column: `@map(div_f32, acc, s, z)` over `rows_valid` only; host checks that padded z stays 0 |

Loop → space: Triton runs the key blocks one after another and rescales `(s, acc)` by `alpha` each time.
Here all key blocks run at the same time on different PEs, and the same rescaling happens when two
partial states are merged. This is the split-K / "flash-decoding" form of the same math.

Per-PE phases (`pe_program.csl`): (1) inputs: send/receive `[k|v]` and `q`; two tasks set flags,
and the tile starts when both are set. (A single task activated twice runs only once, so a counter
in one task would not work.) (2) local tile. (3) merge chain. Queues 2–7 each have their own ID (see problem 4).

Memory per PE (B0 = 64): tile 16 KB + q, kv, state, scratch, z ≈ 4.5 KB.

## Problems hit along the way (cslc / SDK 2.10.1)

1. `local_task_id` can't be used as a variable name: it is a builtin type.
2. Too many 2D (`mem4d_dsd`) DSDs at file scope → `exceeded register limit for file 'SS' with limit '16'`.
   Fix: whole-tile DSDs are 1D (the tile is contiguous); the 4 broadcast DSDs are built inside the task.
3. Reusing a 2D DSD after an `if` in the same task → `operand #0 does not dominate this use`, even
   when the condition is compile-time. Reproduced in isolation; fix: move the `if`s into helper functions.
4. **Deadlock**: the k/v send and receive both used queue 4. On WSE-3 an async fabric op runs on the
   microthread with its queue's ID, so the top row's receive (issued first) blocked its own send.
   gemv-08 shares the ID safely only because its receive is a wavelet-triggered task, not an async op.
   Fix: send on OQ 5.

## Who did what

- Triton: puzzle solution (written in the Triton-Puzzles walkthrough); TP-09 cases written 2026-12-08, all 6 pass in the interpreter.
- CSL v0_direct design (q along the row, k|v down the column, state merge chain): Yinqi, pseudocode kept in `v0_direct/PLAN.md`.
- CSL v0_direct code: AI (Claude), written and verified 2026-12-09.

## Versions and results

| Version | Change | wse3: p09 (200x200, B0 64, 4x4 PEs) |
|---|---|---|
| v0_direct | direct mirror of the Triton tiling | 403446 |
| v1_optimized | not started | |

Cycles are for the whole simulated run, including memcpy (`sim_stats.json` → `cycle_count`). All 6
cases pass on wse3 (SDK 2.10.1). Other wse3 cycle counts: exact 116097, ragged 40768, onecol 20604,
tiny 7838, stable 43605.

B0 sweep on the same 200x200 problem (cases `p09_b32`, `p09_b16` added to test.py 2026-12-09):

| B0 | PEs | tile elements per PE | cycles (whole run) | speedup vs B0 64 |
|---|---|---|---|---|
| 64 | 4x4 = 16 | 4096 | 403446 | 1.0x |
| 32 | 7x7 = 49 | 1024 | 132744 | 3.0x |
| 16 | 13x13 = 169 | 256 | 63498 | 6.4x |

Per-PE work drops 4x for each halving of B0, but the speedup shrinks (3.0x, then 2.1x). The costs that don't depend
on tile size grow with the grid (memcpy, the W-long serial merge chain, the H-long kv broadcast).

Ideas for v1 (not measured yet): cycles grow about as fast as B0², so the per-element `exp` is the likely cost:
`@map(math.exp_f32)` is a software exp run on all 4096 tile elements. First measure kernel-only time with
`<time>`, then try: a cheaper exp (exp2 with the log2(e) scale folded into q), or not storing the tile
(compute column j twice instead of keeping X).

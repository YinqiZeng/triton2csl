"""TP-07 long sum: Triton kernel.

Source: Triton-Puzzles, Puzzle 7 "Long Sum" (solved version). z[i] = sum_j x[i, j].
Each program owns B0 rows and walks the long axis T in chunks of B1 with a for loop.
"""
import triton
import triton.language as tl


@triton.jit
def sum_kernel(x_ptr, z_ptr, N0, N1, T, B0: tl.constexpr, B1: tl.constexpr):
    pid_0 = tl.program_id(0)
    rows = pid_0 * B0 + tl.arange(0, B0)
    acc = tl.zeros([B0], dtype=tl.float32)
    for t in range(0, T, B1):                    # walk the long axis B1 at a time
        cols = t + tl.arange(0, B1)
        mask = (rows[:, None] < N0) & (cols[None, :] < T)
        x = tl.load(x_ptr + rows[:, None] * T + cols[None, :], mask, 0.0)
        acc += tl.sum(x, axis=1)
    tl.store(z_ptr + rows, acc, rows < N0)

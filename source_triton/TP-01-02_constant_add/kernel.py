"""TP-01-02 constant add: Triton kernel.

Source: Triton-Puzzles, Puzzle 2 "Constant Add Block" (solved version). Puzzle 1 is the special
case N0 == B0 (one block, mask all true), covered by the `p01` test case.
"""
import triton
import triton.language as tl


@triton.jit
def add_mask2_kernel(x_ptr, z_ptr, N0, B0: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * B0 + tl.arange(0, B0)
    mask = offs < N0
    x = tl.load(x_ptr + offs, mask)
    tl.store(z_ptr + offs, x + 10.0, mask)

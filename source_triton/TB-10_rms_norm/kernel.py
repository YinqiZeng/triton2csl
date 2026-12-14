"""TB-10 rms norm: Triton kernel.

Source: TritonBench,
tritonbench/operators/rms_norm/fused_triton.py.
Changes from upstream: UPSTREAM.md.
"""
import triton
import triton.language as tl


@triton.jit
def _rms_rows(X, W, Y, R, M, N, eps, BM: tl.constexpr, BN: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    rows = pid * BM + tl.arange(0, BM)
    cols = tl.arange(0, BN)
    offsets = rows[:, None] * N + cols[None, :]
    valid = (rows[:, None] < M) & (cols[None, :] < N)
    x = tl.load(X + offsets, valid, 0).to(tl.float32)
    w = tl.load(W + cols, cols < N, 0)
    variance = tl.sum(x * x, 1) / N
    r = tl.rsqrt(variance + eps)
    result = (x * r[:, None]).to(X.dtype.element_ty) * w[None, :]
    tl.store(R + rows, r, rows < M)
    tl.store(Y + offsets, result, valid)

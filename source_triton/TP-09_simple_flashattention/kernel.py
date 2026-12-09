"""TP-09 simple flash attention: Triton kernel.

Source: Triton-Puzzles, Puzzle 9 "Simple FlashAttention" (solved version). Scalar q, k, v:
z[i] = sum_j softmax_j(q[i] * k[j]) * v[j], computed in one pass with the online-softmax trick
(running max m, running denominator s, running numerator acc).
"""
import triton
import triton.language as tl


@triton.jit
def flashatt_kernel(q_ptr, k_ptr, v_ptr, z_ptr, N0, T, B0: tl.constexpr):
    pid_0 = tl.program_id(0)
    qi = pid_0 * B0 + tl.arange(0, B0)                 # queries i
    q = tl.load(q_ptr + qi, qi < N0, 0.0)
    m = tl.full([B0], float("-inf"), tl.float32)       # running max
    s = tl.zeros([B0], dtype=tl.float32)               # running softmax denominator
    acc = tl.zeros([B0], dtype=tl.float32)             # running sum of p * v
    for t in range(0, T, B0):
        kj = t + tl.arange(0, B0)                      # keys j
        mask_kj = kj < T
        k = tl.load(k_ptr + kj, mask_kj, 0.0)
        v = tl.load(v_ptr + kj, mask_kj, 0.0)
        x = q[:, None] * k[None, :]
        x = tl.where(mask_kj[None, :], x, float("-inf"))
        m_new = tl.maximum(m, tl.max(x, axis=1))
        alpha = tl.exp(m - m_new)                      # rescale old stats to the new max
        p = tl.exp(x - m_new[:, None])
        s = s * alpha + tl.sum(p, axis=1)
        acc = acc * alpha + tl.sum(p * v[None, :], axis=1)
        m = m_new
    tl.store(z_ptr + qi, acc / s, qi < N0)

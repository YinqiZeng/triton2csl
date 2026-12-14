"""TB-24 flash attention: Triton kernel.

Source: TritonBench,
tritonbench/kernels/triton_fused_attention.py.
Changes from upstream: UPSTREAM.md.
"""
import triton
import triton.language as tl


@triton.jit
def _attn_fwd_iteration(
    q,
    k,
    offs_m,
    start_n,
    offs_n,
    qk_scale,
    l_i,
    m_i,
    acc,
    v,
    STAGE: tl.constexpr,
):
    qk = tl.dot(q, k)
    if STAGE == 2:
        mask = offs_m[:, None] >= (start_n + offs_n[None, :])
        qk = qk * qk_scale + tl.where(mask, 0, -1.0e6)
        m_ij = tl.maximum(m_i, tl.max(qk, 1))
        qk -= m_ij[:, None]
    else:
        m_ij = tl.maximum(m_i, tl.max(qk, 1) * qk_scale)
        qk = qk * qk_scale - m_ij[:, None]
    p = tl.math.exp2(qk)
    l_ij = tl.sum(p, 1)
    # -- update m_i and l_i
    alpha = tl.math.exp2(m_i - m_ij)
    l_i = l_i * alpha + l_ij
    # -- update output accumulator --
    acc = acc * alpha[:, None]
    acc = tl.dot(p, v, acc)
    # update m_i and l_i
    m_i = m_ij
    return l_i, m_i, acc


@triton.jit
def _attn_fwd_key_range(
    start_m,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    STAGE: tl.constexpr,
    N_CTX: tl.constexpr,
):
    cut = start_m * BLOCK_M // BLOCK_N * BLOCK_N
    if STAGE == 1:
        return 0, cut
    elif STAGE == 2:
        return cut, (start_m + 1) * BLOCK_M
    return 0, N_CTX


@triton.jit
def _attn_fwd_inner(
    acc,
    l_i,
    m_i,
    q,
    K_ptrs,
    V_ptrs,
    stride_kn,
    stride_vk,
    start_m,
    qk_scale,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    STAGE: tl.constexpr,
    offs_m,
    offs_n,
    N_CTX: tl.constexpr,
):
    lo, hi = _attn_fwd_key_range(start_m, BLOCK_M, BLOCK_N, STAGE, N_CTX)
    K_ptrs += lo * stride_kn
    V_ptrs += lo * stride_vk
    # loop over k, v and update accumulator
    for start_n in tl.range(lo, hi, BLOCK_N):
        k = tl.load(K_ptrs)
        v = tl.load(V_ptrs)
        l_i, m_i, acc = _attn_fwd_iteration(
            q, k, offs_m, start_n, offs_n, qk_scale, l_i, m_i, acc, v, STAGE
        )
        V_ptrs += BLOCK_N * stride_vk
        K_ptrs += BLOCK_N * stride_kn
    return acc, l_i, m_i


@triton.jit
def _attn_fwd(
    Q,
    K,
    V,
    sm_scale,
    Out,
    stride_z,
    stride_h,
    stride_m,
    stride_k,
    H,
    N_CTX,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    STAGE: tl.constexpr,
):
    tl.static_assert(BLOCK_N <= HEAD_DIM)
    start_m = tl.program_id(0)
    off_hz = tl.program_id(1)
    off_z = off_hz // H
    off_h = off_hz % H
    qvk_offset = off_z.to(tl.int64) * stride_z + off_h.to(tl.int64) * stride_h

    # initialize pointers: rows are positions, columns are head dims (K is loaded transposed)
    Q_ptrs = (
        Q
        + qvk_offset
        + (start_m * BLOCK_M + tl.arange(0, BLOCK_M))[:, None] * stride_m
        + tl.arange(0, HEAD_DIM)[None, :] * stride_k
    )
    V_ptrs = (
        V
        + qvk_offset
        + tl.arange(0, BLOCK_N)[:, None] * stride_m
        + tl.arange(0, HEAD_DIM)[None, :] * stride_k
    )
    K_ptrs = (
        K
        + qvk_offset
        + tl.arange(0, HEAD_DIM)[:, None] * stride_k
        + tl.arange(0, BLOCK_N)[None, :] * stride_m
    )
    O_ptrs = (
        Out
        + qvk_offset
        + (start_m * BLOCK_M + tl.arange(0, BLOCK_M))[:, None] * stride_m
        + tl.arange(0, HEAD_DIM)[None, :] * stride_k
    )
    # initialize offsets
    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    # initialize pointer to m and l
    m_i = tl.zeros([BLOCK_M], dtype=tl.float32) - float("inf")
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32) + 1.0
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)
    # load scales
    qk_scale = sm_scale
    qk_scale *= 1.44269504  # 1/log(2)
    # load q: it will stay in SRAM throughout
    q = tl.load(Q_ptrs, mask=offs_m[:, None] < N_CTX, other=0.0)
    # stage 1: off-band
    # For causal = True, STAGE = 3 and _attn_fwd_inner gets 1 as its STAGE
    # For causal = False, STAGE = 1, and _attn_fwd_inner gets 3 as its STAGE
    if STAGE & 1:
        acc, l_i, m_i = _attn_fwd_inner(
            acc, l_i, m_i, q, K_ptrs, V_ptrs, stride_m, stride_m, start_m, qk_scale,
            BLOCK_M, BLOCK_N, 4 - STAGE, offs_m, offs_n, N_CTX,
        )
    # stage 2: on-band
    if STAGE & 2:
        acc, l_i, m_i = _attn_fwd_inner(
            acc, l_i, m_i, q, K_ptrs, V_ptrs, stride_m, stride_m, start_m, qk_scale,
            BLOCK_M, BLOCK_N, 2, offs_m, offs_n, N_CTX,
        )
    # epilogue
    acc = acc / l_i[:, None]
    tl.store(O_ptrs, acc.to(Out.type.element_ty), mask=offs_m[:, None] < N_CTX)

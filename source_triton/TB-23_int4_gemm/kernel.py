"""TB-23 int4 gemm: Triton kernel.

Source: TritonBench,
tritonbench/operators/int4_gemm/kernel.py.
Changes from upstream: UPSTREAM.md.
"""
import triton
import triton.language as tl


@triton.jit
def matmul_kernel(
    # Pointers to matrices
    a_ptr,
    b_ptr,
    c_ptr,
    # Matrix dimensions.
    M,
    N,
    K,
    # The stride variables represent how much to increase the ptr by when moving by 1
    # element in a particular dimension. E.g. `stride_am` is how much to increase `a_ptr`
    # by to get the element one row down (A has M rows).
    #
    # We assume `b` is packed with 2 `int4` elements per K, i.e. it's a
    # (K//2)xNx(2xint4) matrix, represented in Triton as (K//2)xNxi8.  If K
    # is the minor dimension, then stride_bk should logically be 0.5.  But
    # we don't want a fractional stride!  So let the given stride be the
    # stride per 2xint4.
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    # Meta-parameters
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
):
    """Kernel for computing the matmul C = A x B.
    A has shape (M, K), B has shape (K, N) and C has shape (M, N)
    """
    tl.device_assert(K % BLOCK_SIZE_K == 0)

    # -----------------------------------------------------------
    # Map program ids `pid` to the block of C it should compute.
    # This is done in a grouped ordering to promote L2 data reuse.
    # See above `L2 Cache Optimizations` section for details.
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + (pid % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    # ----------------------------------------------------------
    # Create pointers for the first blocks of A and B.
    # We will advance this pointer as we move in the K direction
    # and accumulate.
    #
    # To avoid a layout-incompatible join+permute+reshape when unpacking
    # int4 weights, we load A's even and odd K-columns separately and
    # compute two half-K dot products:
    #   C += A_even @ B_lo + A_odd @ B_hi
    # This is equivalent to C += A @ unpack(B) but never materializes
    # the full (K, N) unpacked tensor.
    offs_am = (pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)) % M
    offs_bn = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)) % N
    offs_half_k = tl.arange(0, BLOCK_SIZE_K // 2)
    # a_even_ptrs loads A[:, 0], A[:, 2], A[:, 4], ... (even K-columns)
    # a_odd_ptrs  loads A[:, 1], A[:, 3], A[:, 5], ... (odd  K-columns)
    a_even_ptrs = a_ptr + (
        offs_am[:, None] * stride_am + (2 * offs_half_k)[None, :] * stride_ak
    )
    a_odd_ptrs = a_ptr + (
        offs_am[:, None] * stride_am + (2 * offs_half_k + 1)[None, :] * stride_ak
    )
    b_ptrs = b_ptr + (offs_half_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn)

    # -----------------------------------------------------------
    # Iterate to compute a block of the C matrix.
    # We accumulate into a `[BLOCK_SIZE_M, BLOCK_SIZE_N]` block
    # of fp32 values for higher accuracy.
    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        remaining = K - k * BLOCK_SIZE_K
        a_even = tl.load(
            a_even_ptrs, mask=(2 * offs_half_k)[None, :] < remaining, other=0.0
        )
        a_odd = tl.load(
            a_odd_ptrs, mask=(2 * offs_half_k + 1)[None, :] < remaining, other=0.0
        )
        b = tl.load(b_ptrs)
        tl.static_assert(b.dtype == tl.int8)

        # Unpack `b` into float low/high nibbles with sign extension.
        _4_i8 = tl.full((1,), 4, dtype=tl.int8)
        b_lo = ((b << _4_i8) >> _4_i8).to(a_even.dtype)
        b_hi = (b >> _4_i8).to(a_even.dtype)

        # Two half-K dots instead of one full-K dot.
        # Equivalent to: accumulator += dot(a, join(b_lo, b_hi).permute().reshape())
        accumulator += tl.dot(a_even, b_lo) + tl.dot(a_odd, b_hi)
        a_even_ptrs += BLOCK_SIZE_K * stride_ak
        a_odd_ptrs += BLOCK_SIZE_K * stride_ak
        b_ptrs += BLOCK_SIZE_K * stride_bk // 2

    c = accumulator.to(c_ptr.dtype.element_ty)

    offs_cm = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    c_ptrs = c_ptr + stride_cm * offs_cm[:, None] + stride_cn * offs_cn[None, :]
    c_mask = (offs_cm[:, None] < M) & (offs_cn[None, :] < N)
    tl.store(c_ptrs, c, mask=c_mask)

"""TB-20 gather gemv: Triton kernel.

Source: TritonBench,
tritonbench/operators/gather_gemv/triton_gather_gemv.py.
Changes from upstream: UPSTREAM.md.
"""
import triton
import triton.language as tl


@triton.jit
def triton_red_fused_mv_0(
    in_ptr0,
    in_ptr1,
    in_ptr2,
    out_ptr1,
    xnumel,
    rnumel,
    XBLOCK: tl.constexpr,
    RBLOCK: tl.constexpr,
):
    xoffset = tl.program_id(0).to(tl.int64) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None].to(tl.int64)
    xmask = xindex < xnumel
    rbase = tl.arange(0, RBLOCK)[None, :].to(tl.int64)
    x0 = xindex
    # x0 // rnumel should have the same value of either 0 or 1
    tmp0 = tl.load(in_ptr0 + (x0 // rnumel), None, eviction_policy="evict_last")
    _tmp11 = tl.full([XBLOCK, RBLOCK], 0, tl.float32)
    for roffset in range(0, rnumel, RBLOCK):
        rindex = roffset + rbase
        rmask = rindex < rnumel
        r1 = rindex  # size (1, RBLOCK)
        tmp7 = tl.load(in_ptr2 + (r1), None, eviction_policy="evict_last").to(
            tl.float32
        )
        tmp1 = tmp0 + 8
        tmp2 = tmp0 < 0
        tmp3 = tl.where(tmp2, tmp1, tmp0)  # size (XBLOCK, 1)
        # in_ptr1 has (B, S, S) shape, tmp3 is the 2nd dimension with stride of S * S.
        tmp4 = tl.load(
            in_ptr1 + (r1 + (rnumel * (x0 % rnumel)) + (rnumel * rnumel * tmp3)),
            None,
            eviction_policy="evict_first",
        )
        tmp5 = tmp4.to(tl.float32)
        tmp6 = tmp5.to(tl.float32)
        tmp8 = tmp7.to(tl.float32)
        tmp9 = tmp6 * tmp8  # (XBLOCK, RBLOCK) * (1, RBLOCK)
        tmp10 = tl.broadcast_to(tmp9, [XBLOCK, RBLOCK])
        tmp12 = _tmp11 + tmp10
        _tmp11 = tmp12
    tmp11 = tl.sum(_tmp11, 1)[:, None]
    tmp13 = tmp11.to(tl.float32)
    tl.store(out_ptr1 + (x0), tmp13, None)

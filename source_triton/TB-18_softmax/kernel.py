"""TB-18 softmax: Triton kernel.

Source: TritonBench,
tritonbench/operators/softmax/operator.py.
Changes from upstream: UPSTREAM.md.
"""
import triton
import triton.language as tl


@triton.jit
def softmax_kernel_multirow(
    output_ptr,
    input_ptr,
    input_row_stride,
    output_row_stride,
    n_cols,
    n_rows,
    BLOCK_SIZE: tl.constexpr,
    ROWS_PER_PROGRAM: tl.constexpr,
):
    # 2D parallel layout: each program processes ROWS_PER_PROGRAM rows
    # simultaneously using [ROWS_PER_PROGRAM, BLOCK_SIZE] tensor layout.
    # This mirrors torch.compile's persistent_reduction approach.
    prog_idx = tl.program_id(0)
    row_offsets = prog_idx * ROWS_PER_PROGRAM + tl.arange(0, ROWS_PER_PROGRAM)
    col_offsets = tl.arange(0, BLOCK_SIZE)

    # [ROWS_PER_PROGRAM, BLOCK_SIZE] index grid
    indices = row_offsets[:, None] * input_row_stride + col_offsets[None, :]
    mask = (row_offsets[:, None] < n_rows) & (col_offsets[None, :] < n_cols)

    # Load all rows at once
    data = tl.load(input_ptr + indices, mask=mask, other=-float("inf"))

    # Row-wise max, exp, sum, normalize — reductions along axis=1
    row_max = tl.max(data, axis=1)[:, None]
    numerator = tl.exp(data - row_max)
    denominator = tl.sum(numerator, axis=1)[:, None]
    softmax_output = numerator / denominator

    # Store
    out_indices = row_offsets[:, None] * output_row_stride + col_offsets[None, :]
    tl.store(output_ptr + out_indices, softmax_output, mask=mask)

# TritonBench catalog

All 57 operators in [`tritonbench/operators/`](https://github.com/meta-pytorch/tritonbench/tree/8ecb9aaa4c5c2cfd96d44a865377b52acac9969a/tritonbench/operators)
at commit `8ecb9aa`, and what this repo does with each. (`test_op`, a dummy for TritonBench's own tests, is not counted.)

| Decision | Ops |
|---|---|
| Added to `source_triton/` | 25 |
| Later: worth adding, but needs extra work first | 6 |
| Left out | 26 |

An operator folder is a benchmark setup, not always a kernel. 30 of the 57 folders contain Triton code; the other 27
call kernels that live elsewhere, or have none.

## Added

Levels: L1 independent PEs, L2 one fabric stage, L3 custom routing or pipeline, L4 several phases. They are our
estimate of the CSL difficulty, made before writing any CSL for these ops.

| ID | Op | Level | What it does |
|---|---|---|---|
| [TB-01](source_triton/TB-01_vector_add/UPSTREAM.md) | vector_add | L1 | Elementwise c = a + b; no communication between programs. |
| [TB-02](source_triton/TB-02_vector_exp/UPSTREAM.md) | vector_exp | L1 | Elementwise exp(x). |
| [TB-03](source_triton/TB-03_low_mem_dropout/UPSTREAM.md) | low_mem_dropout | L1 | Dropout from a mask packed 8 elements to a byte. The mask is an input, so the result is deterministic. |
| [TB-04](source_triton/TB-04_geglu/UPSTREAM.md) | geglu | L1 | Gated activation; only the GEGLU step of TritonBench's MLP is a Triton kernel. |
| [TB-05](source_triton/TB-05_swiglu/UPSTREAM.md) | swiglu | L1 | Gated activation; only the SwiGLU step of TritonBench's MLP is a Triton kernel. |
| [TB-06](source_triton/TB-06_rope/UPSTREAM.md) | rope | L1 | Rotary position embedding, rotates q and k in place. |
| [TB-07](source_triton/TB-07_jsd/UPSTREAM.md) | jsd | L1 | Generalized Jensen-Shannon divergence, per element (no reduction in the kernel). |
| [TB-08](source_triton/TB-08_sum/UPSTREAM.md) | sum | L2 | Sum of a vector; programs combine through tl.atomic_add. |
| [TB-09](source_triton/TB-09_layer_norm/UPSTREAM.md) | layer_norm | L2 | Two passes over each row (mean, variance), then normalize. Pairs with TB-11. |
| [TB-10](source_triton/TB-10_rms_norm/UPSTREAM.md) | rms_norm | L2 | Forward pass; several rows per program. Upstream only runs this kernel on Blackwell GPUs. |
| [TB-11](source_triton/TB-11_welford/UPSTREAM.md) | welford | L2 | Same result as TB-09 in one pass, with a three-value reduction. Helpers copied from PyTorch. |
| [TB-12](source_triton/TB-12_kl_div/UPSTREAM.md) | kl_div | L2 | KL divergence, one loss per row. |
| [TB-13](source_triton/TB-13_cross_entropy/UPSTREAM.md) | cross_entropy | L2 | Loss per row plus the gradient, which overwrites the input. Optional features removed. |
| [TB-14](source_triton/TB-14_embedding/UPSTREAM.md) | embedding | L2 | Table lookup by index, so rows of the table have to reach the program that needs them. |
| [TB-15](source_triton/TB-15_moe_fused_mul_sum/UPSTREAM.md) | moe_fused_mul_sum | L2 | Weighted sum of the top-k expert outputs, with an optional expert map. |
| [TB-16](source_triton/TB-16_jagged_sum/UPSTREAM.md) | jagged_sum | L2 | Sum over sequences of different lengths, so the work per program is uneven. |
| [TB-17](source_triton/TB-17_jagged_mean/UPSTREAM.md) | jagged_mean | L2 | TB-16 divided by each sequence's length. |
| [TB-18](source_triton/TB-18_softmax/UPSTREAM.md) | softmax | L3 | Max and sum along the row, then the result goes back to every block of the row. |
| [TB-19](source_triton/TB-19_jagged_softmax/UPSTREAM.md) | jagged_softmax | L3 | TB-18 over sequences of different lengths. |
| [TB-20](source_triton/TB-20_gather_gemv/UPSTREAM.md) | gather_gemv | L3 | Picks 2 of 8 matrices by index, then matrix-vector product. |
| [TB-21](source_triton/TB-21_gemm/UPSTREAM.md) | gemm | L3 | Matrix multiply, C = A B. |
| [TB-22](source_triton/TB-22_bf16xint16_gemm/UPSTREAM.md) | bf16xint16_gemm | L3 | TB-21 with int16 weights. The float side is fp32 here (the CPU interpreter cannot do bf16). |
| [TB-23](source_triton/TB-23_int4_gemm/UPSTREAM.md) | int4_gemm | L3 | TB-21 with weights packed two to a byte, with a scale per group. |
| [TB-24](source_triton/TB-24_flash_attention/UPSTREAM.md) | flash_attention | L3 | Multi-head attention with an optional causal mask. Same online softmax as TP-09. |
| [TB-25](source_triton/TB-25_grouped_gemm/UPSTREAM.md) | grouped_gemm | L4 | Several multiplies of different sizes shared round-robin by a fixed number of programs. |

"Added" means the Triton side is done: kernel, reference, tests and case data. Status of the CSL side is in `ops.yaml`.
All kernels are forward pass only; TB-13 also writes the gradient, as upstream does. Each `UPSTREAM.md` gives the source file and every change made to it.

## Later

| Op | What is missing |
|---|---|
| gdpa | Attention with a general pooling function. Its Triton kernels are in the folder, but have not been run yet. |
| fused_linear_jsd | Linear layer plus JSD loss. The kernel is in Liger-Kernel and currently fails in the CPU interpreter (`bitwise_and`). The linear half is a PyTorch matmul. |
| fused_linear_cross_entropy | Linear layer plus cross entropy. Only the loss is a Triton kernel (close to TB-13); the linear half is a PyTorch matmul that would have to be written. |
| mamba2_chunk_scan | Kernel is in the `mamba_ssm` package, which would be a new upstream. |
| mamba2_chunk_state | Same as `mamba2_chunk_scan`. |
| gdn_fwd_h | Kernel is in the `fla` (flash-linear-attention) package, also a new upstream. |

## Left out

**Another version of attention (covered by TB-24): 10**

| Op | What it is |
|---|---|
| blackwell_attentions | Attention tuned for Blackwell GPUs |
| blackwell_attentions_mxfp8 | The same with MXFP8 values |
| custom_shape_attentions | Attention on a list of custom shapes; kernels come from other packages |
| decoding_attention | Attention with decoding shapes (short query, long key/value) |
| flex_attention | Attention with user-defined score and mask functions |
| fp8_attention | The kernel of TB-24 with FP8 values |
| hstu_cross_attention_bwd | Backward pass of cross attention, comparing Blackwell-specific variants |
| ragged_attention | Attention over sequences of different lengths |
| template_attention | Attention kernel in the style PyTorch's compiler generates |
| tlx_flash_attention_varlen | Variable-length attention from Meta's Triton fork (TLX) |

**Another version of matrix multiply (covered by TB-21 to TB-23, TB-25): 9**

| Op | What it is |
|---|---|
| addmm | Matrix multiply plus add; the kernel is in the `generative_recommenders` package |
| fp8_gemm | FP8 values |
| fp8_gemm_blockwise | FP8 values, one scale per block |
| fp8_gemm_rowwise | FP8 values, one scale per row |
| fp8_gemm_rowwise_grouped | Grouped version of `fp8_gemm_rowwise` |
| fp8_fused_quant_gemm_rowwise | FP8 quantization fused with the multiply; kernels are in external or Meta-internal packages |
| mxfp4_gemm | MXFP4 values; the kernel is in Meta's Triton fork (TLX) |
| nvfp4_gemm | NVFP4 values, a Blackwell-only format |
| mixed_gemm | int2 weights. The multiply is CUDA; Triton only packs and unpacks the weights |

**No Triton kernel to translate: 7**

| Op | What it is |
|---|---|
| fp32_to_mx4 | Number-format conversion; the kernel is in `fbgemm_gpu` |
| mx4_to_fp32 | The reverse conversion; the kernel is in `fbgemm_gpu` |
| inductor_fused_linear_gelu | PyTorch code whose kernel is generated by `torch.compile` |
| inductor_residual_rmsnorm | Same |
| inductor_softmax_fused | Same |
| jagged_layer_norm | PyTorch and `torch.compile` versions only |
| launch_latency | Times how long launching an (almost) empty kernel takes; there is no computation |

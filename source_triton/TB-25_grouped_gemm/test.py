"""TB-25 several matrix multiplications in one launch: run the Triton kernel on every case and write data/<case>/.

Runs in the Triton CPU interpreter by default; set TRITON_INTERPRET=0 on a GPU node.
Usage: python test.py
"""
import os
import sys

os.environ.setdefault("TRITON_INTERPRET", "1")  # must be set before triton is imported
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))

import numpy as np
import torch
import triton
import triton.language as tl

from harness import run_cases
from kernel import grouped_matmul_kernel
from reference import reference

DEVICE = "cpu" if os.environ["TRITON_INTERPRET"] == "1" else "cuda"


def dev(a):  # copy: some kernels write into their inputs
    return torch.tensor(a, device=DEVICE)


def out(*shape):  # NaN-filled, so an element the kernel never writes fails the check
    return torch.full(shape, float("nan"), dtype=torch.float32, device=DEVICE)


# name -> kernel params. shapes = [M, N, K] of each problem: C[M, N] = A[M, K] @ B[K, N].
# No masks: every M, N, K must be a multiple of its block size.
B16 = {"BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 16, "BLOCK_SIZE_K": 16}
CASES = {
    "default": {"shapes": [[32, 16, 32], [16, 32, 16], [48, 16, 16]], "NUM_SMS": 4, **B16},
    "equal":   {"shapes": [[32, 32, 16]] * 4, "NUM_SMS": 4, **B16},              # four identical problems
    "skewed":  {"shapes": [[64, 32, 48], [16, 16, 16]], "NUM_SMS": 3, **B16},    # one large, one small
    "single":  {"shapes": [[32, 32, 32]], "NUM_SMS": 2, **B16},                  # plain GEMM
}


def make_inputs(rng, shapes, **_):
    inputs = {}
    for i, (M, N, K) in enumerate(shapes):
        inputs[f"a{i}"] = rng.standard_normal((M, K)).astype(np.float32)
        inputs[f"b{i}"] = rng.standard_normal((K, N)).astype(np.float32)
    return inputs


def launch(inputs, shapes, NUM_SMS, BLOCK_SIZE_M, BLOCK_SIZE_N, BLOCK_SIZE_K):
    a, b = ([dev(inputs[f"{s}{i}"]) for i in range(len(shapes))] for s in "ab")
    c = [out(M, N) for M, N, _ in shapes]
    ptrs = [torch.tensor([t.data_ptr() for t in g], dtype=torch.int64, device=DEVICE) for g in (a, b, c)]
    sizes = torch.tensor(shapes, dtype=torch.int32, device=DEVICE)
    lds = torch.tensor([[K, N, N] for _, N, K in shapes], dtype=torch.int32, device=DEVICE)
    grouped_matmul_kernel[(NUM_SMS,)](
        *ptrs, sizes, lds, len(shapes), tl.float32, NUM_SMS, BLOCK_SIZE_M, BLOCK_SIZE_N, BLOCK_SIZE_K
    )
    return {f"c{i}": t.cpu().numpy() for i, t in enumerate(c)}


if __name__ == "__main__":
    run_cases(HERE, CASES, make_inputs, reference, launch, atol=1e-4, rtol=1e-5)

"""TB-22 float x int16 matrix multiplication: run the Triton kernel on every case and write data/<case>/.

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

from harness import run_cases
from kernel import bf16xint16_matmul_kernel
from reference import reference

DEVICE = "cpu" if os.environ["TRITON_INTERPRET"] == "1" else "cuda"


def dev(a):  # copy: some kernels write into their inputs
    return torch.tensor(a, device=DEVICE)


def out(*shape):  # NaN-filled, so an element the kernel never writes fails the check
    return torch.full(shape, float("nan"), dtype=torch.float32, device=DEVICE)


# name -> kernel params. C[M, N] = A[M, K] @ W[K, N], W is int16.
CASES = {
    "default": {"M": 40, "N": 48, "K": 64, "BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 16, "BLOCK_SIZE_K": 16, "GROUP_SIZE_M": 1},  # M ragged
    "exact":   {"M": 32, "N": 32, "K": 32, "BLOCK_SIZE_M": 8, "BLOCK_SIZE_N": 8, "BLOCK_SIZE_K": 8, "GROUP_SIZE_M": 1},
    "ragged":  {"M": 13, "N": 21, "K": 37, "BLOCK_SIZE_M": 8, "BLOCK_SIZE_N": 8, "BLOCK_SIZE_K": 16, "GROUP_SIZE_M": 1},  # all three ragged
    "onetile": {"M": 10, "N": 12, "K": 50, "BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 16, "BLOCK_SIZE_K": 16, "GROUP_SIZE_M": 1},
}


def make_inputs(rng, M, N, K, **_):
    return {
        "a": rng.standard_normal((M, K)).astype(np.float32),
        "w": rng.integers(-(2**15), 2**15, (K, N)).astype(np.int16),  # full int16 range, as upstream
    }


def launch(inputs, M, N, K, BLOCK_SIZE_M, BLOCK_SIZE_N, BLOCK_SIZE_K, GROUP_SIZE_M):
    c = out(M, N)
    bf16xint16_matmul_kernel[(triton.cdiv(M, BLOCK_SIZE_M) * triton.cdiv(N, BLOCK_SIZE_N),)](
        dev(inputs["a"]), dev(inputs["w"]), c, M, N, K, K, 1, N, 1, N, 1,
        BLOCK_SIZE_M, BLOCK_SIZE_N, BLOCK_SIZE_K, GROUP_SIZE_M,
    )
    return {"c": c.cpu().numpy()}


if __name__ == "__main__":
    run_cases(HERE, CASES, make_inputs, reference, launch, atol=1.0, rtol=1e-5)

"""TB-23 float x packed int4 matrix multiplication: run the Triton kernel on every case and write data/<case>/.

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
from kernel import matmul_kernel
from reference import reference

DEVICE = "cpu" if os.environ["TRITON_INTERPRET"] == "1" else "cuda"


def dev(a):  # copy: some kernels write into their inputs
    return torch.tensor(a, device=DEVICE)


def out(*shape):  # NaN-filled, so an element the kernel never writes fails the check
    return torch.full(shape, float("nan"), dtype=torch.float32, device=DEVICE)


# name -> kernel params. C[M, N] = A[M, K] @ W[K, N], W is int4, two values per byte along K.
# K must be a multiple of BLOCK_SIZE_K.
CASES = {
    "default": {"M": 40, "N": 48, "K": 64, "BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 16, "BLOCK_SIZE_K": 16, "GROUP_SIZE_M": 1},  # M ragged
    "exact":   {"M": 32, "N": 32, "K": 32, "BLOCK_SIZE_M": 8, "BLOCK_SIZE_N": 8, "BLOCK_SIZE_K": 8, "GROUP_SIZE_M": 1},
    "ragged":  {"M": 13, "N": 21, "K": 48, "BLOCK_SIZE_M": 8, "BLOCK_SIZE_N": 8, "BLOCK_SIZE_K": 16, "GROUP_SIZE_M": 1},  # M and N ragged
    "onetile": {"M": 10, "N": 12, "K": 64, "BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 16, "BLOCK_SIZE_K": 32, "GROUP_SIZE_M": 1},
}


def make_inputs(rng, M, N, K, **_):
    w = rng.integers(-8, 8, (K, N))  # int4 weights
    packed = (w[0::2] & 15) | ((w[1::2] & 15) << 4)
    return {
        "a": rng.standard_normal((M, K)).astype(np.float32),
        "w_packed": packed.astype(np.uint8).view(np.int8),
    }


def launch(inputs, M, N, K, BLOCK_SIZE_M, BLOCK_SIZE_N, BLOCK_SIZE_K, GROUP_SIZE_M):
    c = out(M, N)
    matmul_kernel[(triton.cdiv(M, BLOCK_SIZE_M) * triton.cdiv(N, BLOCK_SIZE_N),)](
        dev(inputs["a"]), dev(inputs["w_packed"]), c, M, N, K, K, 1, N, 1, N, 1,
        BLOCK_SIZE_M, BLOCK_SIZE_N, BLOCK_SIZE_K, GROUP_SIZE_M,
    )
    return {"c": c.cpu().numpy()}


if __name__ == "__main__":
    run_cases(HERE, CASES, make_inputs, reference, launch, atol=1e-3, rtol=1e-5)

"""TB-14 embedding lookup: run the Triton kernel on every case and write data/<case>/.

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
from kernel import embedding_forward_kernel
from reference import reference

DEVICE = "cpu" if os.environ["TRITON_INTERPRET"] == "1" else "cuda"


def dev(a):  # copy: some kernels write into their inputs
    return torch.tensor(a, device=DEVICE)


def out(*shape):  # NaN-filled, so an element the kernel never writes fails the check
    return torch.full(shape, float("nan"), dtype=torch.float32, device=DEVICE)


# name -> kernel params. V = vocabulary size, D = embedding size, N = number of lookups.
CASES = {
    "default": {"V": 128, "D": 32, "N": 64, "BLOCK_SIZE_M": 32, "BLOCK_SIZE_N": 32},
    "ragged":  {"V": 100, "D": 20, "N": 37, "BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 16},  # both axes ragged
    "small_v": {"V": 4,   "D": 16, "N": 50, "BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 8},   # many lookups of the same rows
    "one":     {"V": 64,  "D": 16, "N": 1,  "BLOCK_SIZE_M": 8,  "BLOCK_SIZE_N": 16},
}


def make_inputs(rng, V, D, N, **_):
    return {
        "table": rng.standard_normal((V, D)).astype(np.float32),
        "indices": rng.integers(0, V, N).astype(np.int32),
    }


def launch(inputs, V, D, N, BLOCK_SIZE_M, BLOCK_SIZE_N):
    z = out(N, D)
    embedding_forward_kernel[(triton.cdiv(N, BLOCK_SIZE_M), triton.cdiv(D, BLOCK_SIZE_N))](
        dev(inputs["table"]), dev(inputs["indices"]), z, N, D, BLOCK_SIZE_M, BLOCK_SIZE_N
    )
    return {"z": z.cpu().numpy()}


if __name__ == "__main__":
    run_cases(HERE, CASES, make_inputs, reference, launch, atol=0, rtol=0)

"""TB-08 sum to a scalar: run the Triton kernel on every case and write data/<case>/.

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
from kernel import triton_sum_kernel_scalar_result
from reference import reference

DEVICE = "cpu" if os.environ["TRITON_INTERPRET"] == "1" else "cuda"


def dev(a):  # copy: some kernels write into their inputs
    return torch.tensor(a, device=DEVICE)


def out(*shape):  # NaN-filled, so an element the kernel never writes fails the check
    return torch.full(shape, float("nan"), dtype=torch.float32, device=DEVICE)


# name -> kernel params. Each program sums one block, then atomically adds it to the result.
CASES = {
    "default": {"M": 2048, "BLOCK_SIZE_M": 256},  # 8 partial sums
    "ragged":  {"M": 201,  "BLOCK_SIZE_M": 16},   # 13 partial sums, last block has 9 of 16
    "single":  {"M": 200,  "BLOCK_SIZE_M": 256},  # one block: no cross-program sum
    "tiny":    {"M": 5,    "BLOCK_SIZE_M": 8}
}


def make_inputs(rng, M, **_):
    return {"x": rng.standard_normal(M).astype(np.float32)}


def launch(inputs, M, BLOCK_SIZE_M):
    z = torch.zeros(1, dtype=torch.float32, device=DEVICE)  # every program adds into this
    triton_sum_kernel_scalar_result[(triton.cdiv(M, BLOCK_SIZE_M),)](dev(inputs["x"]), z, M, BLOCK_SIZE_M)
    return {"z": z.cpu().numpy()}


if __name__ == "__main__":
    run_cases(HERE, CASES, make_inputs, reference, launch, atol=1e-4, rtol=1e-5)

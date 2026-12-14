"""TB-01 vector add: run the Triton kernel on every case and write data/<case>/.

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
from kernel import triton_add_kernel
from reference import reference

DEVICE = "cpu" if os.environ["TRITON_INTERPRET"] == "1" else "cuda"


def dev(a):  # copy: some kernels write into their inputs
    return torch.tensor(a, device=DEVICE)


def out(*shape):  # NaN-filled, so an element the kernel never writes fails the check
    return torch.full(shape, float("nan"), dtype=torch.float32, device=DEVICE)


# name -> kernel params. BLOCK_SIZE must be a power of 2 (tl.arange).
CASES = {
    "default": {"N": 2500, "BLOCK_SIZE": 1024},  # upstream block size, last block ragged
    "exact":   {"N": 512,  "BLOCK_SIZE": 64},    # divides evenly: 8 blocks
    "ragged":  {"N": 201,  "BLOCK_SIZE": 16},    # last block has 9 of 16
    "tiny":    {"N": 5,    "BLOCK_SIZE": 8},     # N < BLOCK_SIZE
}


def make_inputs(rng, N, **_):
    return {"x": rng.random(N, dtype=np.float32), "y": rng.random(N, dtype=np.float32)}


def launch(inputs, N, BLOCK_SIZE):
    z = out(N)
    triton_add_kernel[(triton.cdiv(N, BLOCK_SIZE),)](dev(inputs["x"]), dev(inputs["y"]), z, N, BLOCK_SIZE)
    return {"z": z.cpu().numpy()}


if __name__ == "__main__":
    run_cases(HERE, CASES, make_inputs, reference, launch, atol=1e-6, rtol=0)

"""TB-18 softmax over rows: run the Triton kernel on every case and write data/<case>/.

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
from kernel import softmax_kernel_multirow
from reference import reference

DEVICE = "cpu" if os.environ["TRITON_INTERPRET"] == "1" else "cuda"


def dev(a):  # copy: some kernels write into their inputs
    return torch.tensor(a, device=DEVICE)


def out(*shape):  # NaN-filled, so an element the kernel never writes fails the check
    return torch.full(shape, float("nan"), dtype=torch.float32, device=DEVICE)


# name -> kernel params. A whole row must fit in BLOCK_SIZE. `scale` only scales the random inputs.
CASES = {
    "default": {"M": 16, "N": 100, "scale": 1.0,  "BLOCK_SIZE": 128, "ROWS_PER_PROGRAM": 4},
    "onerow":  {"M": 4,  "N": 500, "scale": 1.0,  "BLOCK_SIZE": 512, "ROWS_PER_PROGRAM": 1},  # long rows
    "ragged":  {"M": 7,  "N": 33,  "scale": 1.0,  "BLOCK_SIZE": 64,  "ROWS_PER_PROGRAM": 4},  # last program has 3 of 4 rows
    "exact":   {"M": 8,  "N": 64,  "scale": 1.0,  "BLOCK_SIZE": 64,  "ROWS_PER_PROGRAM": 2},
    "stable":  {"M": 8,  "N": 96,  "scale": 50.0, "BLOCK_SIZE": 128, "ROWS_PER_PROGRAM": 2},  # exp overflows without the max trick
}


def make_inputs(rng, M, N, scale, **_):
    return {"x": (scale * rng.standard_normal((M, N))).astype(np.float32)}


def launch(inputs, M, N, BLOCK_SIZE, ROWS_PER_PROGRAM, **_):
    y = out(M, N)
    softmax_kernel_multirow[(triton.cdiv(M, ROWS_PER_PROGRAM),)](
        y, dev(inputs["x"]), N, N, N, M, BLOCK_SIZE, ROWS_PER_PROGRAM
    )
    return {"y": y.cpu().numpy()}


if __name__ == "__main__":
    run_cases(HERE, CASES, make_inputs, reference, launch, atol=1e-6, rtol=1e-5)

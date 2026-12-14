"""TB-03 dropout with a given mask: run the Triton kernel on every case and write data/<case>/.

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
from kernel import _triton_dropout
from reference import reference

DEVICE = "cpu" if os.environ["TRITON_INTERPRET"] == "1" else "cuda"


def dev(a):  # copy: some kernels write into their inputs
    return torch.tensor(a, device=DEVICE)


def out(*shape):  # NaN-filled, so an element the kernel never writes fails the check
    return torch.full(shape, float("nan"), dtype=torch.float32, device=DEVICE)


# name -> kernel params. p = probability that an element is dropped.
CASES = {
    "default": {"N": 2048, "p": 0.25, "BLOCK_SIZE": 1024},  # upstream p and block size
    "ragged":  {"N": 201,  "p": 0.25, "BLOCK_SIZE": 16},
    "half":    {"N": 256,  "p": 0.5,  "BLOCK_SIZE": 32},
    "keepall": {"N": 100,  "p": 0.0,  "BLOCK_SIZE": 32},    # p = 0: output equals input
}


def make_inputs(rng, N, p, **_):
    return {
        "x": rng.standard_normal(N).astype(np.float32),
        "x_keep": (rng.random(N) >= p).astype(np.int32),
    }


def launch(inputs, N, p, BLOCK_SIZE):
    z = out(N)
    _triton_dropout[(triton.cdiv(N, BLOCK_SIZE),)](dev(inputs["x"]), dev(inputs["x_keep"]), z, N, p, BLOCK_SIZE)
    return {"z": z.cpu().numpy()}


if __name__ == "__main__":
    run_cases(HERE, CASES, make_inputs, reference, launch, atol=1e-6, rtol=1e-6, ref_params=("p",))

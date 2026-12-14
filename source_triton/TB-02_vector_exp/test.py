"""TB-02 vector exp: run the Triton kernel on every case and write data/<case>/.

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
from kernel import triton_exp_kernel
from reference import reference

DEVICE = "cpu" if os.environ["TRITON_INTERPRET"] == "1" else "cuda"


def dev(a):  # copy: some kernels write into their inputs
    return torch.tensor(a, device=DEVICE)


def out(*shape):  # NaN-filled, so an element the kernel never writes fails the check
    return torch.full(shape, float("nan"), dtype=torch.float32, device=DEVICE)


# name -> kernel params. `scale` only scales the random inputs.
CASES = {
    "default": {"N": 2500, "BLOCK_SIZE": 1024, "scale": 1.0},  # upstream block size, last block ragged
    "exact":   {"N": 512,  "BLOCK_SIZE": 64,   "scale": 1.0},
    "ragged":  {"N": 201,  "BLOCK_SIZE": 16,   "scale": 1.0},
    "wide":    {"N": 256,  "BLOCK_SIZE": 32,   "scale": 20.0},  # exp from ~1e-26 to ~1e26
}


def make_inputs(rng, N, scale, **_):
    return {"x": (scale * np.clip(rng.standard_normal(N), -3, 3)).astype(np.float32)}


def launch(inputs, N, BLOCK_SIZE, **_):
    z = out(N)
    triton_exp_kernel[(triton.cdiv(N, BLOCK_SIZE),)](dev(inputs["x"]), z, N, BLOCK_SIZE)
    return {"z": z.cpu().numpy()}


if __name__ == "__main__":
    run_cases(HERE, CASES, make_inputs, reference, launch, atol=0, rtol=1e-5)

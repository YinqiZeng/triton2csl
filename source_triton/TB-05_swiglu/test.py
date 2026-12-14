"""TB-05 SwiGLU activation: run the Triton kernel on every case and write data/<case>/.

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
from kernel import _swiglu_forward_kernel
from reference import reference

DEVICE = "cpu" if os.environ["TRITON_INTERPRET"] == "1" else "cuda"


def dev(a):  # copy: some kernels write into their inputs
    return torch.tensor(a, device=DEVICE)


def out(*shape):  # NaN-filled, so an element the kernel never writes fails the check
    return torch.full(shape, float("nan"), dtype=torch.float32, device=DEVICE)


# name -> kernel params. One program per row; BLOCK_SIZE is N rounded up to a power of 2.
CASES = {
    "default": {"M": 8,  "N": 100, "gate_multiplier": 1.0, "BLOCK_SIZE": 128},  # row padded from 100 to 128
    "exact":   {"M": 4,  "N": 64,  "gate_multiplier": 1.0, "BLOCK_SIZE": 64},
    "scaled":  {"M": 4,  "N": 50,  "gate_multiplier": 0.5, "BLOCK_SIZE": 64},
    "tall":    {"M": 32, "N": 16,  "gate_multiplier": 1.0, "BLOCK_SIZE": 16},
}


def make_inputs(rng, M, N, **_):
    return {n: rng.standard_normal((M, N)).astype(np.float32) for n in ("a", "b")}


def launch(inputs, M, N, gate_multiplier, BLOCK_SIZE):
    c = out(M, N)
    _swiglu_forward_kernel[(M,)](
        dev(inputs["a"]), dev(inputs["b"]), c, N, gate_multiplier, n_cols=N, BLOCK_SIZE=BLOCK_SIZE
    )
    return {"c": c.cpu().numpy()}


if __name__ == "__main__":
    run_cases(HERE, CASES, make_inputs, reference, launch, atol=1e-5, rtol=1e-5, ref_params=("gate_multiplier",))

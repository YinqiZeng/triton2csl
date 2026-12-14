"""TB-20 gather then matrix-vector product: run the Triton kernel on every case and write data/<case>/.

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
from kernel import triton_red_fused_mv_0
from reference import reference

DEVICE = "cpu" if os.environ["TRITON_INTERPRET"] == "1" else "cuda"


def dev(a):  # copy: some kernels write into their inputs
    return torch.tensor(a, device=DEVICE)


def out(*shape):  # NaN-filled, so an element the kernel never writes fails the check
    return torch.full(shape, float("nan"), dtype=torch.float32, device=DEVICE)


# name -> kernel params. No masks: S must be a multiple of RBLOCK, 2 * S a multiple of XBLOCK.
CASES = {
    "default": {"S": 64, "idx": [3, 6],  "XBLOCK": 8,  "RBLOCK": 16},
    "oneblk":  {"S": 64, "idx": [0, 7],  "XBLOCK": 16, "RBLOCK": 64},  # one step over the columns
    "same":    {"S": 32, "idx": [5, 5],  "XBLOCK": 8,  "RBLOCK": 8},   # the same matrix twice
    "neg":     {"S": 32, "idx": [-1, 2], "XBLOCK": 1,  "RBLOCK": 8},   # negative index; one row per program
}


def make_inputs(rng, S, idx, **_):
    return {
        "w": rng.integers(-128, 128, (8, S, S)).astype(np.int8),
        "idx": np.array(idx, dtype=np.int32),
        "x": rng.standard_normal(S).astype(np.float32),
    }


def launch(inputs, S, idx, XBLOCK, RBLOCK):
    z = out(2, S)
    triton_red_fused_mv_0[(triton.cdiv(2 * S, XBLOCK),)](
        dev(inputs["idx"]), dev(inputs["w"]), dev(inputs["x"]), z, 2 * S, S, XBLOCK, RBLOCK
    )
    return {"z": z.cpu().numpy()}


if __name__ == "__main__":
    run_cases(HERE, CASES, make_inputs, reference, launch, atol=1e-3, rtol=1e-5)

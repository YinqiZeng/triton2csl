"""TB-11 layer norm with Welford variance: run the Triton kernel on every case and write data/<case>/.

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
from kernel import triton_red_fused_native_layer_norm_0
from reference import reference

DEVICE = "cpu" if os.environ["TRITON_INTERPRET"] == "1" else "cuda"


def dev(a):  # copy: some kernels write into their inputs
    return torch.tensor(a, device=DEVICE)


def out(*shape):  # NaN-filled, so an element the kernel never writes fails the check
    return torch.full(shape, float("nan"), dtype=torch.float32, device=DEVICE)


# name -> kernel params. S rows of length D. S must be a multiple of XBLOCK (rows are not masked).
CASES = {
    "default": {"S": 8, "D": 200, "XBLOCK": 1, "RBLOCK": 256},
    "blocks":  {"S": 8, "D": 200, "XBLOCK": 1, "RBLOCK": 32},   # 7 chunks per row, last one 8 of 32
    "multi":   {"S": 8, "D": 128, "XBLOCK": 4, "RBLOCK": 32},   # 4 rows per program
    "onerow":  {"S": 1, "D": 500, "XBLOCK": 1, "RBLOCK": 64},
}


def make_inputs(rng, S, D, **_):
    return {
        "x": rng.random((S, D), dtype=np.float32),
        "w": rng.random(D, dtype=np.float32),
        "b": rng.random(D, dtype=np.float32),
    }


def launch(inputs, S, D, XBLOCK, RBLOCK):
    y, mean, rstd = out(S, D), out(S), out(S)
    triton_red_fused_native_layer_norm_0[(triton.cdiv(S, XBLOCK),)](
        rstd, dev(inputs["x"]), dev(inputs["w"]), dev(inputs["b"]), mean, y, S, D, XBLOCK, RBLOCK
    )
    return {"y": y.cpu().numpy(), "mean": mean.cpu().numpy(), "rstd": rstd.cpu().numpy()}


if __name__ == "__main__":
    run_cases(HERE, CASES, make_inputs, reference, launch, atol=1e-5, rtol=1e-5)

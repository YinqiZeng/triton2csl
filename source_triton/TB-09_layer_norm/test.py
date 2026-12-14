"""TB-09 layer norm: run the Triton kernel on every case and write data/<case>/.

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
from kernel import _layer_norm_fwd_fused
from reference import reference

DEVICE = "cpu" if os.environ["TRITON_INTERPRET"] == "1" else "cuda"


def dev(a):  # copy: some kernels write into their inputs
    return torch.tensor(a, device=DEVICE)


def out(*shape):  # NaN-filled, so an element the kernel never writes fails the check
    return torch.full(shape, float("nan"), dtype=torch.float32, device=DEVICE)


# name -> kernel params. One program per row, looping over N in chunks of BLOCK_SIZE.
CASES = {
    "default": {"M": 8,  "N": 200, "eps": 1e-5, "BLOCK_SIZE": 256},
    "blocks":  {"M": 8,  "N": 200, "eps": 1e-5, "BLOCK_SIZE": 32},   # 7 blocks per row, last one 8 of 32
    "exact":   {"M": 4,  "N": 128, "eps": 1e-5, "BLOCK_SIZE": 32},
    "onerow":  {"M": 1,  "N": 500, "eps": 1e-5, "BLOCK_SIZE": 64},
}


def make_inputs(rng, M, N, **_):
    return {  # same distributions as upstream
        "x": (-2.3 + 0.5 * rng.standard_normal((M, N))).astype(np.float32),
        "w": rng.random(N, dtype=np.float32),
        "b": rng.random(N, dtype=np.float32),
    }


def launch(inputs, M, N, eps, BLOCK_SIZE):
    y, mean, rstd = out(M, N), out(M), out(M)
    _layer_norm_fwd_fused[(M,)](
        dev(inputs["x"]), y, dev(inputs["w"]), dev(inputs["b"]), mean, rstd, N, N, eps, BLOCK_SIZE
    )
    return {"y": y.cpu().numpy(), "mean": mean.cpu().numpy(), "rstd": rstd.cpu().numpy()}


if __name__ == "__main__":
    run_cases(HERE, CASES, make_inputs, reference, launch, atol=1e-5, rtol=1e-5, ref_params=("eps",))

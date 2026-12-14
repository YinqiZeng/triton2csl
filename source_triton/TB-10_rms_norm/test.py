"""TB-10 RMS norm: run the Triton kernel on every case and write data/<case>/.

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
from kernel import _rms_rows
from reference import reference

DEVICE = "cpu" if os.environ["TRITON_INTERPRET"] == "1" else "cuda"


def dev(a):  # copy: some kernels write into their inputs
    return torch.tensor(a, device=DEVICE)


def out(*shape):  # NaN-filled, so an element the kernel never writes fails the check
    return torch.full(shape, float("nan"), dtype=torch.float32, device=DEVICE)


# name -> kernel params. BM rows per program; BN is N rounded up to a power of 2.
CASES = {
    "default": {"M": 16, "N": 200, "eps": 1e-6, "BM": 8, "BN": 256},
    "ragged":  {"M": 7,  "N": 100, "eps": 1e-6, "BM": 4, "BN": 128},  # last program has 3 of 4 rows
    "exact":   {"M": 8,  "N": 64,  "eps": 1e-6, "BM": 2, "BN": 64},
    "onerow":  {"M": 1,  "N": 500, "eps": 1e-6, "BM": 1, "BN": 512},
}


def make_inputs(rng, M, N, **_):
    return {"x": rng.standard_normal((M, N)).astype(np.float32), "w": rng.random(N, dtype=np.float32)}


def launch(inputs, M, N, eps, BM, BN):
    y, r = out(M, N), out(M)
    _rms_rows[(triton.cdiv(M, BM),)](dev(inputs["x"]), dev(inputs["w"]), y, r, M, N, eps, BM, BN)
    return {"y": y.cpu().numpy(), "r": r.cpu().numpy()}


if __name__ == "__main__":
    run_cases(HERE, CASES, make_inputs, reference, launch, atol=1e-5, rtol=1e-5, ref_params=("eps",))

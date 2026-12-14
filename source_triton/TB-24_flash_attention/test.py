"""TB-24 flash attention: run the Triton kernel on every case and write data/<case>/.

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
from kernel import _attn_fwd
from reference import reference

DEVICE = "cpu" if os.environ["TRITON_INTERPRET"] == "1" else "cuda"


def dev(a):  # copy: some kernels write into their inputs
    return torch.tensor(a, device=DEVICE)


def out(*shape):  # NaN-filled, so an element the kernel never writes fails the check
    return torch.full(shape, float("nan"), dtype=torch.float32, device=DEVICE)


# name -> kernel params. Z = batch, H = heads. BLOCK_M queries per program, BLOCK_N keys per step.
# N_CTX must be a multiple of BLOCK_M and BLOCK_N; BLOCK_N <= HEAD_DIM.
CASES = {
    "default": {"Z": 1, "H": 2, "N_CTX": 64, "HEAD_DIM": 16, "causal": False, "BLOCK_M": 16, "BLOCK_N": 16},
    "causal":  {"Z": 1, "H": 2, "N_CTX": 64, "HEAD_DIM": 16, "causal": True,  "BLOCK_M": 16, "BLOCK_N": 16},
    "smalln":  {"Z": 1, "H": 1, "N_CTX": 64, "HEAD_DIM": 32, "causal": False, "BLOCK_M": 32, "BLOCK_N": 8},   # BLOCK_M != BLOCK_N
    "batch":   {"Z": 2, "H": 2, "N_CTX": 32, "HEAD_DIM": 16, "causal": True,  "BLOCK_M": 16, "BLOCK_N": 8},
    "oneblk":  {"Z": 1, "H": 1, "N_CTX": 16, "HEAD_DIM": 16, "causal": False, "BLOCK_M": 16, "BLOCK_N": 16},  # one program, one step
}


def make_inputs(rng, Z, H, N_CTX, HEAD_DIM, **_):
    return {n: rng.standard_normal((Z, H, N_CTX, HEAD_DIM)).astype(np.float32) for n in ("q", "k", "v")}


def launch(inputs, Z, H, N_CTX, HEAD_DIM, causal, BLOCK_M, BLOCK_N):
    o = out(Z, H, N_CTX, HEAD_DIM)
    _attn_fwd[(triton.cdiv(N_CTX, BLOCK_M), Z * H)](
        dev(inputs["q"]), dev(inputs["k"]), dev(inputs["v"]), HEAD_DIM**-0.5, o, *o.stride(),
        H, N_CTX, BLOCK_M, BLOCK_N, HEAD_DIM, 3 if causal else 1,
    )
    return {"o": o.cpu().numpy()}


if __name__ == "__main__":
    run_cases(HERE, CASES, make_inputs, reference, launch, atol=1e-5, rtol=1e-5, ref_params=("causal",))

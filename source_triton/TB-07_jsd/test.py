"""TB-07 Jensen-Shannon divergence: run the Triton kernel on every case and write data/<case>/.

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
from kernel import _jsd_kernel
from reference import reference

DEVICE = "cpu" if os.environ["TRITON_INTERPRET"] == "1" else "cuda"


def dev(a):  # copy: some kernels write into their inputs
    return torch.tensor(a, device=DEVICE)


def out(*shape):  # NaN-filled, so an element the kernel never writes fails the check
    return torch.full(shape, float("nan"), dtype=torch.float32, device=DEVICE)


# name -> kernel params. One program per row, looping over N in chunks of BLOCK_SIZE.
CASES = {
    "default": {"M": 16, "N": 200, "beta": 0.5, "n_ignore": 0, "BLOCK_SIZE": 256},
    "blocks":  {"M": 8,  "N": 200, "beta": 0.5, "n_ignore": 0, "BLOCK_SIZE": 64},   # several blocks per row, last one ragged
    "fwdkl":   {"M": 4,  "N": 64,  "beta": 0.0, "n_ignore": 0, "BLOCK_SIZE": 64},   # beta = 0: forward KL
    "revkl":   {"M": 4,  "N": 64,  "beta": 1.0, "n_ignore": 0, "BLOCK_SIZE": 64},   # beta = 1: reverse KL
    "ignore":  {"M": 8,  "N": 50,  "beta": 0.5, "n_ignore": 3, "BLOCK_SIZE": 32},   # 3 rows masked out by their label
}


IGNORE_INDEX = -100


def make_inputs(rng, M, N, n_ignore, **_):
    inputs = {}
    for n in ("x", "y"):
        z = rng.standard_normal((M, N))
        inputs[n] = (z - np.log(np.exp(z).sum(axis=1, keepdims=True))).astype(np.float32)
    if n_ignore:
        inputs["labels"] = rng.integers(0, N, M).astype(np.int32)
        inputs["labels"][rng.choice(M, n_ignore, replace=False)] = IGNORE_INDEX
    return inputs


def launch(inputs, M, N, beta, n_ignore, BLOCK_SIZE):
    has_label = n_ignore > 0
    labels = dev(inputs["labels"]) if has_label else torch.empty(1, dtype=torch.int32, device=DEVICE)
    loss = torch.zeros(M, N, device=DEVICE)  # ignored rows keep this 0
    dx = out(M, N)
    _jsd_kernel[(M,)](
        dev(inputs["x"]), N, dev(inputs["y"]), N, loss, N, dx, N, labels,
        beta, M - n_ignore, IGNORE_INDEX, N, BLOCK_SIZE, has_label,
    )
    return {"loss": loss.cpu().numpy(), "dx": dx.cpu().numpy()}


if __name__ == "__main__":
    run_cases(HERE, CASES, make_inputs, reference, launch, atol=1e-6, rtol=1e-5, ref_params=("beta",))

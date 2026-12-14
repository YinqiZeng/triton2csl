"""TB-13 cross entropy loss and gradient: run the Triton kernel on every case and write data/<case>/.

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
from kernel import liger_cross_entropy_kernel
from reference import reference

DEVICE = "cpu" if os.environ["TRITON_INTERPRET"] == "1" else "cuda"


def dev(a):  # copy: some kernels write into their inputs
    return torch.tensor(a, device=DEVICE)


def out(*shape):  # NaN-filled, so an element the kernel never writes fails the check
    return torch.full(shape, float("nan"), dtype=torch.float32, device=DEVICE)


# name -> kernel params. One program per row, looping over N in chunks of BLOCK_SIZE.
# `scale` only scales the random inputs.
CASES = {
    "default": {"M": 16, "N": 200, "n_ignore": 0, "label_smoothing": 0.0, "scale": 1.0,  "BLOCK_SIZE": 256},
    "blocks":  {"M": 8,  "N": 200, "n_ignore": 0, "label_smoothing": 0.0, "scale": 1.0,  "BLOCK_SIZE": 32},
    "ignore":  {"M": 8,  "N": 100, "n_ignore": 3, "label_smoothing": 0.0, "scale": 1.0,  "BLOCK_SIZE": 32},
    "smooth":  {"M": 8,  "N": 100, "n_ignore": 0, "label_smoothing": 0.1, "scale": 1.0,  "BLOCK_SIZE": 32},
    "stable":  {"M": 8,  "N": 96,  "n_ignore": 0, "label_smoothing": 0.0, "scale": 50.0, "BLOCK_SIZE": 32},  # exp overflows without the max trick
}


IGNORE_INDEX = -100


def make_inputs(rng, M, N, n_ignore, scale, **_):
    target = rng.integers(0, N, M).astype(np.int32)
    target[rng.choice(M, n_ignore, replace=False)] = IGNORE_INDEX
    return {"x": (scale * rng.standard_normal((M, N))).astype(np.float32), "target": target}


def launch(inputs, M, N, n_ignore, label_smoothing, BLOCK_SIZE, **_):
    x = dev(inputs["x"])
    loss = torch.zeros(M, device=DEVICE)  # ignored rows keep this 0
    n_non_ignore = torch.tensor([M - n_ignore], dtype=torch.float32, device=DEVICE)
    liger_cross_entropy_kernel[(M,)](
        x, N, dev(inputs["target"]), 1, loss, 1, N, n_non_ignore, IGNORE_INDEX, label_smoothing, BLOCK_SIZE
    )  # overwrites x with the gradient
    return {"loss": loss.cpu().numpy(), "grad": x.cpu().numpy()}


if __name__ == "__main__":
    run_cases(HERE, CASES, make_inputs, reference, launch, atol=1e-5, rtol=1e-5, ref_params=("label_smoothing",))

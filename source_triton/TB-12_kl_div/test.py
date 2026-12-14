"""TB-12 KL divergence: run the Triton kernel on every case and write data/<case>/.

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
from kernel import _kldiv_kernel_forward
from reference import reference

DEVICE = "cpu" if os.environ["TRITON_INTERPRET"] == "1" else "cuda"


def dev(a):  # copy: some kernels write into their inputs
    return torch.tensor(a, device=DEVICE)


def out(*shape):  # NaN-filled, so an element the kernel never writes fails the check
    return torch.full(shape, float("nan"), dtype=torch.float32, device=DEVICE)


# name -> kernel params. One program per row, looping over N in chunks of BLOCK_SIZE.
CASES = {
    "default": {"M": 16, "N": 200, "log_target": False, "BLOCK_SIZE": 256},
    "blocks":  {"M": 8,  "N": 200, "log_target": False, "BLOCK_SIZE": 32},  # 7 blocks per row, last one ragged
    "logtgt":  {"M": 8,  "N": 128, "log_target": True,  "BLOCK_SIZE": 64},
    "onerow":  {"M": 1,  "N": 500, "log_target": False, "BLOCK_SIZE": 64},
}


def log_softmax(z):
    return z - np.log(np.exp(z).sum(axis=1, keepdims=True))


def make_inputs(rng, M, N, log_target, **_):
    y, gt = (log_softmax(rng.standard_normal((M, N))) for _ in range(2))
    return {"y": y.astype(np.float32), "gt": (gt if log_target else np.exp(gt)).astype(np.float32)}


def launch(inputs, M, N, log_target, BLOCK_SIZE):
    loss = out(M)
    _kldiv_kernel_forward[(M,)](
        dev(inputs["y"]), N, dev(inputs["gt"]), N, loss, 1, N, 1e-10,
        BLOCK_SIZE=BLOCK_SIZE, reduction=1, log_target=log_target,  # 1 = sum over the row
    )
    return {"loss": loss.cpu().numpy()}


if __name__ == "__main__":
    run_cases(HERE, CASES, make_inputs, reference, launch, atol=1e-5, rtol=1e-5, ref_params=("log_target",))

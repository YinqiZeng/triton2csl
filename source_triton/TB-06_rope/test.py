"""TB-06 rotary position embedding: run the Triton kernel on every case and write data/<case>/.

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
from kernel import _triton_rope
from reference import reference

DEVICE = "cpu" if os.environ["TRITON_INTERPRET"] == "1" else "cuda"


def dev(a):  # copy: some kernels write into their inputs
    return torch.tensor(a, device=DEVICE)


def out(*shape):  # NaN-filled, so an element the kernel never writes fails the check
    return torch.full(shape, float("nan"), dtype=torch.float32, device=DEVICE)


# name -> kernel params. One program per token (B * S programs).
CASES = {
    "default": {"B": 1, "S": 16, "n_qh": 8, "n_kh": 2, "hd": 16, "rd": 16},  # 4 q heads per k/v head, as upstream
    "batch":   {"B": 2, "S": 8,  "n_qh": 4, "n_kh": 4, "hd": 16, "rd": 16},
    "ragged":  {"B": 1, "S": 7,  "n_qh": 3, "n_kh": 3, "hd": 12, "rd": 12},  # heads and head dim not powers of 2
    "partial": {"B": 1, "S": 8,  "n_qh": 4, "n_kh": 2, "hd": 16, "rd": 8},   # rotate only the first 8 of 16
}


def make_inputs(rng, B, S, n_qh, n_kh, hd, rd):
    freq = 1.0 / 10000 ** (np.arange(0, rd, 2) / rd)
    angle = np.arange(S)[:, None] * freq[None, :]
    angle = np.concatenate([angle, angle], axis=-1)[None]  # [1, S, rd]
    return {
        "q": rng.standard_normal((B, S, n_qh, hd)).astype(np.float32),
        "k": rng.standard_normal((B, S, n_kh, hd)).astype(np.float32),
        "cos": np.cos(angle).astype(np.float32),
        "sin": np.sin(angle).astype(np.float32),
    }


def launch(inputs, B, S, n_qh, n_kh, hd, rd):
    q, k, cos, sin = (dev(inputs[n]) for n in ("q", "k", "cos", "sin"))
    pad = triton.next_power_of_2
    _triton_rope[(B * S,)](
        q, n_qh * hd, k, n_kh * hd, cos, rd, sin, rd,
        S, B, 1, n_qh, n_kh, hd, pad(n_qh), pad(n_kh), pad(hd), pad(rd), rd,
        BLOCK_SIZE=max(pad(n_qh), pad(n_kh)), BACKWARD_PASS=False,
    )  # writes q and k in place
    return {"q_out": q.cpu().numpy(), "k_out": k.cpu().numpy()}


if __name__ == "__main__":
    run_cases(HERE, CASES, make_inputs, reference, launch, atol=1e-6, rtol=1e-5)

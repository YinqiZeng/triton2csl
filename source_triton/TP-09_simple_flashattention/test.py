"""TP-09 simple flash attention: run the Triton kernel on every case and write data/<case>/.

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
from kernel import flashatt_kernel
from reference import reference

DEVICE = "cpu" if os.environ["TRITON_INTERPRET"] == "1" else "cuda"

# name -> kernel params. B0 is the block size for both queries and keys (as in the puzzle).
# The CSL version uses a cdiv(T, B0) wide (loop iterations) x cdiv(N0, B0) tall (programs) PE grid,
# with one B0 x B0 (queries x keys) tile per PE. `scale` only scales the random inputs.
CASES = {
    "p09":    {"N0": 200, "T": 200, "B0": 64, "scale": 1.0},  # the puzzle: 4x4 PEs, last block 8 of 64
    "p09_b32": {"N0": 200, "T": 200, "B0": 32, "scale": 1.0},  # same problem, 7x7 PEs (B0 sweep)
    "p09_b16": {"N0": 200, "T": 200, "B0": 16, "scale": 1.0},  # same problem, 13x13 PEs (B0 sweep)
    "exact":  {"N0": 64,  "T": 128, "B0": 32, "scale": 1.0},  # divides evenly: 4x2 PEs
    "ragged": {"N0": 50,  "T": 70,  "B0": 16, "scale": 1.0},  # both axes ragged: 5x4 PEs
    "onecol": {"N0": 40,  "T": 10,  "B0": 16, "scale": 1.0},  # T < B0: one PE column, no east chain
    "tiny":   {"N0": 5,   "T": 5,   "B0": 8,  "scale": 1.0},  # one PE, mostly padding
    "stable": {"N0": 48,  "T": 96,  "B0": 16, "scale": 4.0},  # logits up to ~+-150: exp overflows without the max trick
}


def make_inputs(rng, N0, T, scale, **_):
    return {
        "q": (scale * rng.standard_normal(N0)).astype(np.float32),
        "k": (scale * rng.standard_normal(T)).astype(np.float32),
        "v": rng.standard_normal(T).astype(np.float32),
    }


def launch(inputs, N0, T, B0, **_):
    q, k, v = (torch.from_numpy(inputs[n]).to(DEVICE) for n in ("q", "k", "v"))
    z = torch.empty(N0, dtype=torch.float32, device=DEVICE)
    flashatt_kernel[(triton.cdiv(N0, B0),)](q, k, v, z, N0, T, B0)
    return {"z": z.cpu().numpy()}


if __name__ == "__main__":
    run_cases(HERE, CASES, make_inputs, reference, launch, atol=1e-5, rtol=1e-4)

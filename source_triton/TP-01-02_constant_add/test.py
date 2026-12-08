"""TP-01-02 constant add: run the Triton kernel on every case and write data/<case>/.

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
from kernel import add_mask2_kernel
from reference import reference

DEVICE = "cpu" if os.environ["TRITON_INTERPRET"] == "1" else "cuda"

# name -> kernel params. The CSL version uses the same N0/B0 (B0 = elements per PE).
# Triton requires B0 to be a power of 2 (tl.arange).
CASES = {
    "p01":    {"N0": 32,   "B0": 32},   # Puzzle 1: one block, no masking
    "p02":    {"N0": 200,  "B0": 32},   # Puzzle 2: 7 blocks, last one ragged (8 of 32)
    "exact":  {"N0": 200,  "B0": 8},    # divides evenly
    "single": {"N0": 200,  "B0": 256},  # whole vector in one block, 56 slots masked
    "odd":    {"N0": 201,  "B0": 16},   # odd length, last block has 9 of 16
    "tiny":   {"N0": 5,    "B0": 8},    # N0 < B0
    "large":  {"N0": 1000, "B0": 64},   # 16 blocks
}


def make_inputs(rng, N0, **_):
    return {"x": rng.standard_normal(N0).astype(np.float32)}


def launch(inputs, N0, B0):
    x = torch.from_numpy(inputs["x"]).to(DEVICE)
    z = torch.empty_like(x)
    add_mask2_kernel[(triton.cdiv(N0, B0),)](x, z, N0, B0)
    return {"z": z.cpu().numpy()}


if __name__ == "__main__":
    run_cases(HERE, CASES, make_inputs, reference, launch, atol=1e-6, rtol=0)

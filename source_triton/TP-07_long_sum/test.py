"""TP-07 long sum: run the Triton kernel on every case and write data/<case>/.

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
from kernel import sum_kernel
from reference import reference

DEVICE = "cpu" if os.environ["TRITON_INTERPRET"] == "1" else "cuda"

# name -> kernel params. N1 is unused by the kernel (kept to match the puzzle signature).
# The CSL version uses B0 rows per PE row and B1 columns per PE column, so the PE grid is
# cdiv(T, B1) wide (the Triton for loop) by cdiv(N0, B0) tall (the Triton grid).
# Triton requires B0 and B1 to be powers of 2 (tl.arange).
CASES = {
    "p07":    {"N0": 4,  "T": 200,  "B0": 1, "B1": 32},   # the puzzle: 4x7 PEs, last chunk 8 of 32
    "exact":  {"N0": 8,  "T": 256,  "B0": 2, "B1": 64},   # everything divides: 4x4 PEs
    "ragged": {"N0": 7,  "T": 100,  "B0": 4, "B1": 16},   # both axes ragged: 7x2 PEs, last row 3 of 4
    "onecol": {"N0": 6,  "T": 20,   "B0": 2, "B1": 32},   # T < B1: one PE column, no fabric traffic
    "onerow": {"N0": 3,  "T": 300,  "B0": 4, "B1": 32},   # N0 < B0: one PE row, 10-long chain
    "large":  {"N0": 32, "T": 1000, "B0": 8, "B1": 64},   # 16x4 PEs
}


def make_inputs(rng, N0, T, **_):
    return {"x": rng.standard_normal((N0, T)).astype(np.float32)}


def launch(inputs, N0, T, B0, B1):
    x = torch.from_numpy(inputs["x"]).to(DEVICE)
    z = torch.empty(N0, dtype=torch.float32, device=DEVICE)
    sum_kernel[(triton.cdiv(N0, B0),)](x, z, N0, B1, T, B0, B1)
    return {"z": z.cpu().numpy()}


if __name__ == "__main__":
    # fp32 sums of up to 1000 terms in a different order: allow a little rounding
    run_cases(HERE, CASES, make_inputs, reference, launch, atol=1e-4, rtol=1e-5)

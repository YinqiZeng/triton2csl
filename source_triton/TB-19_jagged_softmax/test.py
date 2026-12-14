"""TB-19 jagged softmax: run the Triton kernel on every case and write data/<case>/.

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
from kernel import triton_jagged_softmax_kernel_variable_length_loop_buffer_then_sum
from reference import reference

DEVICE = "cpu" if os.environ["TRITON_INTERPRET"] == "1" else "cuda"


def dev(a):  # copy: some kernels write into their inputs
    return torch.tensor(a, device=DEVICE)


def out(*shape):  # NaN-filled, so an element the kernel never writes fails the check
    return torch.full(shape, float("nan"), dtype=torch.float32, device=DEVICE)


# name -> kernel params. lens = length of each sequence (the jagged axis), M = columns.
CASES = {
    "default": {"lens": [5, 17, 1, 30], "M": 12, "BLOCK_SIZE_RAGGED": 8,  "BLOCK_SIZE_M": 8},
    "exact":   {"lens": [16, 16, 16],   "M": 16, "BLOCK_SIZE_RAGGED": 8,  "BLOCK_SIZE_M": 8},   # not jagged
    "onecol":  {"lens": [7, 2, 20, 3],  "M": 10, "BLOCK_SIZE_RAGGED": 8,  "BLOCK_SIZE_M": 16},  # M fits one block
    "skewed":  {"lens": [100, 2, 3, 1], "M": 8,  "BLOCK_SIZE_RAGGED": 16, "BLOCK_SIZE_M": 8},   # one long sequence
}


def make_inputs(rng, lens, M, **_):
    offsets = np.cumsum([0] + lens).astype(np.int32)  # row i of the batch is values[offsets[i]:offsets[i + 1]]
    return {"values": rng.standard_normal((offsets[-1], M)).astype(np.float32), "offsets": offsets}


def launch(inputs, lens, M, BLOCK_SIZE_RAGGED, BLOCK_SIZE_M):
    z = out(sum(lens), M)
    kernel = triton_jagged_softmax_kernel_variable_length_loop_buffer_then_sum
    kernel[(len(lens) * triton.cdiv(M, BLOCK_SIZE_M),)](
        dev(inputs["values"]), dev(inputs["offsets"]), z, M, BLOCK_SIZE_RAGGED, BLOCK_SIZE_M
    )
    return {"z": z.cpu().numpy()}


if __name__ == "__main__":
    run_cases(HERE, CASES, make_inputs, reference, launch, atol=1e-6, rtol=1e-5)

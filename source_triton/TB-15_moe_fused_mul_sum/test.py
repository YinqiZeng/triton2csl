"""TB-15 weighted sum of expert outputs: run the Triton kernel on every case and write data/<case>/.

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
from kernel import moe_fused_mul_sum_kernel
from reference import reference

DEVICE = "cpu" if os.environ["TRITON_INTERPRET"] == "1" else "cuda"


def dev(a):  # copy: some kernels write into their inputs
    return torch.tensor(a, device=DEVICE)


def out(*shape):  # NaN-filled, so an element the kernel never writes fails the check
    return torch.full(shape, float("nan"), dtype=torch.float32, device=DEVICE)


# name -> kernel params. M tokens, top_k experts per token, K = hidden size.
CASES = {
    "default": {"M": 8, "top_k": 8, "K": 64,  "has_map": False, "BLOCK_M": 2, "BLOCK_K": 32},
    "map":     {"M": 8, "top_k": 8, "K": 64,  "has_map": True,  "BLOCK_M": 2, "BLOCK_K": 32},  # 1 in 4 experts skipped
    "ragged":  {"M": 7, "top_k": 4, "K": 50,  "has_map": True,  "BLOCK_M": 4, "BLOCK_K": 16},
    "onetok":  {"M": 1, "top_k": 2, "K": 200, "has_map": False, "BLOCK_M": 1, "BLOCK_K": 64},
}


N_EXPERTS = 64


def make_inputs(rng, M, top_k, K, has_map, **_):
    w = np.exp(rng.standard_normal((M, top_k)))
    inputs = {
        "x": rng.standard_normal((M, top_k, K)).astype(np.float32),
        "weights": (w / w.sum(axis=1, keepdims=True)).astype(np.float32),
    }
    if has_map:
        inputs["ids"] = rng.integers(0, N_EXPERTS, (M, top_k)).astype(np.int32)
        inputs["expert_map"] = np.arange(N_EXPERTS, dtype=np.int32)
        inputs["expert_map"][::4] = -1
    return inputs


def launch(inputs, M, top_k, K, has_map, BLOCK_M, BLOCK_K):
    z = out(M, K)
    ids, expert_map = (dev(inputs[n]) if has_map else None for n in ("ids", "expert_map"))
    moe_fused_mul_sum_kernel[(triton.cdiv(K, BLOCK_K), triton.cdiv(M, BLOCK_M))](
        dev(inputs["x"]), dev(inputs["weights"]), z, ids, expert_map,
        M, top_k * K, has_map, top_k, K, BLOCK_M, BLOCK_K,
    )
    return {"z": z.cpu().numpy()}


if __name__ == "__main__":
    run_cases(HERE, CASES, make_inputs, reference, launch, atol=1e-6, rtol=1e-5)

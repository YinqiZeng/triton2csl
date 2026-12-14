#!/usr/bin/env cs_python
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tb_runtime import Case

case = Case()
p = case.p
heads = p["Z"] * p["H"]
n, dim = p["N_CTX"], p["HEAD_DIM"]
bm, bn = p["BLOCK_M"], p["BLOCK_N"]
assert n % bn == 0
width = (n + bm - 1) // bm
q = np.pad(case.inputs["q"].reshape(heads, n, dim), ((0, 0), (0, width * bm - n), (0, 0)))
k = case.inputs["k"].reshape(heads, n // bn, bn, dim).transpose(0, 1, 3, 2)
v = case.inputs["v"].reshape(heads, n, dim)
inputs = {"q": q, "k": np.repeat(k[:, None], width, axis=1),
          "v": np.repeat(v[:, None], width, axis=1)}


def unpack(buf):
    rows = buf.reshape(heads, width * bm, dim)
    assert np.all(rows[:, n:] == 0)
    return rows[:, :n]


case.run(width, inputs, {"o": ("o", bm * dim)}, height=heads, unpack=unpack)

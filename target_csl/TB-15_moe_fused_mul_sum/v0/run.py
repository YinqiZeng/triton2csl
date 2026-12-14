#!/usr/bin/env cs_python
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tb_runtime import Case

case = Case()
p = case.p
m, n, k = p["M"], p["K"], p["top_k"]
bm, bn = p["BLOCK_M"], p["BLOCK_K"]
h, w = (m + bm - 1) // bm, (n + bn - 1) // bn
x = np.pad(case.inputs["x"], ((0, h * bm - m), (0, 0), (0, w * bn - n)))
inputs = {"x": x.reshape(h, bm, k, w, bn).transpose(0, 3, 1, 2, 4)}
for name in ("weights", "ids"):
    values = case.inputs.get(name, np.zeros((m, k)))
    padded = np.pad(values, ((0, h * bm - m), (0, 0)))
    inputs[name] = np.repeat(padded.reshape(h, 1, bm, k), w, axis=1)
# The source test defines 64 experts. The unmapped path skips this lookup.
mapping = case.inputs.get("expert_map", np.zeros(64))
assert mapping.size == 64
inputs["expert_map"] = np.tile(mapping, h * w)

def unpack(buf):
    tiles = buf.reshape(h, w, bm, bn)
    return tiles.transpose(0, 2, 1, 3).reshape(h * bm, w * bn)


case.run(w, inputs, {"z": ("z", bm * bn)}, height=h, unpack=unpack, row_stride=w * bn)

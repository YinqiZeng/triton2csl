#!/usr/bin/env cs_python
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tb_runtime import Case

case = Case()
p = case.p
s, xb, rb = p["S"], p["XBLOCK"], p["RBLOCK"]
height, width = (2 * s + xb - 1) // xb, (s + rb - 1) // rb
# Pack every candidate matrix. The PE selects the matrix using idx.
weights = np.zeros((height, width, 8, xb, rb), np.float32)
for row in range(2 * s):
    py, lane = divmod(row, xb)
    for px in range(width):
        slab = case.inputs["w"][:, row % s, px * rb:(px + 1) * rb]
        weights[py, px, :, lane, :slab.shape[1]] = slab
x = np.pad(case.inputs["x"], (0, width * rb - s))
inputs = {"w": weights, "x": np.tile(x, height),
          "idx": np.tile(case.inputs["idx"], height * width)}
case.run(width, inputs, {"z": ("z", xb)}, height=height, last_only=True)

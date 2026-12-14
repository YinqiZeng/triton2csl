#!/usr/bin/env cs_python
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tb_runtime import Case

case = Case()
p = case.p
m, n = p["N"], p["D"]
bm, bn = p["BLOCK_SIZE_M"], p["BLOCK_SIZE_N"]
h, w = (m + bm - 1) // bm, (n + bn - 1) // bn
# Every PE receives its column slice of all vocabulary entries.
table = np.pad(case.inputs["table"], ((0, 0), (0, w * bn - n)))
indices = np.pad(case.inputs["indices"], (0, h * bm - m))
inputs = {"table": np.tile(table.reshape(p["V"], w, bn).transpose(1, 0, 2), (h, 1, 1)),
          "indices": np.repeat(indices.reshape(h, 1, bm), w, axis=1)}

def unpack(buf):
    tiles = buf.reshape(h, w, bm, bn)
    return tiles.transpose(0, 2, 1, 3).reshape(h * bm, w * bn)


case.run(w, inputs, {"z": ("z", bm * bn)}, height=h, unpack=unpack, row_stride=w * bn)

#!/usr/bin/env cs_python
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tb_runtime import Case

case = Case()
p = case.p
m, n, bm, bn = p["M"], p["N"], p["BM"], p["BN"]
width = (m + bm - 1) // bm
inputs = {"x": np.pad(case.inputs["x"], ((0, width * bm - m), (0, bn - n))),
          "w": np.tile(np.pad(case.inputs["w"], (0, bn - n)), width),
          "eps": np.full(width, p["eps"])}
case.run(width, inputs, {"y": ("y", bm * bn), "r": ("r", bm)}, row_stride=bn)

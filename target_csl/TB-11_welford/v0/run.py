#!/usr/bin/env cs_python
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tb_runtime import Case

case = Case()
p = case.p
s, d, xb = p["S"], p["D"], p["XBLOCK"]
width = (s + xb - 1) // xb
inputs = {"x": np.pad(case.inputs["x"], ((0, width * xb - s), (0, 0))),
          "w": np.tile(case.inputs["w"], width), "b": np.tile(case.inputs["b"], width)}
case.run(width, inputs, {"y": ("y", xb * d), "mean": ("mean", xb), "rstd": ("rstd", xb)})

#!/usr/bin/env cs_python
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tb_runtime import Case

case = Case()
p = case.p
m, n = p["M"], p["N"]
inputs = {"x": case.inputs["x"], "eps": np.full(m, p["eps"]),
          "w": np.tile(case.inputs["w"], m), "b": np.tile(case.inputs["b"], m)}
case.run(m, inputs, {"y": ("y", n), "mean": ("mean", 1), "rstd": ("rstd", 1)})

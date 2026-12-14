#!/usr/bin/env cs_python
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tb_runtime import Case

case = Case()
p = case.p
m, n = p["M"], p["N"]
inputs = {"x": case.inputs["x"], "y": case.inputs["y"],
          "label": case.inputs.get("labels", np.zeros(m)),
          "beta": np.full(m, p["beta"]), "denom": np.full(m, m - p["n_ignore"])}
case.run(m, inputs, {"loss": ("loss", n), "dx": ("dx", n)})

#!/usr/bin/env cs_python
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tb_runtime import Case

case = Case()
p = case.p
m = p["M"]
inputs = dict(case.inputs, smooth=np.full(m, p["label_smoothing"]),
              denom=np.full(m, m - p["n_ignore"]))
case.run(m, inputs, {"loss": ("loss", 1), "grad": ("x", p["N"])})

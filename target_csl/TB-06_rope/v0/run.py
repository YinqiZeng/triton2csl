#!/usr/bin/env cs_python
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tb_runtime import Case

case = Case()
p = case.p
shape = (p["B"], p["S"], p["rd"])
inputs = {"q": case.inputs["q"], "k": case.inputs["k"],
          "cosine": np.broadcast_to(case.inputs["cos"], shape),
          "sine": np.broadcast_to(case.inputs["sin"], shape)}
case.run(p["B"] * p["S"], inputs, {"q_out": ("q", p["n_qh"] * p["hd"]),
                                    "k_out": ("k", p["n_kh"] * p["hd"])})

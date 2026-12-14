#!/usr/bin/env cs_python
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tb_runtime import Case

case = Case()
p = case.p
m, tile = p["M"], p["BLOCK_SIZE_M"]
width = (m + tile - 1) // tile
x = np.pad(case.inputs["x"], (0, width * tile - m))
case.run(width, {"x": x}, {"z": ("z", 1)}, last_only=True)

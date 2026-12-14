#!/usr/bin/env cs_python
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tb_runtime import Case

case = Case()
p = case.p
n, tile = p["N"], p["BLOCK_SIZE"]
width = (n + tile - 1) // tile
inputs = {k: np.pad(v, (0, width * tile - n)) for k, v in case.inputs.items()}
inputs["prob"] = np.full(width, p["p"])
case.run(width, inputs, {"z": ("z", tile)})

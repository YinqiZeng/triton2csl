#!/usr/bin/env cs_python
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tb_runtime import Case

case = Case()
p = case.p
m, n, rp, tile = p["M"], p["N"], p["ROWS_PER_PROGRAM"], p["BLOCK_SIZE"]
width = (m + rp - 1) // rp
x = np.pad(case.inputs["x"], ((0, width * rp - m), (0, tile - n)))
case.run(width, {"x": x}, {"y": ("y", rp * tile)}, row_stride=tile)

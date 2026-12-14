#!/usr/bin/env cs_python
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tb_runtime import Case

case = Case()
p = case.p
m, n, tile = p["M"], p["N"], p["BLOCK_SIZE"]
inputs = {k: np.pad(v, ((0, 0), (0, tile - n))) for k, v in case.inputs.items()}
inputs["gate"] = np.full(m, p["gate_multiplier"])
case.run(m, inputs, {"c": ("c", tile)}, row_stride=tile)

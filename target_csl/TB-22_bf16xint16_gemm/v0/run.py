#!/usr/bin/env cs_python
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tb_runtime import Case
from tb_gemm import run_gemm

case = Case()
p = case.p
run_gemm(case, "w", p["BLOCK_SIZE_M"], p["BLOCK_SIZE_N"])

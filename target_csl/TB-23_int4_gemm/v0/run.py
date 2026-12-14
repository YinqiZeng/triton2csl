#!/usr/bin/env cs_python
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tb_runtime import Case
from tb_gemm import run_gemm

case = Case()
p = case.p
assert p["K"] % p["BLOCK_SIZE_K"] == 0 and p["BLOCK_SIZE_K"] % 2 == 0
run_gemm(case, "w_packed", p["BLOCK_SIZE_M"], p["BLOCK_SIZE_N"])

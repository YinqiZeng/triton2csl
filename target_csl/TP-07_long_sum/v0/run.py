#!/usr/bin/env cs_python

# Copyright 2025 Cerebras Systems.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Modified 2026 by Yinqi Zeng: adapted from the Cerebras SDK example gemv-08-routes-3
# (sdk-examples v2.10.0) to translate Triton-Puzzles 7 (long sum) for triton2csl.

# Host side of TP-07: plays the role of sum_kernel[grid](x, z, N0, N1, T, B0, B1) and checks the
# result against the case files the Triton test wrote (source_triton/.../data/<case>/).

import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
from csl_harness import load_case, compile_params, check_params, check  # pylint: disable=wrong-import-position

from cerebras.sdk.runtime.sdkruntimepybind import SdkRuntime, MemcpyDataType, MemcpyOrder  # pylint: disable=no-name-in-module,wrong-import-position

parser = argparse.ArgumentParser()
parser.add_argument('--name', required=True, help="the compile output dir")
parser.add_argument('--case-dir', required=True, help="source_triton/.../data/<case>")
parser.add_argument('--cmaddr', help="IP:port for CS system")
args = parser.parse_args()

inputs, expected, meta = load_case(args.case_dir)
params = compile_params(args.name)
check_params(params, meta)

N0, T, B0, B1 = params['N0'], params['T'], params['B0'], params['B1']
W = (T + B1 - 1) // B1      # PE columns: iterations of the Triton for loop
H = (N0 + B0 - 1) // B0     # PE rows: Triton grid size

# memcpy moves full tiles, so pad x up to [H*B0, W*B1] with 0 (Triton: tl.load(..., mask, 0.0)).
x_pad = np.zeros((H * B0, W * B1), dtype=np.float32)
x_pad[:N0, :T] = inputs['x']
# PE (px, py) gets tile x_pad[py*B0:(py+1)*B0, px*B1:(px+1)*B1], row-major.
# memcpy ROW_MAJOR order is (py, px, element).
x_tiles = x_pad.reshape(H, B0, W, B1).transpose(0, 2, 1, 3).ravel()

runner = SdkRuntime(args.name, cmaddr=args.cmaddr)
x_symbol = runner.get_id('x')
z_symbol = runner.get_id('z')

runner.load()
runner.run()

runner.memcpy_h2d(x_symbol, x_tiles, 0, 0, W, H, B0 * B1, streaming=False,
  order=MemcpyOrder.ROW_MAJOR, data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False)

runner.launch('compute', nonblock=False)

# The finished sums live in the last PE column: B0 values per PE row.
z_pad = np.zeros(H * B0, dtype=np.float32)
runner.memcpy_d2h(z_pad, z_symbol, W - 1, 0, 1, H, B0, streaming=False,
  order=MemcpyOrder.ROW_MAJOR, data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False)

runner.stop()

check({'z': z_pad[:N0]}, expected, meta)
assert np.all(z_pad[N0:] == 0), "masked rows were written: mask is wrong"
print(f"SUCCESS!  N0={N0} T={T} B0={B0} B1={B1} PEs={W}x{H} "
      f"last col valid={T - (W-1)*B1} last row valid={N0 - (H-1)*B0}")

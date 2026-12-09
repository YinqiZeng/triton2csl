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
# (sdk-examples v2.10.0) to translate Triton-Puzzles 9 (simple flash attention) for triton2csl.

# Host side of TP-09: plays the role of flashatt_kernel[grid](q, k, v, z, N0, T, B0) and checks the
# result against the case files the Triton test wrote (source_triton/.../data/<case>/).
# Only the edge PEs get data from the host: q goes to column 0, [k | v] goes to the top row.
# The PEs pass it on over the fabric.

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

N0, T, B0 = params['N0'], params['T'], params['B0']
W = (T + B0 - 1) // B0      # PE columns: iterations of the Triton for loop (key blocks)
H = (N0 + B0 - 1) // B0     # PE rows: Triton grid size (query blocks)

# Pad with 0 (Triton: tl.load(..., mask, 0.0)). The kernel masks keys >= T itself.
q_pad = np.zeros(H * B0, dtype=np.float32)
q_pad[:N0] = inputs['q']
k_pad = np.zeros(W * B0, dtype=np.float32)
k_pad[:T] = inputs['k']
v_pad = np.zeros(W * B0, dtype=np.float32)
v_pad[:T] = inputs['v']

# Top-row PE px gets [k block px | v block px].
kv_tiles = np.stack([k_pad.reshape(W, B0), v_pad.reshape(W, B0)], axis=1).ravel()

runner = SdkRuntime(args.name, cmaddr=args.cmaddr)
q_symbol = runner.get_id('q')
kv_symbol = runner.get_id('kv')
z_symbol = runner.get_id('z')

runner.load()
runner.run()

# q blocks -> column 0 (1 x H PEs), B0 each
runner.memcpy_h2d(q_symbol, q_pad, 0, 0, 1, H, B0, streaming=False,
  order=MemcpyOrder.ROW_MAJOR, data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False)
# [k | v] blocks -> top row (W x 1 PEs), 2*B0 each
runner.memcpy_h2d(kv_symbol, kv_tiles, 0, 0, W, 1, 2 * B0, streaming=False,
  order=MemcpyOrder.ROW_MAJOR, data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False)

runner.launch('compute', nonblock=False)

# z lives in the last PE column: B0 values per PE row.
z_pad = np.zeros(H * B0, dtype=np.float32)
runner.memcpy_d2h(z_pad, z_symbol, W - 1, 0, 1, H, B0, streaming=False,
  order=MemcpyOrder.ROW_MAJOR, data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False)

runner.stop()

check({'z': z_pad[:N0]}, expected, meta)
assert np.all(z_pad[N0:] == 0), "masked rows were written: store mask is wrong"
print(f"SUCCESS!  N0={N0} T={T} B0={B0} PEs={W}x{H} "
      f"last key block valid={T - (W-1)*B0} last query block valid={N0 - (H-1)*B0}")

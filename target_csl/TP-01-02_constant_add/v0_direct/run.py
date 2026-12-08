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
# Modified 2026 by Yinqi Zeng: adapted from the Cerebras SDK example gemv-05-multiple-pes
# (sdk-examples v2.10.0) to translate Triton-Puzzles 1-2 (constant add) for triton2csl.

# Host side of TP-01-02: plays the role of add_mask2_kernel[grid](x, z, N0, B0) and checks the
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

N0, B0 = params['N0'], params['B0']
width = (N0 + B0 - 1) // B0          # Triton grid size: cdiv(N0, B0)

# memcpy moves a full width x B0 rectangle, so pad x up to width*B0.
# The padded slots are the ones Triton's mask turns off.
x_pad = np.zeros(width * B0, dtype=np.float32)
x_pad[:N0] = inputs['x']

runner = SdkRuntime(args.name, cmaddr=args.cmaddr)
x_symbol = runner.get_id('x')
z_symbol = runner.get_id('z')

runner.load()
runner.run()

# PE pid receives x_pad[pid*B0 : (pid+1)*B0]
runner.memcpy_h2d(x_symbol, x_pad, 0, 0, width, 1, B0, streaming=False,
  order=MemcpyOrder.ROW_MAJOR, data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False)

runner.launch('compute', nonblock=False)

z_pad = np.zeros(width * B0, dtype=np.float32)
runner.memcpy_d2h(z_pad, z_symbol, 0, 0, width, 1, B0, streaming=False,
  order=MemcpyOrder.ROW_MAJOR, data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False)

runner.stop()

check({'z': z_pad[:N0]}, expected, meta)
assert np.all(z_pad[N0:] == 0), "masked slots were written: mask is wrong"
print(f"SUCCESS!  N0={N0} B0={B0} PEs={width} last block valid={N0 - (width-1)*B0}")

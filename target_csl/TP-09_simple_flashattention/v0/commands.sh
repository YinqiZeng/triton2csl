#!/usr/bin/env bash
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

# Usage: ./commands.sh [case] [arch] [out-dir]    e.g. ./commands.sh p02 wse3   (defaults: p09 wse3)
# Cases are the folders in source_triton/TP-09_simple_flashattention/data/ (run test.py there first).
# Compile output and simulator logs go to out_<case>/ (cslc and cs_python only see the cwd), and are
# then moved to out-dir if one is given (eval/run_op.sh passes eval/<ID>/runs/<version>/<case>).
set -e
cd "$(dirname "$0")"
CASE=${1:-p09}
ARCH=${2:-wse3}
CASE_DIR=../../../source_triton/TP-09_simple_flashattention/data/$CASE
[[ -f $CASE_DIR/meta.json ]] || { echo "no case '$CASE' in $CASE_DIR (run test.py first)"; exit 1; }

read N0 T B0 < <(python3 -c "import json;p=json.load(open('$CASE_DIR/meta.json'))['params'];print(p['N0'],p['T'],p['B0'])")
W=$(( (T + B0 - 1) / B0 ))    # PE columns = iterations of the Triton for loop
H=$(( (N0 + B0 - 1) / B0 ))   # PE rows    = Triton grid size
OUT=out_$CASE
DEST=${3:+$(realpath -m "$3")}

rm -rf "$OUT"
cslc --arch=$ARCH ./layout.csl --fabric-dims=$((W+7)),$((H+2)) \
  --fabric-offsets=4,1 --params=N0:$N0,T:$T,B0:$B0 -o "$OUT" --memcpy --channels 1

# cs_python runs in a container that only mounts the cwd, so run it from the repo root
# (it needs source_triton/ for the case data and target_csl/csl_harness.py).
HERE=$(pwd); ROOT=$(cd ../../.. && pwd); REL=${HERE#$ROOT/}
cd "$ROOT"
rm -rf sim.log sim_stats.json simconfig.json simfab_traces
rc=0; cs_python "$REL/run.py" --name "$REL/$OUT" --case-dir "${CASE_DIR#../../../}" || rc=$?
# the simulator writes its logs to the cwd; keep them with this case
mv -f sim.log sim_stats.json simconfig.json simfab_traces "$REL/$OUT"/ 2>/dev/null || true
if [[ -n $DEST ]]; then rm -rf "$DEST"; mkdir -p "$(dirname "$DEST")"; mv "$REL/$OUT" "$DEST"; fi
exit $rc

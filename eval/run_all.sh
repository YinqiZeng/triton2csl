#!/usr/bin/env bash
# Build + simulate every CSL version of every op on every test case, then summarize.
# Usage: eval/run_all.sh [arch] [op-filter]     e.g. eval/run_all.sh wse3 TP-01
# Needs the case data: run each op's source_triton/.../test.py first.
cd "$(dirname "$0")/.."
ROOT=$(pwd)
ARCH=${1:-wse3}
FILTER=${2:-}
for cmd in target_csl/*${FILTER}*/v*/commands.sh; do
  vdir=$(dirname "$cmd"); op=$(basename "$(dirname "$vdir")")
  data=source_triton/$op/data; [[ -d $data ]] || data=
  [[ -n $data ]] || { echo "skip $op: no case data (run its test.py)"; continue; }
  for case_dir in "$data"/*/; do
    case=$(basename "$case_dir")
    printf "%-24s %-14s %-8s " "$op" "$(basename "$vdir")" "$case"
    if "$cmd" "$case" "$ARCH" > /tmp/t2c_run.$$ 2>&1; then echo PASS; else echo FAIL; fi
    mkdir -p "$vdir/out_$case"; grep -v '\[INFO\]' /tmp/t2c_run.$$ > "$vdir/out_$case/run.log"
  done
done
rm -f /tmp/t2c_run.$$
python3 eval/collect.py

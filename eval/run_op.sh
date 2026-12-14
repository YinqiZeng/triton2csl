#!/usr/bin/env bash
# Evaluate ONE Triton->CSL pair: build + simulate its CSL versions on its test cases, then
# update eval/<ID>/results.csv (latest result per version x case) and eval/<ID>/REPORT.md.
# Rows for versions/cases not run this time are kept as they were.
#
# Usage: eval/run_op.sh <ID> [-v version] [-c case] [-a arch] [--triton]
#   -v / -c may be repeated; default is every version and every case of the pair.
#   -a      wse3 (default) or wse2
#   --triton  first run source_triton/<ID>/test.py (regenerates the case data; needs the Triton env)
# Normally called through eval/<ID>/run.sh, which fills in <ID>.
set -uo pipefail
cd "$(dirname "$0")/.."
ROOT=$(pwd)

ID=${1:?usage: eval/run_op.sh <ID> [-v version] [-c case] [-a arch] [--triton]}; shift
ARCH=wse3; TRITON=0; VERSIONS=(); CASES=()
while [[ $# -gt 0 ]]; do
  case $1 in
    -v) VERSIONS+=("$2"); shift 2 ;;
    -c) CASES+=("$2"); shift 2 ;;
    -a) ARCH=$2; shift 2 ;;
    --triton) TRITON=1; shift ;;
    *) echo "unknown argument: $1"; exit 2 ;;
  esac
done

[[ -d target_csl/$ID ]] || { echo "no pair '$ID' in target_csl/"; exit 1; }
DATA=source_triton/$ID/data
EVAL=eval/$ID

if (( TRITON )); then
  echo "== Triton: source_triton/$ID/test.py"
  python "source_triton/$ID/test.py" || { echo "Triton test failed"; exit 1; }
fi
[[ -d $DATA ]] || { echo "no case data in $DATA (run with --triton, or run its test.py)"; exit 1; }

(( ${#VERSIONS[@]} )) || for d in target_csl/$ID/v*/commands.sh; do VERSIONS+=("$(basename "$(dirname "$d")")"); done
(( ${#CASES[@]} ))    || for d in "$DATA"/*/; do CASES+=("$(basename "$d")"); done

RAN=()
for v in "${VERSIONS[@]}"; do
  cmd=target_csl/$ID/$v/commands.sh
  [[ -x $cmd ]] || { echo "skip $v: no $cmd"; continue; }
  for c in "${CASES[@]}"; do
    [[ -f $DATA/$c/meta.json ]] || { echo "skip $c: no case data"; continue; }
    out=$ROOT/$EVAL/runs/$v/$c
    printf "%-28s %-14s %-10s " "$ID" "$v" "$c"
    start=$(date +%s)
    "$cmd" "$c" "$ARCH" "$out" > "$EVAL/.run.tmp" 2>&1; rc=$?
    mkdir -p "$out"
    grep -v '\[INFO\]' "$EVAL/.run.tmp" > "$out/run.log"; rm -f "$EVAL/.run.tmp"
    printf '{"arch": "%s", "exit": %d, "date": "%s", "seconds": %d}\n' \
      "$ARCH" "$rc" "$(date +%F)" "$(( $(date +%s) - start ))" > "$out/run.json"
    if (( rc == 0 )) && grep -q SUCCESS "$out/run.log"; then echo PASS; else echo "FAIL  (see $EVAL/runs/$v/$c/run.log)"; fi
    RAN+=("$v/$c")
  done
done

python3 eval/collect.py "$ID" "${RAN[@]}"

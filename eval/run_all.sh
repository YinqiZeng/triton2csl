#!/usr/bin/env bash
# Evaluate every pair, one after another (each pair's own eval/<ID>/run.sh).
# Usage: eval/run_all.sh [options passed to each run.sh, e.g. -a wse2]
# To evaluate one pair, use eval/<ID>/run.sh instead.
cd "$(dirname "$0")"
for r in */run.sh; do echo "=== ${r%/run.sh}"; "./$r" "$@"; done

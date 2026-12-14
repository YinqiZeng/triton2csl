#!/usr/bin/env bash
# Run the Triton test of every source op (or only those whose ID contains a filter), one after another.
# Each test.py checks the kernel against reference.py and rewrites data/<case>/.
# Usage: source_triton/run_all.sh [filter]     e.g. source_triton/run_all.sh TB-2
# Needs the Triton env (source ~/Home/Triton/env.sh).
cd "$(dirname "$0")"
n=0; failed=()
for t in *"${1:-}"*/test.py; do
  [[ -f $t ]] || { echo "no op matches '$1'"; exit 1; }
  id=${t%/test.py}; n=$((n + 1))
  echo "=== $id"
  python "$t" || failed+=("$id")
done
echo
echo "$((n - ${#failed[@]}))/$n ops passed"
(( ${#failed[@]} == 0 )) || { printf 'FAILED: %s\n' "${failed[@]}"; exit 1; }

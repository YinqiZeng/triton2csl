#!/usr/bin/env bash
# Called from a version directory with the layout's integer parameter names.
set -euo pipefail
keys=$1
case_name=${2:-default}
arch=${3:-wse3}
dest=${4:-}
op=$(basename "$(dirname "$PWD")")
data=source_triton/$op/data/$case_name
[[ $case_name =~ ^[a-zA-Z0-9_-]+$ && -f ../../../$data/meta.json ]] || exit 1
read -r width height params < <(python3 - "../../../$data/meta.json" "$keys" <<'PY'
import json, sys
with open(sys.argv[1]) as f:
    p = json.load(f)["params"]
def blocks(n, b):
    return (n + b - 1) // b

height = 1
if "shapes" in p:
    width = p["NUM_SMS"]
    bm, bn = p["BLOCK_SIZE_M"], p["BLOCK_SIZE_N"]
    p["groups"] = len(p["shapes"])
    p["a_size"] = sum(m*k for m, n, k in p["shapes"])
    p["b_size"] = sum(k*n for m, n, k in p["shapes"])
    tiles = sum(blocks(m, bm) * blocks(n, bn) for m, n, k in p["shapes"])
    p["slots"] = blocks(tiles, width)
elif "N_CTX" in p:
    width = blocks(p["N_CTX"], p["BLOCK_M"])
    height = p["Z"] * p["H"]
elif "BLOCK_N" in p or "BLOCK_SIZE_K" in p:
    width = blocks(p["N"], p.get("BLOCK_N", p.get("BLOCK_SIZE_N")))
    height = blocks(p["M"], p.get("BLOCK_M", p.get("BLOCK_SIZE_M")))
elif "lens" in p:
    p["batch"] = len(p["lens"])
    p["capacity"] = max(1, max(p["lens"]))
    p["total_rows"] = sum(p["lens"])
    width = p["batch"] * blocks(p["M"], p["BLOCK_SIZE_M"])
elif "BLOCK_SIZE_N" in p:
    width = blocks(p["D"], p["BLOCK_SIZE_N"])
    height = blocks(p["N"], p["BLOCK_SIZE_M"])
elif "BLOCK_K" in p:
    width = blocks(p["K"], p["BLOCK_K"])
    height = blocks(p["M"], p["BLOCK_M"])
elif "XBLOCK" in p and "idx" in p:
    width = blocks(p["S"], p["RBLOCK"])
    height = blocks(2 * p["S"], p["XBLOCK"])
elif "XBLOCK" in p:
    width = blocks(p["S"], p["XBLOCK"])
elif "ROWS_PER_PROGRAM" in p:
    width = blocks(p["M"], p["ROWS_PER_PROGRAM"])
elif "S" in p:
    width = p["B"] * p["S"]
else:
    count = p.get("M", p.get("N"))
    tile = p.get("BM", p.get("BLOCK_SIZE_M", 1)) if "M" in p else p["BLOCK_SIZE"]
    width = (count + tile - 1) // tile
print(width, height, ",".join(f"{k}:{int(p[k])}" for k in sys.argv[2].split()))
PY
)
out=out_$case_name
rm -rf -- "$out"
cslc --arch="$arch" ./layout.csl --fabric-dims="$((width+7)),$((height+2))" \
  --fabric-offsets=4,1 --params="$params" -o "$out" --memcpy --channels 1

# Only the current directory is mounted into cs_python.
rel=target_csl/$op/${PWD##*/}
cd ../../..
rc=0
cs_python "$rel/run.py" --name "$rel/$out" --case-dir "$data" || rc=$?
if [[ -n $dest ]]; then
  mkdir -p "$(dirname "$dest")"
  if [[ -d $dest ]]; then
    cp -a "$rel/$out/." "$dest/"
    rm -rf -- "$rel/$out"
  else
    mv "$rel/$out" "$dest"
  fi
fi
exit "$rc"

#!/usr/bin/env cs_python
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tb_runtime import Case

case = Case()
p = case.p
workers = p["NUM_SMS"]
bm, bn, bk = (p["BLOCK_SIZE_" + key] for key in "MNK")
shapes = p["shapes"]
assert all(m % bm == n % bn == k % bk == 0 for m, n, k in shapes)
count = sum((m // bm) * (n // bn) for m, n, k in shapes)
slots = (count + workers - 1) // workers
inputs = {"shapes": np.tile(np.ravel(shapes), workers)}
for name in ("a", "b"):
    packed = np.concatenate([case.inputs[f"{name}{i}"].ravel() for i in range(len(shapes))])
    inputs[name] = np.tile(packed, workers)


def unpack(buf):
    # Slot s on PE p holds global tile s * NUM_SMS + p.
    tiles = buf.reshape(workers, slots, bm, bn).transpose(1, 0, 2, 3).reshape(-1, bm, bn)
    assert np.all(tiles[count:] == 0)
    result = {}
    first = 0
    for i, (m, n, _) in enumerate(shapes):
        end = first + (m // bm) * (n // bn)
        grid = tiles[first:end].reshape(m // bm, n // bn, bm, bn)
        result[f"c{i}"] = grid.transpose(0, 2, 1, 3).reshape(m, n)
        first = end
    return result


case.run(workers, inputs, {"tiles": ("c", slots * bm * bn)}, unpack=unpack)

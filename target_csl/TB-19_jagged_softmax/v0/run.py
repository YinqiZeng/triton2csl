#!/usr/bin/env cs_python
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tb_runtime import Case

case = Case()
p = case.p
tile = p["BLOCK_SIZE_M"]
columns = (p["M"] + tile - 1) // tile
batch = len(p["lens"])
stride = columns * tile
values = case.inputs["values"]
offsets = case.inputs["offsets"]
lengths = np.diff(offsets)
assert np.array_equal(lengths, p["lens"])
padded = np.pad(values, ((0, 0), (0, stride - p["M"])))
slices = padded.reshape(len(values), columns, tile).transpose(1, 0, 2)
bounds = np.stack([offsets[:-1], offsets[1:]], axis=1)
inputs = {"values": np.tile(slices, (batch, 1, 1)),
          "bounds": np.repeat(bounds, columns, axis=0)}
capacity = max(1, max(p["lens"]))


def unpack(buf):
    tiles = buf.reshape(batch, columns, capacity, tile)
    rows = tiles.transpose(0, 2, 1, 3).reshape(batch, capacity, stride)
    for seq, length in enumerate(lengths):
        assert np.all(rows[seq, length:] == 0)
    return np.concatenate([rows[seq, :length] for seq, length in enumerate(lengths)])


case.run(batch * columns, inputs, {"z": ("z", capacity * tile)}, unpack=unpack, row_stride=stride)

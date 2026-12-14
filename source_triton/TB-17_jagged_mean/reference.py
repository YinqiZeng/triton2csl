"""TB-17 jagged mean: plain NumPy reference."""
import numpy as np


def reference(values, offsets):
    rows = [values[a:b].mean(axis=0, dtype=np.float64) for a, b in zip(offsets[:-1], offsets[1:])]
    return {"z": np.stack(rows).astype(np.float32)}

"""TB-16 jagged sum: plain NumPy reference."""
import numpy as np


def reference(values, offsets):
    rows = [values[a:b].sum(axis=0, dtype=np.float64) for a, b in zip(offsets[:-1], offsets[1:])]
    return {"z": np.stack(rows).astype(np.float32)}

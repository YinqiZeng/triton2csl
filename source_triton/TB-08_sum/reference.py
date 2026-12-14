"""TB-08 sum to a scalar: plain NumPy reference."""
import numpy as np


def reference(x):
    return {"z": x.sum(dtype=np.float64, keepdims=True).astype(np.float32)}

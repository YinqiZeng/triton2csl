"""TB-22 float x int16 matrix multiplication: plain NumPy reference."""
import numpy as np


def reference(a, w):
    return {"c": (a.astype(np.float64) @ w).astype(np.float32)}

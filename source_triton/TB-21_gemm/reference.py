"""TB-21 matrix multiplication: plain NumPy reference."""
import numpy as np


def reference(a, b):
    return {"c": (a.astype(np.float64) @ b).astype(np.float32)}

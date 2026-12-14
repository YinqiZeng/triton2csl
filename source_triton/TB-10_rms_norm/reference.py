"""TB-10 RMS norm: plain NumPy reference."""
import numpy as np


def reference(x, w, eps):
    x = x.astype(np.float64)
    r = 1 / np.sqrt((x * x).mean(axis=1) + eps)
    return {"y": (x * r[:, None] * w).astype(np.float32), "r": r.astype(np.float32)}

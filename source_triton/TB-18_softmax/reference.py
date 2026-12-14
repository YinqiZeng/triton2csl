"""TB-18 softmax over rows: plain NumPy reference."""
import numpy as np


def reference(x):
    x = x.astype(np.float64)
    p = np.exp(x - x.max(axis=1, keepdims=True))
    return {"y": (p / p.sum(axis=1, keepdims=True)).astype(np.float32)}

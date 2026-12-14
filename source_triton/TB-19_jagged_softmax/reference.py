"""TB-19 jagged softmax: plain NumPy reference."""
import numpy as np


def softmax(x):
    p = np.exp(x - x.max(axis=0, keepdims=True))
    return p / p.sum(axis=0, keepdims=True)


def reference(values, offsets):
    """Softmax along each sequence, separately for every column."""
    v = values.astype(np.float64)
    rows = [softmax(v[a:b]) for a, b in zip(offsets[:-1], offsets[1:])]
    return {"z": np.concatenate(rows).astype(np.float32)}

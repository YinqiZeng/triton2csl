"""TB-20 gather then matrix-vector product: plain NumPy reference."""
import numpy as np


def reference(w, idx, x):
    """w: [8, S, S] int8 matrices. Picks two of them by index and multiplies each by x."""
    return {"z": (w[idx].astype(np.float64) @ x).astype(np.float32)}

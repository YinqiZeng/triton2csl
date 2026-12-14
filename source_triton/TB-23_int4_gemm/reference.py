"""TB-23 float x packed int4 matrix multiplication: plain NumPy reference."""
import numpy as np


def reference(a, w_packed):
    """w_packed: [K / 2, N] int8. Low nibble = even rows of W, high nibble = odd rows."""
    p = w_packed.astype(np.int32)
    w = np.empty((2 * p.shape[0], p.shape[1]))
    w[0::2] = ((p & 15) ^ 8) - 8  # sign-extend 4 bits
    w[1::2] = p >> 4
    return {"c": (a.astype(np.float64) @ w).astype(np.float32)}

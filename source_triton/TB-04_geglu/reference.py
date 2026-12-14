"""TB-04 GEGLU activation: plain NumPy reference."""
import numpy as np


def reference(a, b):
    a = a.astype(np.float64)
    gelu = 0.5 * a * (1 + np.tanh(np.sqrt(2 / np.pi) * (a + 0.044715 * a**3)))
    return {"c": (gelu * b).astype(np.float32)}

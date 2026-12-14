"""TB-05 SwiGLU activation: plain NumPy reference."""
import numpy as np


def reference(a, b, gate_multiplier):
    a = a.astype(np.float64) * gate_multiplier
    return {"c": (a / (1 + np.exp(-a)) * b).astype(np.float32)}

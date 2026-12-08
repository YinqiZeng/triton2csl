"""TP-01-02 constant add: plain NumPy reference (Triton-Puzzles add2_spec)."""
import numpy as np


def reference(x):
    return {"z": x + np.float32(10.0)}

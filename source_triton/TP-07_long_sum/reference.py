"""TP-07 long sum: plain NumPy reference (Triton-Puzzles sum_spec)."""
import numpy as np


def reference(x):
    return {"z": x.sum(axis=1, dtype=np.float32)}

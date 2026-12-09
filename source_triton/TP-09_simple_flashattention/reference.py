"""TP-09 simple flash attention: plain NumPy reference (Triton-Puzzles flashatt_spec)."""
import numpy as np


def reference(q, k, v):
    x = q[:, None].astype(np.float64) * k[None, :]
    x = x - x.max(axis=1, keepdims=True)
    p = np.exp(x)
    soft = p / p.sum(axis=1, keepdims=True)
    return {"z": (soft * v[None, :]).sum(axis=1).astype(np.float32)}

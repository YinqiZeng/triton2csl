"""TB-03 dropout with a given mask: plain NumPy reference."""
import numpy as np


def reference(x, x_keep, p):
    return {"z": np.where(x_keep != 0, x / np.float32(1 - p), np.float32(0))}

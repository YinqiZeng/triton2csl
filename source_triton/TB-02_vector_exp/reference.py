"""TB-02 vector exp: plain NumPy reference."""
import numpy as np


def reference(x):
    return {"z": np.exp(x.astype(np.float64)).astype(np.float32)}

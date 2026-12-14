"""TB-11 layer norm with Welford variance: plain NumPy reference."""
import numpy as np


def reference(x, w, b):
    x = x.astype(np.float64)
    mean = x.mean(axis=1)
    rstd = 1 / np.sqrt(x.var(axis=1) + 1e-5)  # eps is fixed in the kernel
    y = (x - mean[:, None]) * rstd[:, None] * w + b
    return {k: v.astype(np.float32) for k, v in {"y": y, "mean": mean, "rstd": rstd}.items()}

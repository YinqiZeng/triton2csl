"""TB-25 several matrix multiplications in one launch: plain NumPy reference."""
import numpy as np


def reference(**mats):
    """a0 @ b0, a1 @ b1, ..."""
    n = len(mats) // 2
    return {f"c{i}": (mats[f"a{i}"].astype(np.float64) @ mats[f"b{i}"]).astype(np.float32) for i in range(n)}

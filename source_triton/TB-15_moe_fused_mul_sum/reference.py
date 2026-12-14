"""TB-15 weighted sum of expert outputs: plain NumPy reference."""
import numpy as np


def reference(x, weights, ids=None, expert_map=None):
    """x: [tokens, top_k, size]. Sums over top_k; experts with expert_map < 0 are skipped."""
    w = weights.astype(np.float64)
    if expert_map is not None:
        w = w * (expert_map[ids] >= 0)
    return {"z": (x * w[:, :, None]).sum(axis=1).astype(np.float32)}

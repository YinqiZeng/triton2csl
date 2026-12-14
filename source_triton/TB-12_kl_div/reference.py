"""TB-12 KL divergence: plain NumPy reference."""
import numpy as np


def reference(y, gt, log_target):
    """y = log q (prediction). gt = p, or log p if log_target. One loss per row."""
    y, gt = y.astype(np.float64), gt.astype(np.float64)
    loss = np.exp(gt) * (gt - y) if log_target else gt * (np.log(np.maximum(gt, 1e-10)) - y)
    return {"loss": loss.sum(axis=1).astype(np.float32)}

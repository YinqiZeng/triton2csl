"""TB-13 cross entropy loss and gradient: plain NumPy reference."""
import numpy as np


IGNORE_INDEX = -100


def reference(x, target, label_smoothing):
    """Per-row loss / n and d(loss)/dx, where n = number of rows that are not ignored."""
    x = x.astype(np.float64)
    M, N = x.shape
    keep = target != IGNORE_INDEX
    log_p = x - x.max(axis=1, keepdims=True)
    log_p -= np.log(np.exp(log_p).sum(axis=1, keepdims=True))
    goal = np.full((M, N), label_smoothing / N)  # the smoothed one-hot target
    goal[np.arange(M), np.where(keep, target, 0)] += 1 - label_smoothing
    loss = -(goal * log_p).sum(axis=1) * keep / keep.sum()
    grad = (np.exp(log_p) - goal) * keep[:, None] / keep.sum()
    return {"loss": loss.astype(np.float32), "grad": grad.astype(np.float32)}

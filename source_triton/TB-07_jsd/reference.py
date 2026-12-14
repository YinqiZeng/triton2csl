"""TB-07 Jensen-Shannon divergence: plain NumPy reference."""
import numpy as np


IGNORE_INDEX = -100


def reference(x, y, beta, labels=None):
    """x = log q (input), y = log p (target). Per-element loss and d(loss)/dx."""
    X, Y = x.astype(np.float64), y.astype(np.float64)
    Q, P = np.exp(X), np.exp(Y)
    if beta == 0.0:  # forward KL
        loss, dx = P * (Y - X), -P
    elif beta == 1.0:  # reverse KL
        loss = Q * (X - Y)
        dx = loss + Q
    else:
        log_m = np.log(beta * P + (1 - beta) * Q)
        dx = (1 - beta) * Q * (X - log_m)
        loss = beta * P * (Y - log_m) + dx
    keep = np.ones(len(x), bool) if labels is None else labels != IGNORE_INDEX
    scale = keep[:, None] / keep.sum()
    return {"loss": (loss * scale).astype(np.float32), "dx": (dx * scale).astype(np.float32)}

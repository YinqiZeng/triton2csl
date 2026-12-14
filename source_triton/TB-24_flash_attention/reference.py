"""TB-24 flash attention: plain NumPy reference."""
import numpy as np


def reference(q, k, v, causal):
    """Scaled dot-product attention. q, k, v: [batch, heads, N_CTX, head_dim]."""
    s = q.astype(np.float64) @ k.swapaxes(-1, -2) / np.sqrt(q.shape[-1])
    if causal:
        n = q.shape[2]
        s = np.where(np.tril(np.ones((n, n), bool)), s, -np.inf)
    p = np.exp(s - s.max(axis=-1, keepdims=True))
    return {"o": (p / p.sum(axis=-1, keepdims=True) @ v).astype(np.float32)}

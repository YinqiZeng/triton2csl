"""TB-06 rotary position embedding: plain NumPy reference."""
import numpy as np


def rotate(x, cos, sin):
    """x: [B, S, H, D]; cos, sin: [1 or B, S, rd]. Rotates the first rd entries of D."""
    rd = cos.shape[-1]
    c, s = cos[:, :, None, : rd // 2], sin[:, :, None, : rd // 2]
    x1, x2 = x[..., : rd // 2], x[..., rd // 2 : rd]
    return np.concatenate([x1 * c - x2 * s, x2 * c + x1 * s, x[..., rd:]], axis=-1).astype(np.float32)


def reference(q, k, cos, sin):
    return {"q_out": rotate(q, cos, sin), "k_out": rotate(k, cos, sin)}

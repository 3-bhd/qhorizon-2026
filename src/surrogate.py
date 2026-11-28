"""Classical feature map that contains every RX-angle-encoded VQC exactly (see experiments/gold_vqc_surrogate.py)."""
import numpy as np


def trig_features(X):
    """(m, n) -> (m, 3^n) products of {1, cos x_i, sin x_i}."""
    per = np.stack([np.ones_like(X), np.cos(X), np.sin(X)], axis=2)
    F = per[:, 0, :]
    for i in range(1, X.shape[1]):
        F = (F[:, :, None] * per[:, i, None, :]).reshape(len(X), -1)
    return F

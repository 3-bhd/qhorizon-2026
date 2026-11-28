"""Kernel geometry diagnostics (experiments d, e).

- geometric_difference: Huang et al. 2021, g(K_C || K_Q) = sqrt(|| sqrt(K_Q) (K_C + lam I)^-1 sqrt(K_Q) ||_inf),
  with both kernels normalized to trace N. g near 1: the quantum geometry is close to the classical one,
  so no labelling can give the quantum kernel a large prediction advantage. Large g (order sqrt(N)) is
  necessary, not sufficient, for an advantage.
- centered_alignment: centered kernel-target alignment (Cortes et al. 2012), how well a kernel's
  similarity structure matches the labels. Higher means the kernel suits this labelling.
- engineered_labels: labels built so the quantum kernel is favoured (Huang et al. 2021 construction):
  y = sign(sqrt(K_Q) v - median), with v the top eigenvector of sqrt(K_Q) K_C^-1 sqrt(K_Q).
"""
import numpy as np


def _psd_sqrt(K):
    w, V = np.linalg.eigh((K + K.T) / 2)
    return (V * np.sqrt(np.clip(w, 0, None))) @ V.T


def _normalize(K):
    return K * (len(K) / np.trace(K))


def _middle(KC, KQ, lam):
    KC, KQ = _normalize(KC), _normalize(KQ)
    sq = _psd_sqrt(KQ)
    return sq @ np.linalg.solve(KC + lam * np.eye(len(KC)), sq), sq


def geometric_difference(KC, KQ, lam=1e-3):
    M, _ = _middle(KC, KQ, lam)
    return float(np.sqrt(np.linalg.eigvalsh((M + M.T) / 2).max()))


def centered_alignment(K, y):
    n = len(K)
    H = np.eye(n) - 1.0 / n
    Kc = H @ K @ H
    s = 2.0 * np.asarray(y) - 1.0
    Y = np.outer(s, s)
    return float(np.sum(Kc * Y) / (np.linalg.norm(Kc) * np.linalg.norm(Y)))


def engineered_labels(KC, KQ, lam=1e-3):
    M, sq = _middle(KC, KQ, lam)
    w, V = np.linalg.eigh((M + M.T) / 2)
    f = sq @ V[:, -1]
    return (f > np.median(f)).astype(int)

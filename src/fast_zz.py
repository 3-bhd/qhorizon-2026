"""Vectorized statevectors for the ZZ feature map (same circuit as qiskit's zz_feature_map).

One repetition of the ZZ map is H on every qubit followed by a diagonal phase:
  P(2 phi_i) on qubit i                    -> phase 2 phi_i      if bit i = 1
  CX(i,j) P(2 phi_ij) on j, CX(i,j)        -> phase 2 phi_ij     if bit i XOR bit j = 1
So |psi(x)> = (D(x) H^n)^reps |0...0>, with D(x) diagonal. We build D for all points at once.
Verified against qiskit Statevector to machine precision in tests (see experiments/check_fast_zz.py).
"""
import numpy as np


def _pairs(n, entanglement):
    if entanglement == "linear":
        return [(i, i + 1) for i in range(n - 1)]
    if entanglement == "full":
        return [(i, j) for i in range(n) for j in range(i + 1, n)]
    raise ValueError(entanglement)


def zz_statevectors(X, reps=2, entanglement="linear", data_map=None):
    """X: (m, n) data (already scaled). Returns (m, 2**n) complex statevectors."""
    m, n = X.shape
    idx = np.arange(2 ** n)
    bits = ((idx[:, None] >> np.arange(n)) & 1).astype(float)  # qubit i = bit i (little-endian)
    phase = X @ bits.T  # sum_i phi_i * b_i, shape (m, 2**n)
    for i, j in _pairs(n, entanglement):
        if data_map == "xy":
            phij = X[:, i] * X[:, j]
        else:
            phij = (np.pi - X[:, i]) * (np.pi - X[:, j])
        phase += phij[:, None] * np.logical_xor(bits[:, i], bits[:, j])[None, :]
    D = np.exp(2j * phase)
    H1 = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
    Hn = H1
    for _ in range(n - 1):
        Hn = np.kron(Hn, H1)
    psi = np.zeros((m, 2 ** n), complex); psi[:, 0] = 1
    for _ in range(reps):
        psi = (psi @ Hn.T) * D
    return psi

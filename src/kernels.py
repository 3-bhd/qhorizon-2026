"""Quantum and classical kernels (decisions D5, D6, D8).

Quantum kernels are fidelity kernels K(x, x') = |<phi(x')|phi(x)>|^2. We simulate the
feature-map circuit once per data point to get its statevector, then take inner products.
This equals the compute-uncompute circuit U(x')^dagger U(x) measured in |0...0>, with exact
(infinite-shot) probabilities.
"""
import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import zz_feature_map
from qiskit.quantum_info import Statevector


def angle_feature_map(n: int) -> QuantumCircuit:
    """RX(x_i) on qubit i. No entanglement: the kernel is prod_i cos^2((x_i - x'_i)/2)."""
    from qiskit.circuit import ParameterVector
    x = ParameterVector("x", n)
    qc = QuantumCircuit(n)
    for i in range(n):
        qc.rx(x[i], i)
    return qc


def _xy_map(x):
    """Plain product data map: phi(x_i) = x_i, phi(x_i, x_j) = x_i * x_j."""
    out = x[0]
    for v in x[1:]:
        out = out * v
    return out


def make_feature_map(kind: str, n: int, reps: int = 2, data_map=None,
                     entanglement: str = "linear") -> QuantumCircuit:
    """kind 'zz': Qiskit ZZ map. data_map None keeps Qiskit's default (pi - x_i)(pi - x_j)
    pair phase; data_map 'xy' uses x_i * x_j instead. kind 'angle': RX(x_i), no entanglement."""
    if kind == "zz":
        return zz_feature_map(n, reps=reps, entanglement=entanglement,
                              data_map_func=_xy_map if data_map == "xy" else None)
    if kind == "angle":
        return angle_feature_map(n)
    raise ValueError(kind)


def statevectors(feature_map: QuantumCircuit, X: np.ndarray) -> np.ndarray:
    """One statevector per row of X, shape (len(X), 2**n)."""
    params = list(feature_map.parameters)  # Qiskit sorts ParameterVector entries by index
    return np.array([Statevector(feature_map.assign_parameters(dict(zip(params, x)))).data
                     for x in X])


def fidelity_kernel(SA: np.ndarray, SB: np.ndarray) -> np.ndarray:
    """K[i, j] = |<SB_j | SA_i>|^2."""
    return np.abs(SA @ SB.conj().T) ** 2


def classical_twin_kernel(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Closed form of the angle-encoding kernel, computed classically."""
    d = A[:, None, :] - B[None, :, :]
    return np.prod(np.cos(d / 2) ** 2, axis=2)

"""Variational quantum classifier (decision D5), exact statevector simulation.

Circuit: angle encoding RX(s * x_i) on each qubit, then a trainable real_amplitudes ansatz
(RY layers + linear CNOTs). Readout: <Z> on qubit 0, mapped to P(attack) = (1 - <Z>) / 2.
Loss: binary cross-entropy. Optimizer: L-BFGS-B (scipy), finite-difference gradients.
"""
import numpy as np
from qiskit.circuit.library import real_amplitudes
from qiskit.quantum_info import Operator
from scipy.optimize import minimize

from .kernels import make_feature_map, statevectors


class VQC:
    def __init__(self, n_qubits=8, reps=2, scale=1.0, maxiter=150, seed=0, init_range=0.1):
        self.n, self.reps, self.scale, self.maxiter, self.seed = n_qubits, reps, scale, maxiter, seed
        self.init_range = init_range  # initial parameters drawn uniformly from [-init_range, init_range]
        self.ansatz = real_amplitudes(n_qubits, reps=reps, entanglement="linear")
        self.fm = make_feature_map("angle", n_qubits)
        # Z on qubit 0 (Qiskit is little-endian: qubit 0 is the lowest bit of the basis index)
        self.z0 = np.where(np.arange(2 ** n_qubits) & 1, -1.0, 1.0)

    def _expect_z(self, S, theta):
        U = Operator(self.ansatz.assign_parameters(theta)).data
        out = S @ U.T
        return (np.abs(out) ** 2) @ self.z0

    def _proba(self, S, theta):
        return np.clip((1 - self._expect_z(S, theta)) / 2, 1e-7, 1 - 1e-7)

    def fit(self, X, y):
        S = statevectors(self.fm, self.scale * X)
        rng = np.random.default_rng(self.seed)
        theta0 = rng.uniform(-self.init_range, self.init_range, self.ansatz.num_parameters)
        def loss(t):
            p = self._proba(S, t)
            return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
        self.res_ = minimize(loss, theta0, method="L-BFGS-B", options={"maxiter": self.maxiter})
        self.theta_ = self.res_.x
        return self

    def predict_proba(self, X):
        return self._proba(statevectors(self.fm, self.scale * X), self.theta_)

    def predict(self, X):
        return (self.predict_proba(X) > 0.5).astype(int)

    def score(self, X, y):
        return float((self.predict(X) == y).mean())

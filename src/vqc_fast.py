"""Same VQC as src/vqc.py (RX angle encoding + qiskit real_amplitudes, linear CNOTs, <Z_0> readout, BCE loss),
simulated directly in NumPy with exact gradients by adjoint differentiation (one forward and one backward pass
per gradient, instead of finite differences). Checked against src/vqc.py (outputs) and against central finite
differences (gradients) in experiments/check_vqc_fast.py.
"""
import numpy as np
from scipy.optimize import minimize


def angle_states(X):
    """Product states of RX(x_i)|0>: per qubit [cos(x/2), -i sin(x/2)]; qubit i = bit i (little-endian)."""
    m, n = X.shape
    psi = np.ones((m, 1), complex)
    for i in range(n):  # build from qubit 0 upward: new qubit becomes the most significant bit
        q = np.stack([np.cos(X[:, i] / 2), -1j * np.sin(X[:, i] / 2)], axis=1)  # (m, 2)
        psi = (q[:, :, None] * psi[:, None, :]).reshape(m, -1)
    return psi


class FastVQC:
    def __init__(self, n_qubits=8, reps=4, scale=1.0, maxiter=150, seed=0, init_range=0.1):
        self.n, self.reps, self.scale, self.maxiter, self.seed, self.init_range = n_qubits, reps, scale, maxiter, seed, init_range
        self.num_parameters = n_qubits * (reps + 1)
        self.z0 = np.where(np.arange(2 ** n_qubits) & 1, -1.0, 1.0)
        # gate list in circuit order: ("ry", qubit, param_index) or ("cx", control, target)
        g = []
        for r in range(reps):
            g += [("ry", q, r * n_qubits + q) for q in range(n_qubits)]
            g += [("cx", q, q + 1) for q in range(n_qubits - 1)]
        g += [("ry", q, reps * n_qubits + q) for q in range(n_qubits)]
        self.gates = g

    # --- gate application on a batch of states, shape (m, 2**n) ---
    def _axis(self, q):
        return self.n - q  # tensor axis of qubit q after reshape to (m, 2, ..., 2)

    def _apply_1q(self, psi, M, q):
        t = psi.reshape((len(psi),) + (2,) * self.n)
        t = np.moveaxis(np.tensordot(M, t, axes=([1], [self._axis(q)])), 0, self._axis(q))
        return t.reshape(len(psi), -1)

    def _apply_cx(self, psi, c, tq):
        t = psi.reshape((len(psi),) + (2,) * self.n).copy()
        ac, at = self._axis(c), self._axis(tq)
        sl1 = [slice(None)] * (self.n + 1); sl1[ac] = 1
        sub = t[tuple(sl1)]  # control = 1 slice; target axis index shifts by one if after control axis
        at_sub = at - 1 if at > ac else at
        t[tuple(sl1)] = np.flip(sub, axis=at_sub)
        return t.reshape(len(psi), -1)

    @staticmethod
    def _ry(th):
        c, s = np.cos(th / 2), np.sin(th / 2)
        return np.array([[c, -s], [s, c]])

    @staticmethod
    def _dry(th):
        c, s = np.cos(th / 2), np.sin(th / 2)
        return 0.5 * np.array([[-s, -c], [c, -s]])

    def _forward(self, psi, theta):
        for g in self.gates:
            psi = self._apply_1q(psi, self._ry(theta[g[2]]), g[1]) if g[0] == "ry" else self._apply_cx(psi, g[1], g[2])
        return psi

    def expect_z(self, psi, theta):
        return (np.abs(self._forward(psi, theta)) ** 2) @ self.z0

    def _loss_grad(self, theta, psi, y):
        phi = self._forward(psi, theta)
        E = (np.abs(phi) ** 2) @ self.z0
        p_raw = (1 - E) / 2
        p = np.clip(p_raw, 1e-7, 1 - 1e-7)
        loss = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
        dL_dp = -(y / p - (1 - y) / (1 - p)) / len(y)
        dL_dp[(p_raw <= 1e-7) | (p_raw >= 1 - 1e-7)] = 0.0  # clipped points have zero gradient
        dL_dE = -0.5 * dL_dp
        lam = dL_dE[:, None] * (phi * self.z0[None, :])
        grad = np.zeros(self.num_parameters)
        for g in reversed(self.gates):
            if g[0] == "ry":
                th, q = theta[g[2]], g[1]
                Rinv = self._ry(-th)
                phi = self._apply_1q(phi, Rinv, q)  # state before this gate
                grad[g[2]] = 2 * np.real(np.sum(lam.conj() * self._apply_1q(phi, self._dry(th), q)))
                lam = self._apply_1q(lam, Rinv, q)
            else:
                phi = self._apply_cx(phi, g[1], g[2]); lam = self._apply_cx(lam, g[1], g[2])
        return loss, grad

    def fit(self, X, y):
        psi = angle_states(self.scale * X)
        rng = np.random.default_rng(self.seed)
        theta0 = rng.uniform(-self.init_range, self.init_range, self.num_parameters)
        self.res_ = minimize(self._loss_grad, theta0, args=(psi, y), jac=True, method="L-BFGS-B",
                             options={"maxiter": self.maxiter})
        self.theta_ = self.res_.x
        return self

    def predict_proba(self, X, chunk=4000):
        out = [np.clip((1 - self.expect_z(angle_states(self.scale * X[i:i + chunk]), self.theta_)) / 2, 1e-7, 1 - 1e-7)
               for i in range(0, len(X), chunk)]
        return np.concatenate(out)

    def predict(self, X):
        return (self.predict_proba(X) > 0.5).astype(int)

    def score(self, X, y):
        return float((self.predict(X) == y).mean())

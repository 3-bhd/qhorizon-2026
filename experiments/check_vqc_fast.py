"""Checks src/vqc_fast.py against src/vqc.py: encoding states, outputs, exact gradient vs finite differences, speed."""
import sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.vqc import VQC
from src.vqc_fast import FastVQC, angle_states
from src.kernels import statevectors

rng = np.random.default_rng(3)
for reps in [1, 2, 4]:
    X = rng.uniform(-3, 3, size=(40, 8))
    slow, fast = VQC(8, reps, 1.0), FastVQC(8, reps, 1.0)
    th = rng.uniform(-np.pi, np.pi, fast.num_parameters)
    S = statevectors(slow.fm, X)
    d_state = np.abs(np.abs(np.sum(S.conj() * angle_states(X), axis=1)) - 1).max()
    d_out = np.abs(slow._expect_z(S, th) - fast.expect_z(angle_states(X), th)).max()
    y = rng.integers(0, 2, 40).astype(float)
    loss, g = fast._loss_grad(th, angle_states(X), y)
    h, gn = 1e-6, np.zeros_like(th)
    for j in range(len(th)):
        e = np.zeros_like(th); e[j] = h
        gn[j] = (fast._loss_grad(th + e, angle_states(X), y)[0] - fast._loss_grad(th - e, angle_states(X), y)[0]) / (2 * h)
    print(f"reps {reps}: states {d_state:.1e} | outputs vs qiskit VQC {d_out:.1e} | "
          f"gradient vs finite differences {np.abs(g - gn).max():.1e} (grad scale {np.abs(g).max():.2f})")
X = rng.normal(size=(500, 8)); y = rng.integers(0, 2, 500).astype(float)
f = FastVQC(8, 4, 1.0); psi = angle_states(X); th = rng.uniform(-0.1, 0.1, f.num_parameters)
t = time.time()
for _ in range(10): f._loss_grad(th, psi, y)
print(f"one exact loss+gradient on 500 points: {(time.time() - t) / 10 * 1000:.0f} ms")

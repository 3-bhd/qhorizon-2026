"""Check src/fast_zz.py against qiskit's zz_feature_map + Statevector (kernel entries and states up to phase)."""
import sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.kernels import make_feature_map, statevectors, fidelity_kernel
from src.fast_zz import zz_statevectors

rng = np.random.default_rng(7)
worst = 0.0
for n in [2, 4, 8, 10]:
    X = rng.normal(size=(20, n)) * 0.7
    for ent in ["linear", "full"]:
        for reps in [1, 2, 3]:
            for dmap in [None, "xy"]:
                Sq = statevectors(make_feature_map("zz", n, reps=reps, data_map=dmap, entanglement=ent), X)
                Sf = zz_statevectors(X, reps, ent, dmap)
                overlap = np.abs(np.sum(Sq.conj() * Sf, axis=1))  # 1 means equal up to global phase
                kdiff = np.abs(fidelity_kernel(Sq, Sq) - fidelity_kernel(Sf, Sf)).max()
                worst = max(worst, kdiff, np.abs(1 - overlap).max())
print(f"worst deviation over 48 configurations: {worst:.2e}")
X = rng.normal(size=(22544, 8)) * 0.1
t = time.time(); zz_statevectors(X, 2, "full"); tf = time.time() - t
t = time.time(); statevectors(make_feature_map("zz", 8, entanglement="full"), X[:1000]); tq = (time.time() - t) * 22.544
print(f"22,544 states, 8 qubits, full: fast {tf:.1f}s vs qiskit ~{tq:.0f}s (extrapolated)")

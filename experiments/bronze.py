"""Bronze: one seed, 500 training points, 8 qubits, untuned defaults, scored on full KDDTest+."""
import sys, time
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.svm import SVC

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.data import load, tag_unseen, balanced_subsample, make_preprocessor
from src.kernels import make_feature_map, statevectors, fidelity_kernel, classical_twin_kernel

SEED, N_TRAIN, N_QUBITS = 0, 500, 8
SCALE = 0.5  # provisional quantum feature scale (radians per standard deviation); tuned in Silver

train_full, test = load("KDDTrain+"), load("KDDTest+")
unseen = tag_unseen(test, train_full).values
tr = balanced_subsample(train_full, N_TRAIN, SEED)
prep = make_preprocessor(N_QUBITS).fit(tr)
Xtr, Xte = prep.transform(tr), prep.transform(test)
ytr, yte = tr["y"].values, test["y"].values
print(f"PCA explained variance (8 comps): {prep.named_steps['pca'].explained_variance_ratio_.sum():.3f}")

def report(name, pred, secs):
    normal = yte == 0
    print(f"{name:<22} acc {accuracy_score(yte, pred):.3f}  F1 {f1_score(yte, pred):.3f}  "
          f"attack recall {recall_score(yte, pred):.3f}  unseen recall {pred[unseen].mean():.3f}  "
          f"seen recall {pred[(yte == 1) & ~unseen].mean():.3f}  false alarm {pred[normal].mean():.3f}  ({secs:.1f}s)")

for kind in ["zz", "angle"]:
    t = time.time()
    fm = make_feature_map(kind, N_QUBITS)
    Str, Ste = statevectors(fm, SCALE * Xtr), statevectors(fm, SCALE * Xte)
    Ktr, Kte = fidelity_kernel(Str, Str), fidelity_kernel(Ste, Str)
    off = Ktr[~np.eye(len(Ktr), dtype=bool)]
    clf = SVC(kernel="precomputed", C=1.0).fit(Ktr, ytr)
    report(f"quantum {kind} kernel", clf.predict(Kte), time.time() - t)
    print(f"{'':<22} train kernel off-diagonal mean {off.mean():.3f}, median {np.median(off):.3f}")

t = time.time()
Ktw = classical_twin_kernel(SCALE * Xtr, SCALE * Xtr)
clf = SVC(kernel="precomputed", C=1.0).fit(Ktw, ytr)
report("classical twin", clf.predict(classical_twin_kernel(SCALE * Xte, SCALE * Xtr)), time.time() - t)

t = time.time(); report("RBF SVM", SVC(C=1.0).fit(Xtr, ytr).predict(Xte), time.time() - t)
t = time.time(); report("logistic regression", LogisticRegression(max_iter=2000).fit(Xtr, ytr).predict(Xte), time.time() - t)

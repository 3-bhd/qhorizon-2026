"""VQC with a reduced, disclosed tuning budget (approved option 1).

Tuned on seed 0 only: 4 settings (reps in {2, 4} x scale in {0.3, 1.0}), 3-fold CV.
The chosen setting is then fixed for seeds 0 to 4 and scored on full KDDTest+.
This is less tuning than the kernel models got (25 settings, 5-fold, every seed),
so VQC numbers are a lower bound.
"""
import json, sys, time
from itertools import product
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.data import load, tag_unseen, balanced_subsample, make_preprocessor
from src.vqc import VQC

SEEDS, N_TRAIN, N_QUBITS = [0, 1, 2, 3, 4], 500, 8
GRID = list(product([2, 4], [0.3, 1.0]))  # (reps, scale)

train_full, test = load("KDDTrain+"), load("KDDTest+")
yte = test["y"].values
unseen = tag_unseen(test, train_full).values
seen = (yte == 1) & ~unseen


def data(seed):
    tr = balanced_subsample(train_full, N_TRAIN, seed)
    prep = make_preprocessor(N_QUBITS).fit(tr)
    return prep.transform(tr), tr["y"].values, prep.transform(test)


# Tuning on seed 0
Xtr, ytr, _ = data(0)
folds = list(StratifiedKFold(3, shuffle=True, random_state=0).split(Xtr, ytr))
cv = {}
for reps, s in GRID:
    t = time.time()
    cv[(reps, s)] = float(np.mean([VQC(N_QUBITS, reps, s, seed=0).fit(Xtr[a], ytr[a]).score(Xtr[b], ytr[b])
                                   for a, b in folds]))
    print(f"CV reps={reps} scale={s}: {cv[(reps, s)]:.3f} ({time.time() - t:.0f}s)", flush=True)
reps, s = max(cv, key=cv.get)
print(f"chosen: reps={reps}, scale={s}", flush=True)

rows = []
for seed in SEEDS:
    t = time.time()
    Xtr, ytr, Xte = data(seed)
    m = VQC(N_QUBITS, reps, s, seed=seed).fit(Xtr, ytr)
    pred = m.predict(Xte)
    rows.append(dict(seed=seed, model="quantum VQC (reduced tuning)", params=json.dumps({"reps": reps, "scale": s}),
                     train_acc=m.score(Xtr, ytr), iters=int(m.res_.nit),
                     acc=accuracy_score(yte, pred), f1=f1_score(yte, pred), attack_recall=pred[yte == 1].mean(),
                     unseen_recall=pred[unseen].mean(), seen_recall=pred[seen].mean(), false_alarm=pred[yte == 0].mean()))
    print(f"seed {seed}: {rows[-1]} ({time.time() - t:.0f}s)", flush=True)

df = pd.DataFrame(rows)
df.to_csv(ROOT / "results" / "vqc_runs.csv", index=False)
pd.DataFrame([{"reps": r, "scale": sc, "cv_acc": v} for (r, sc), v in cv.items()]).to_csv(
    ROOT / "results" / "vqc_tuning_seed0.csv", index=False)
num = ["train_acc", "acc", "f1", "attack_recall", "unseen_recall", "seen_recall", "false_alarm"]
print(df[num].agg(["mean", "std"]).round(3))

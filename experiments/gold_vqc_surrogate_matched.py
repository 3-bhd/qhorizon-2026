"""Classical surrogate restricted to the SAME features the VQC actually sees (after the light-cone finding).

For k in {2, 4, 6}: the k-qubit VQC (results/gold_vqc_full_budget_0_1_2_3_4_q{k}.csv) sees the first k PCA features.
Its output is exactly a linear model on the 3^k products of {1, cos(s x_i), sin(s x_i)} (proved in
gold_vqc_surrogate.py). Surrogate: L2 logistic regression on those 3^k features, tuned with the same 25-setting budget
(5 scales x 5 values of C, 5-fold CV), same 5 seeds and 500 training rows. Scored like every model (src/pipeline.Evaluator).
"""
import sys, time
from itertools import product
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.data import load, tag_unseen
from src.pipeline import Evaluator, split
from src.surrogate import trig_features

GRID = list(product([0.3, 0.6, 1.0, 1.5, 2.0], list(np.logspace(-3, 3, 5))))
train_full, test = load("KDDTrain+"), load("KDDTest+")
OUTDIR = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results"
OUTDIR.mkdir(parents=True, exist_ok=True)
evaluate = Evaluator(test, tag_unseen(test, train_full))
rows = []
for k in [2, 4, 6]:
    for seed in range(5):
        t = time.time()
        Xtr, ytr, Xte = split(train_full, test, seed, n_qubits=k)
        folds = list(StratifiedKFold(5, shuffle=True, random_state=seed).split(Xtr, ytr))
        best = (-1, None)
        for s, C in GRID:
            F = trig_features(s * Xtr)
            sc = np.mean([LogisticRegression(C=C, max_iter=5000).fit(F[a], ytr[a]).score(F[b], ytr[b]) for a, b in folds])
            if sc > best[0]:
                best = (sc, (s, C))
        s, C = best[1]
        m = LogisticRegression(C=C, max_iter=5000).fit(trig_features(s * Xtr), ytr)
        score = m.decision_function(trig_features(s * Xte))
        rows.append(dict(k=k, seed=seed, model="classical surrogate (matched features)", scale=s, C=C, cv_acc=best[0],
                         **evaluate(score, (score > 0).astype(int))))
        print(f"k={k} seed {seed}: scale {s} C {C:.3g} u5={rows[-1]['unseen_recall_fa5']:.3f} acc={rows[-1]['acc']:.3f} ({time.time() - t:.0f}s)", flush=True)
S = pd.DataFrame(rows)
S.to_csv(OUTDIR / "gold_vqc_surrogate_matched_runs.csv", index=False)

out = []
for k in [2, 4, 6]:
    v = pd.read_csv(ROOT / "results" / f"gold_vqc_full_budget_0_1_2_3_4_q{k}.csv").set_index("seed")
    s = S[S.k == k].set_index("seed")
    for col in ["unseen_recall_fa5", "unseen_recall_fa1", "auc_unseen", "acc"]:
        out.append(dict(k=k, metric=col, vqc=v[col].mean(), surrogate=s[col].mean(),
                        vqc_higher=f"{(v[col] > s[col]).sum()}/5", diffs=list((v[col] - s[col]).round(3))))
pd.set_option("display.width", 200)
print(pd.DataFrame(out).round(3).to_string(index=False))

"""Close two fairness gaps with the same 25-setting, 5-fold CV budget every other model got (5 seeds, 500 rows, 8 PCA features):
  (2) random forest (max_depth x min_samples_leaf, 300 trees) and gradient boosting (learning_rate x max_leaf_nodes),
      previously run with defaults;
  (3) the VQC's classical surrogate (L2 logistic regression on the 3^8 trig features), now tuned over the same 5 scales
      as the full-budget VQC x 5 values of C (previously scale fixed at 1.0, 25 values of C).
Scored with src/pipeline.Evaluator (thresholds for *_fa5 / *_fa1 set on test normal traffic, as in the main comparison).
"""
import sys, time
from itertools import product
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.data import load, tag_unseen
from src.pipeline import Evaluator, split

from src.surrogate import trig_features

RF_GRID = list(product([None, 4, 8, 16, 32], [1, 2, 5, 10, 20]))
GB_GRID = list(product([0.01, 0.03, 0.1, 0.3, 1.0], [7, 15, 31, 63, 127]))
SUR_GRID = list(product([0.3, 0.6, 1.0, 1.5, 2.0], list(np.logspace(-3, 3, 5))))

train_full, test = load("KDDTrain+"), load("KDDTest+")
evaluate = Evaluator(test, tag_unseen(test, train_full))
rows = []


def tune(make, grid, X, y, folds, feats=None):
    best = (-1, None)
    for g in grid:
        Xg = feats(X, g) if feats else X
        s = np.mean([make(g).fit(Xg[a], y[a]).score(Xg[b], y[b]) for a, b in folds])
        if s > best[0]:
            best = (s, g)
    return best


for seed in range(5):
    t0 = time.time()
    Xtr, ytr, Xte = split(train_full, test, seed)
    folds = list(StratifiedKFold(5, shuffle=True, random_state=seed).split(Xtr, ytr))
    for name, make, grid in [
        ("random forest (tuned)", lambda g: RandomForestClassifier(300, max_depth=g[0], min_samples_leaf=g[1], random_state=seed, n_jobs=1), RF_GRID),
        ("gradient boosting (tuned)", lambda g: HistGradientBoostingClassifier(learning_rate=g[0], max_leaf_nodes=g[1], random_state=seed), GB_GRID)]:
        cv, g = tune(make, grid, Xtr, ytr, folds)
        m = make(g).fit(Xtr, ytr)
        rows.append(dict(seed=seed, model=name, params=str(g), cv_acc=cv, **evaluate(m.predict_proba(Xte)[:, 1], m.predict(Xte))))
    feats = lambda X, g: trig_features(g[0] * X)
    make = lambda g: LogisticRegression(C=g[1], max_iter=5000)
    cv, g = tune(make, SUR_GRID, Xtr, ytr, folds, feats)
    m = make(g).fit(feats(Xtr, g), ytr)
    sc = np.concatenate([m.decision_function(trig_features(g[0] * Xte[i:i + 4000])) for i in range(0, len(Xte), 4000)])
    rows.append(dict(seed=seed, model="classical surrogate of VQC (tuned scale x C)", params=str(g), cv_acc=cv,
                     **evaluate(sc, (sc > 0).astype(int))))
    print(f"seed {seed} done ({time.time() - t0:.0f}s): " +
          ", ".join(f"{r['model']} u5={r['unseen_recall_fa5']:.3f} acc={r['acc']:.3f}" for r in rows[-3:]), flush=True)

df = pd.DataFrame(rows)
df.to_csv(ROOT / "results" / "gold_fairness_extras_runs.csv", index=False)
pd.set_option("display.width", 220)
print(df.groupby("model", sort=False)[["acc", "f1", "auc", "auc_unseen", "seen_recall_fa5", "unseen_recall_fa5", "unseen_recall_fa1"]]
      .agg(["mean", "std"]).round(3).to_string())
print(df[["seed", "model", "params"]].to_string(index=False))

"""Revisit item 2: thresholds set WITHOUT any test data.

Each model's threshold = 95th percentile of its scores on 5,000 held-out NORMAL rows of KDDTrain+ (not in that seed's
500-point subsample; same rows as gold_vqc_full_budget.py). Reported on KDDTest+: recall on seen and unseen attacks
and the false-alarm rate that actually results on test (it will not be exactly 5% because of the train/test shift).
Kernel models, logistic regression and references are re-tuned with the identical protocol (src/pipeline.py);
the VQC uses the saved full-budget scores. Usage: python gold_threshold_from_train.py [output_dir]
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.data import load, tag_unseen, balanced_subsample, make_preprocessor
from src.pipeline import KERNEL_MODELS, LR_C_GRID, cv_select, kernel_pair

train_full, test = load("KDDTrain+"), load("KDDTest+")
OUTDIR = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results"
OUTDIR.mkdir(parents=True, exist_ok=True)
yte = test["y"].values
unseen = tag_unseen(test, train_full).values
seen, normal = (yte == 1) & ~unseen, yte == 0


def row(seed, model, s_test, s_hold):
    thr = np.quantile(s_hold, 0.95)
    p = s_test > thr
    return dict(seed=seed, model=model, test_false_alarm=p[normal].mean(), seen_recall=p[seen].mean(),
                unseen_recall=p[unseen].mean(), holdout_false_alarm=(s_hold > thr).mean())


rows = []
for seed in range(5):
    tr = balanced_subsample(train_full, 500, seed)
    prep = make_preprocessor(8).fit(tr)
    Xtr, ytr, Xte = prep.transform(tr), tr["y"].values, prep.transform(test)
    pool = train_full.drop(index=tr.index)
    Xho = prep.transform(pool[pool.y == 0].sample(5000, random_state=seed))
    folds = list(StratifiedKFold(5, shuffle=True, random_state=seed).split(Xtr, ytr))
    for name, cfg in KERNEL_MODELS.items():
        kw = {"dmap": cfg["dmap"]} if cfg["kind"] == "zz" else {}
        v, C, _ = cv_select(cfg["kind"], Xtr, ytr, folds, **kw)
        Ktr, Kte = kernel_pair(cfg["kind"], v, Xtr, Xte, **kw)
        _, Kho = kernel_pair(cfg["kind"], v, Xtr, Xho, **kw)
        clf = SVC(kernel="precomputed", C=C).fit(Ktr, ytr)
        rows.append(row(seed, name, clf.decision_function(Kte), clf.decision_function(Kho)))
    cv = {C: np.mean([LogisticRegression(C=C, max_iter=5000).fit(Xtr[a], ytr[a]).score(Xtr[b], ytr[b]) for a, b in folds])
          for C in LR_C_GRID}
    lr = LogisticRegression(C=max(cv, key=cv.get), max_iter=5000).fit(Xtr, ytr)
    rows.append(row(seed, "logistic regression", lr.decision_function(Xte), lr.decision_function(Xho)))
    for name, m in [("ref: random forest (same 500 points)", RandomForestClassifier(300, random_state=seed, n_jobs=-1)),
                    ("ref: gradient boosting (same 500 points)", HistGradientBoostingClassifier(random_state=seed))]:
        m.fit(Xtr, ytr)
        rows.append(row(seed, name, m.predict_proba(Xte)[:, 1], m.predict_proba(Xho)[:, 1]))
    f_t, f_h = ROOT / "results" / "scores" / f"vqc_fullbudget__seed{seed}.npy", ROOT / "results" / "scores" / f"vqc_fullbudget__holdout_normals__seed{seed}.npy"
    if not (f_t.exists() and f_h.exists()):
        raise FileNotFoundError(f"missing saved VQC scores {f_t.name} / {f_h.name}: they ship in results/scores/, or run gold_vqc_full_budget.py")
    rows.append(row(seed, "quantum VQC (full budget)", np.load(f_t), np.load(f_h)))
    print(f"seed {seed} done", flush=True)

df = pd.DataFrame(rows)
df.to_csv(OUTDIR / "gold_threshold_from_train_runs.csv", index=False)
pd.set_option("display.width", 200)
print(df.groupby("model", sort=False)[["test_false_alarm", "seen_recall", "unseen_recall", "holdout_false_alarm"]]
      .agg(["mean", "std"]).round(3).sort_values(("unseen_recall", "mean"), ascending=False).to_string())

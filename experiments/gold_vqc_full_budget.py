"""VQC with the SAME tuning budget as the kernel models (revisit item 1).

Every seed: 25 settings (reps in {1..5} x scale in {0.3, 0.6, 1.0, 1.5, 2.0}) x 5-fold CV on the 500 training points
(first maximum wins), refit, score on full KDDTest+. Exact gradients (src/vqc_fast.py, checked against src/vqc.py).
Also scores 5,000 held-out NORMAL rows from KDDTrain+ (not in the subsample) for training-based thresholds (item 2).
Usage: python gold_vqc_full_budget.py <comma-separated seeds> [n_qubits, default 8]
"""
import json, sys, time
from itertools import product
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.data import load, tag_unseen, balanced_subsample, make_preprocessor
from src.pipeline import Evaluator
from src.vqc_fast import FastVQC

SEEDS = [int(s) for s in sys.argv[1].split(",")]
NQ = int(sys.argv[2]) if len(sys.argv) > 2 else 8
GRID = list(product([1, 2, 3, 4, 5], [0.3, 0.6, 1.0, 1.5, 2.0]))
OUT = ROOT / "results" / "scores"

train_full, test = load("KDDTrain+"), load("KDDTest+")
evaluate = Evaluator(test, tag_unseen(test, train_full))
rows, cvrows = [], []
for seed in SEEDS:
    t0 = time.time()
    tr = balanced_subsample(train_full, 500, seed)
    prep = make_preprocessor(NQ).fit(tr)
    Xtr, ytr, Xte = prep.transform(tr), tr["y"].values, prep.transform(test)
    pool = train_full.drop(index=tr.index)
    hold = pool[pool.y == 0].sample(5000, random_state=seed)
    Xho = prep.transform(hold)
    folds = list(StratifiedKFold(5, shuffle=True, random_state=seed).split(Xtr, ytr))
    best = (-1, None)
    for reps, s in GRID:
        sc = float(np.mean([FastVQC(NQ, reps, s, seed=seed).fit(Xtr[a], ytr[a]).score(Xtr[b], ytr[b]) for a, b in folds]))
        cvrows.append(dict(seed=seed, n_qubits=NQ, reps=reps, scale=s, cv_acc=sc))
        if sc > best[0]:
            best = (sc, (reps, s))
    reps, s = best[1]
    m = FastVQC(NQ, reps, s, seed=seed).fit(Xtr, ytr)
    score = m.predict_proba(Xte)
    np.save(OUT / f"vqc_fullbudget{"" if NQ == 8 else f"_q{NQ}"}__seed{seed}.npy", score)
    np.save(OUT / f"vqc_fullbudget{"" if NQ == 8 else f"_q{NQ}"}__holdout_normals__seed{seed}.npy", m.predict_proba(Xho))
    rows.append(dict(seed=seed, n_qubits=NQ, model="quantum VQC (full budget)", params=json.dumps({"reps": reps, "scale": s}),
                     cv_acc=best[0], train_acc=m.score(Xtr, ytr), iters=int(m.res_.nit),
                     **evaluate(score, (score > 0.5).astype(int))))
    print(f"seed {seed}: chosen reps={reps} scale={s} cv={best[0]:.3f} unseen@5%FA={rows[-1]['unseen_recall_fa5']:.3f} "
          f"acc={rows[-1]['acc']:.3f} ({time.time() - t0:.0f}s)", flush=True)
tag = "_".join(map(str, SEEDS)) + ("" if NQ == 8 else f"_q{NQ}")
pd.DataFrame(rows).to_csv(ROOT / "results" / f"gold_vqc_full_budget_{tag}.csv", index=False)
pd.DataFrame(cvrows).to_csv(ROOT / "results" / f"gold_vqc_full_budget_cv_{tag}.csv", index=False)

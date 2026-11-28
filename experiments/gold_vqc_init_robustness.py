"""VQC robustness to the random starting point of its parameters.

Same data seeds 0 to 4, same setting (reps 4, scale 1.0), 3 new initialization seeds per data seed
(the original runs used init seed = data seed). Scored like gold_fa: AUC and recall at 5% / 1% false alarm.
Usage: python gold_vqc_init_robustness.py <comma-separated data seeds>
"""
import json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.data import load, tag_unseen, balanced_subsample, make_preprocessor
from src.vqc import VQC

DATA_SEEDS = [int(s) for s in sys.argv[1].split(",")]
INIT_RANGE = float(sys.argv[2]) if len(sys.argv) > 2 else 0.1  # 0.1 = original; np.pi = wide
INIT_SEEDS = [101, 202, 303] if INIT_RANGE == 0.1 else [404, 505]
p = json.loads(pd.read_csv(ROOT / "results" / "vqc_runs.csv").params.iloc[0])

train_full, test = load("KDDTrain+"), load("KDDTest+")
yte = test["y"].values
unseen = tag_unseen(test, train_full).values
seen = (yte == 1) & ~unseen
normal = yte == 0
rows = []
for ds in DATA_SEEDS:
    tr = balanced_subsample(train_full, 500, ds)
    prep = make_preprocessor(8).fit(tr)
    Xtr, Xte, ytr = prep.transform(tr), prep.transform(test), tr["y"].values
    for init in INIT_SEEDS:
        t = time.time()
        m = VQC(8, p["reps"], p["scale"], seed=init, init_range=INIT_RANGE).fit(Xtr, ytr)
        s = m.predict_proba(Xte)
        row = dict(data_seed=ds, init_seed=init, init_range=INIT_RANGE, iters=int(m.res_.nit), train_acc=m.score(Xtr, ytr),
                   acc=float(((s > 0.5) == yte).mean()), auc_all=roc_auc_score(yte, s),
                   auc_unseen=roc_auc_score(yte[normal | unseen], s[normal | unseen]))
        for fa in [0.05, 0.01]:
            thr = np.quantile(s[normal], 1 - fa)
            row[f"seen_recall@FA{fa:g}"] = (s[seen] > thr).mean()
            row[f"unseen_recall@FA{fa:g}"] = (s[unseen] > thr).mean()
        rows.append(row)
        print(row, f"({time.time() - t:.0f}s)", flush=True)
pd.DataFrame(rows).to_csv(ROOT / "results" / f"gold_vqc_init{'_wide' if INIT_RANGE != 0.1 else ''}_{'_'.join(map(str, DATA_SEEDS))}.csv", index=False)

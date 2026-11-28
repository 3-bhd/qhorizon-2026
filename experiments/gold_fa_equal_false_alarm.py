"""Equal false-alarm comparison.

Every model is refit with exactly the hyperparameters chosen earlier (Silver v2 CV tuning, d2 alignment tuning,
VQC reduced tuning), on the same 5 seeds. From each model's continuous score we report:
  - ROC AUC on all of KDDTest+ and on unseen-type attacks vs normals (threshold-free)
  - recall on seen and unseen attacks when the threshold flags exactly 5% (and 1%) of test normal traffic.
    Thresholds are set on test normal traffic only (no attack labels used). This is an evaluation choice,
    disclosed in the report, not a tuning step.
Scores are saved to results/scores/ for reuse.
Usage: python gold_fa_equal_false_alarm.py [kernels|vqc]
"""
import json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.data import load, tag_unseen, balanced_subsample, make_preprocessor
from src.kernels import make_feature_map, statevectors, fidelity_kernel, classical_twin_kernel
from src.vqc import VQC

PART = sys.argv[1] if len(sys.argv) > 1 else "kernels"
SEEDS, N_TRAIN, N_QUBITS = [0, 1, 2, 3, 4], 500, 8
OUT = ROOT / "results" / "scores"; OUT.mkdir(exist_ok=True)
QK = {"quantum ZZ (pi-map)": ("zz", None), "quantum ZZ (xy-map)": ("zz", "xy"), "quantum angle": ("angle", None)}

train_full, test = load("KDDTrain+"), load("KDDTest+")
yte = test["y"].values
unseen = tag_unseen(test, train_full).values
seen = (yte == 1) & ~unseen
normal = yte == 0
silver = pd.read_csv(ROOT / "results" / "silver_runs.csv")
d2 = pd.read_csv(ROOT / "results" / "gold_d2_alignment_tuned_runs.csv")
vqc_params = json.loads(pd.read_csv(ROOT / "results" / "vqc_runs.csv").params.iloc[0])


def evaluate(seed, model, tuning, score):
    np.save(OUT / f"{model.replace(' ', '_').replace('(', '').replace(')', '')}__{tuning.split()[0]}__seed{seed}.npy", score)
    row = dict(seed=seed, model=model, tuning=tuning, auc_all=roc_auc_score(yte, score),
               auc_unseen=roc_auc_score(yte[normal | unseen], score[normal | unseen]),
               auc_seen=roc_auc_score(yte[normal | seen], score[normal | seen]))
    for fa in [0.05, 0.01]:
        thr = np.quantile(score[normal], 1 - fa)
        pred = score > thr
        row[f"seen_recall@FA{fa:g}"] = pred[seen].mean()
        row[f"unseen_recall@FA{fa:g}"] = pred[unseen].mean()
        row[f"actual_FA@{fa:g}"] = pred[normal].mean()
    return row


rows = []
for seed in SEEDS:
    t0 = time.time()
    tr = balanced_subsample(train_full, N_TRAIN, seed)
    prep = make_preprocessor(N_QUBITS).fit(tr)
    Xtr, Xte, ytr = prep.transform(tr), prep.transform(test), tr["y"].values
    if PART == "vqc":
        m = VQC(N_QUBITS, vqc_params["reps"], vqc_params["scale"], seed=seed).fit(Xtr, ytr)
        rows.append(evaluate(seed, "quantum VQC", "reduced tuning", m.predict_proba(Xte)))
        print(f"seed {seed} vqc {time.time() - t0:.0f}s", flush=True)
        continue
    for tuning, table in [("CV (Silver v2)", silver), ("alignment (d2)", d2)]:
        for name in list(QK) + ["classical twin", "RBF SVM"]:
            p = json.loads(table[(table.seed == seed) & (table.model == name)].params.iloc[0])
            v = p.get("setting", p.get("scale", p.get("gamma")))
            if name in QK:
                kind, dmap = QK[name]
                fm = make_feature_map(kind, N_QUBITS, data_map=dmap)
                Str = statevectors(fm, v * Xtr)
                Ktr, Kte = fidelity_kernel(Str, Str), fidelity_kernel(statevectors(fm, v * Xte), Str)
            elif name == "classical twin":
                Ktr, Kte = classical_twin_kernel(v * Xtr, v * Xtr), classical_twin_kernel(v * Xte, v * Xtr)
            else:
                Ktr, Kte = rbf_kernel(Xtr, gamma=v), rbf_kernel(Xte, Xtr, gamma=v)
            clf = SVC(kernel="precomputed", C=p["C"]).fit(Ktr, ytr)
            rows.append(evaluate(seed, name, tuning, clf.decision_function(Kte)))
    C = json.loads(silver[(silver.seed == seed) & (silver.model == "logistic regression")].params.iloc[0])["C"]
    rows.append(evaluate(seed, "logistic regression", "CV (Silver v2)",
                         LogisticRegression(C=C, max_iter=5000).fit(Xtr, ytr).decision_function(Xte)))
    for name, m in [("ref: random forest (same data)", RandomForestClassifier(300, random_state=seed, n_jobs=-1)),
                    ("ref: gradient boosting (same data)", HistGradientBoostingClassifier(random_state=seed))]:
        rows.append(evaluate(seed, name, "defaults", m.fit(Xtr, ytr).predict_proba(Xte)[:, 1]))
    print(f"seed {seed} kernels {time.time() - t0:.0f}s", flush=True)

pd.DataFrame(rows).to_csv(ROOT / "results" / f"gold_fa_{PART}_runs.csv", index=False)
print("done", flush=True)

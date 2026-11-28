"""VQC under shot noise at inference (the hardware cost check that H3 applies to the kernels).

On hardware, P(attack) = P(qubit 0 measures 1) is estimated from N shots: p_hat = Binomial(N, p) / N. We take the saved
exact test-set probabilities of the full-budget VQCs (8 qubits, and 2/4/6 qubits), sample p_hat (5 repeats per seed),
set the threshold so that 5% of test normal traffic is flagged (ties broken at random: p_hat is discrete), and report
unseen-attack recall and the false-alarm rate actually achieved. Training stays exact (a stated limitation).
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
import sys; sys.path.insert(0, str(ROOT))
from src.data import load, tag_unseen

train_full, test = load("KDDTrain+"), load("KDDTest+")
y = test["y"].values
unseen = tag_unseen(test, train_full).values
normal = y == 0
rows = []
for tag, label in [("", "VQC 8 qubits"), ("_q2", "VQC 2 qubits"), ("_q4", "VQC 4 qubits"), ("_q6", "VQC 6 qubits")]:
    for seed in range(5):
        p = np.load(ROOT / "results" / "scores" / f"vqc_fullbudget{tag}__seed{seed}.npy")
        for shots in ["exact", 100, 1000, 10000]:
            for rep in range(1 if shots == "exact" else 5):
                rng = np.random.default_rng(1000 * seed + rep)
                s = p if shots == "exact" else rng.binomial(shots, p) / shots
                s = s + rng.uniform(0, 1e-9, len(s))  # random tie-breaking for discrete estimates
                thr = np.quantile(s[normal], 0.95)
                pred = s > thr
                rows.append(dict(model=label, seed=seed, shots=str(shots), rep=rep, unseen_recall_fa5=pred[unseen].mean(),
                                 seen_recall_fa5=pred[(y == 1) & ~unseen].mean(), false_alarm=pred[normal].mean()))
df = pd.DataFrame(rows)
df.to_csv(ROOT / "results" / "gold_vqc_shots_runs.csv", index=False)
per_seed = df.groupby(["model", "shots", "seed"]).mean(numeric_only=True).reset_index()
summary = per_seed.groupby(["model", "shots"], sort=False)[["unseen_recall_fa5", "seen_recall_fa5", "false_alarm"]].agg(["mean", "std"]).round(3)
order = {"exact": 0, "10000": 1, "1000": 2, "100": 3}
summary = summary.reset_index().sort_values(["model", "shots"], key=lambda c: c.map(order) if c.name == "shots" else c).set_index(["model", "shots"])
summary.to_csv(ROOT / "results" / "gold_vqc_shots_summary.csv")
pd.set_option("display.width", 200)
print(summary.to_string())

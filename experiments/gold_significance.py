"""Paired significance tests for the claims in the report (seeds are the pairing unit).

Two-sided exact sign test (binomial, ties dropped) and two-sided paired t-test on per-seed differences.
Caveat: seeds share the same test set, so they are not fully independent replications; p-values are indicative.
With 5 seeds the smallest possible two-sided sign-test p is 0.0625; pooling the 3 feature counts (15 pairs) allows more.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import binomtest, ttest_rel

RES = Path(__file__).resolve().parent.parent / "results"
rows = []


def test(claim, a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    wins, losses = int((d > 0).sum()), int((d < 0).sum())
    p_sign = binomtest(wins, wins + losses, 0.5, alternative="two-sided").pvalue if wins + losses else 1.0
    p_t = ttest_rel(a, b).pvalue if len(a) > 1 and np.std(d) > 0 else float("nan")
    rows.append(dict(claim=claim, n=len(d), mean_a=a.mean(), mean_b=b.mean(), mean_diff=d.mean(),
                     a_higher=f"{wins}/{len(d)}", p_sign_2sided=p_sign, p_paired_t_2sided=p_t))


sil = pd.read_csv(RES / "silver_runs.csv").set_index(["model", "seed"])
fa = pd.read_csv(RES / "gold_fa_runs.csv"); fa = fa[fa.tuning != "alignment (d2)"].set_index(["model", "seed"])
fx = pd.read_csv(RES / "gold_fairness_extras_runs.csv").set_index(["model", "seed"])
v8 = pd.read_csv(RES / "gold_vqc_full_budget_runs.csv").set_index("seed")
S = range(5)

# H1: accuracy ties (we expect large p)
for m in ["quantum ZZ (pi-map)", "quantum ZZ (xy-map)", "quantum angle"]:
    test(f"H1 accuracy: {m} vs RBF SVM", [sil.loc[(m, s), "acc"] for s in S], [sil.loc[("RBF SVM", s), "acc"] for s in S])
test("H1 accuracy: VQC (8q) vs RBF SVM", v8.acc, [sil.loc[("RBF SVM", s), "acc"] for s in S])

# H4: VQC (8 qubits) vs others, unseen recall at 5% FA
for m in ["logistic regression", "RBF SVM", "quantum ZZ (pi-map)", "quantum angle"]:
    test(f"H4 unseen@5%: VQC (8q) vs {m}", v8.unseen_recall_fa5, [fa.loc[(m, s), "unseen_recall@FA0.05"] for s in S])
for m in ["random forest (tuned)", "gradient boosting (tuned)"]:
    test(f"H4 unseen@5%: VQC (8q) vs {m}", v8.unseen_recall_fa5, [fx.loc[(m, s), "unseen_recall_fa5"] for s in S])

# H4 at equal features: VQC (k qubits) vs logistic regression and matched surrogate, per k and pooled
b = pd.read_csv(RES / "gold_b_runs_5seeds.csv").set_index(["model", "n_qubits", "seed"])
sur = pd.read_csv(RES / "gold_vqc_surrogate_matched_runs.csv").set_index(["k", "seed"])
pool = {"lr": ([], []), "sur": ([], [])}
for k in [2, 4, 6]:
    vk = pd.read_csv(RES / f"gold_vqc_full_budget_0_1_2_3_4_q{k}.csv").set_index("seed").unseen_recall_fa5
    lr = [b.loc[("logistic regression", k, s), "unseen_recall_fa5"] for s in S]
    su = [sur.loc[(k, s), "unseen_recall_fa5"] for s in S]
    test(f"H4 equal features k={k}: VQC vs logistic regression", vk, lr)
    test(f"H4 equal features k={k}: VQC vs matched surrogate", vk, su)
    pool["lr"][0].extend(vk); pool["lr"][1].extend(lr); pool["sur"][0].extend(vk); pool["sur"][1].extend(su)
test("H4 equal features pooled k=2,4,6: VQC vs logistic regression", *pool["lr"])
test("H4 equal features pooled k=2,4,6: VQC vs matched surrogate", *pool["sur"])

# fewer features help: 2 vs 8 PCA features, per model
for m in ["logistic regression", "RBF SVM", "quantum ZZ (pi-map)", "angle = classical twin"]:
    test(f"2 vs 8 features unseen@5%: {m}", [b.loc[(m, 2, s), "unseen_recall_fa5"] for s in S],
         [b.loc[(m, 8, s), "unseen_recall_fa5"] for s in S])

df = pd.DataFrame(rows)
df.to_csv(RES / "gold_significance.csv", index=False)
pd.set_option("display.width", 220); pd.set_option("display.max_colwidth", 70)
print(df.round(4).to_string(index=False))

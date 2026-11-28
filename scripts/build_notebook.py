"""Builds notebooks/qhorizon_submission.ipynb from the cells below (so the notebook stays reviewable as code)."""
from pathlib import Path
import nbformat as nbf

ROOT = Path(__file__).resolve().parent.parent
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# Does network traffic have a quantum shape?
**Q//Horizon 2026 (AUC x Afretec Network).** Quantum vs classical intrusion detection on NSL-KDD.

**Question.** Can a quantum classifier detect network attacks, including attack types it never saw in training, and can
we tell *before training* whether the data has structure a quantum kernel could exploit?

**How to run.** From the repository root: `pip install -r requirements.txt`, `bash scripts/get_data.sh`, then run this
notebook top to bottom, locally (not set up for Colab). Runtime 13 to 25 minutes on a laptop (25.0 min measured on an
Intel i7-1185G7). Everything is simulated exactly (statevector), at most 10 qubits.

**Reproducibility.** Every section recomputes its results and compares them with the saved results in `results/`;
the printed differences should be zero or at most 0.004 (a few test rows), from floating-point differences between machines.

**Long runs are loaded by default.** Training the variational classifier with the full tuning budget takes about
1.5 hours (5 seeds x 25 settings x 5 folds), and tuning random forest and gradient boosting about 5 minutes, so their
saved results are loaded. Set `RETRAIN_VQC = True` or `RETRAIN_REFERENCES = True` below to recompute them.
""")
code(r"""
RETRAIN_VQC = False          # True: retrain the VQC (full budget, 8 and 2/4/6 qubits): about 2 extra hours
RETRAIN_REFERENCES = False   # True: retune random forest and gradient boosting: about 5 extra minutes

import sys, time, json, subprocess, hashlib
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))
OUT = ROOT / "results" / "notebook_run"; OUT.mkdir(parents=True, exist_ok=True)
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
T0 = time.time()

def run(script, *args, env=None):
    # Run one experiment script; stop the notebook if it fails (a failure must never pass silently).
    r = subprocess.run([sys.executable, str(ROOT / "experiments" / script), *map(str, args)], capture_output=True, text=True, env=env)
    if r.returncode:
        raise RuntimeError(f"{script} failed:\n{r.stderr[-3000:]}")
    return r.stdout

def compare(new, old, keys, cols, label):
    m = new.merge(old, on=keys, suffixes=("_new", "_saved"))
    diffs = {c: float((m[c + "_new"] - m[c + "_saved"]).abs().max()) for c in cols}
    print(f"[reproducibility] {label}: {len(m)} rows matched; max |new - saved| = {diffs}")
""")

md("## 1. Data\nNSL-KDD (Tavallaee et al., 2009). Checksums must match `data/checksums.md5` (see `data/README.md` for the source and a warning about an altered mirror).")
code(r"""
from src.data import load, tag_unseen
for line in (ROOT / "data" / "checksums.md5").read_text().split("\n"):
    if line.strip():
        h, f = line.split()
        ok = hashlib.md5((ROOT / "data" / f).read_bytes()).hexdigest() == h
        print(f"{f}: {'OK' if ok else 'CHECKSUM MISMATCH'}")
train_full, test = load("KDDTrain+"), load("KDDTest+")
unseen = tag_unseen(test, train_full).values
print(f"train {len(train_full):,} rows, {train_full.y.mean():.1%} attack, {train_full.label.nunique() - 1} attack types")
print(f"test  {len(test):,} rows, {test.y.mean():.1%} attack")
new_types = sorted(set(test.label) - set(train_full.label))
print(f"{len(new_types)} attack types appear only in test: {unseen.sum():,} rows = {unseen.sum() / test.y.sum():.1%} of test attacks")
""")

md(r"""
## 2. Correctness checks
1. Our fast vectorized ZZ statevectors (`src/fast_zz.py`) equal qiskit's `zz_feature_map` + `Statevector`.
2. Our fidelity kernel equals qiskit-machine-learning's `FidelityStatevectorKernel`.
3. The angle-encoding quantum kernel (RX on each qubit, no entanglement) equals the classical formula
   $\prod_i \cos^2((x_i - x'_i)/2)$, so it is computed classically ("classical twin") from here on.
""")
code(r"""
from qiskit_machine_learning.kernels import FidelityStatevectorKernel
from src.kernels import make_feature_map, statevectors, fidelity_kernel, classical_twin_kernel
from src.fast_zz import zz_statevectors
rng = np.random.default_rng(7); worst = 0.0
for n in [2, 8, 10]:
    X = rng.normal(size=(15, n)) * 0.7
    for ent in ["linear", "full"]:
        for reps in [1, 2, 3]:
            for dmap in [None, "xy"]:
                Sq = statevectors(make_feature_map("zz", n, reps=reps, data_map=dmap, entanglement=ent), X)
                Sf = zz_statevectors(X, reps, ent, dmap)
                worst = max(worst, np.abs(fidelity_kernel(Sq, Sq) - fidelity_kernel(Sf, Sf)).max())
print(f"1. fast ZZ vs qiskit, 36 configurations: max kernel difference {worst:.1e}")
X = rng.normal(size=(12, 8)) * 0.5
for kind in ["zz", "angle"]:
    fm = make_feature_map(kind, 8); S = statevectors(fm, X)
    d = np.abs(fidelity_kernel(S, S) - FidelityStatevectorKernel(feature_map=fm).evaluate(X)).max()
    print(f"2. {kind} kernel vs qiskit-machine-learning: max difference {d:.1e}")
S = statevectors(make_feature_map("angle", 8), X)
print(f"3. angle circuit vs classical twin formula: max difference {np.abs(fidelity_kernel(S, S) - classical_twin_kernel(X, X)).max():.1e}")
""")

md(r"""
## 3. Main comparison (5 seeds)
For each seed: a balanced 500-point training subsample; preprocessing (one-hot, log1p of skewed counts, standardize,
PCA to 8 components, standardize) fit on it only; every kernel model tuned by the same 5-fold CV over 25 settings
(feature scale or RBF width x C); logistic regression over 25 values of C; random forest and gradient boosting with
defaults as references. Scored on all 22,544 KDDTest+ rows. "Unseen" = attack types absent from training.
`*_fa5`: recall when each model's threshold flags exactly 5% of test normal traffic (threshold set on test normals
only, an evaluation choice). `g_min`: geometric difference to the closest classical kernel (Huang et al. 2021).
""")
code(r"""
from src.pipeline import Evaluator, run_seed
evaluate = Evaluator(test, unseen)
t = time.time()
main = pd.DataFrame([r for seed in range(5) for r in run_seed(train_full, test, seed, evaluate)])
main.to_csv(OUT / "main_runs.csv", index=False)
cols = ["acc", "f1", "auc", "unseen_recall", "seen_recall", "false_alarm", "unseen_recall_fa5", "auc_unseen", "g_min"]
print(f"main comparison: {time.time() - t:.0f}s")
main.groupby("model", sort=False)[cols].agg(["mean", "std"]).round(3)
""")
code(r"""
old = pd.read_csv(ROOT / "results" / "silver_runs.csv").replace({
    "quantum angle": "quantum angle / classical twin",
    "ref: random forest (same data)": "ref: random forest (same 500 points)",
    "ref: gradient boosting (same data)": "ref: gradient boosting (same 500 points)"})
compare(main, old, ["seed", "model"], ["acc", "f1", "unseen_recall", "false_alarm"], "main comparison vs results/silver_runs.csv")
""")

md(r"""
## 4. Variational quantum classifier (VQC)
Angle encoding RX(s x_i), then a trainable `real_amplitudes` ansatz (r layers of RY rotations with linear CNOTs);
P(attack) = (1 - <Z_0>)/2; cross-entropy loss; L-BFGS-B with exact gradients (adjoint method, `src/vqc_fast.py`, checked
below against the qiskit version and against finite differences). Tuned with the **same budget as every other model**:
25 settings (r in 1..5 x scale in {0.3, 0.6, 1.0, 1.5, 2.0}) by 5-fold CV, every seed.

**Light cone.** Because we read out Z on qubit 0 and the CNOTs form a chain, each layer adds only one qubit to the
backward light cone: a VQC with r layers depends on the first r + 1 features only (checked below). So the 8-qubit VQC,
which tuning gives 4 to 5 layers, really uses 5 to 6 features; we therefore also compare at equal features (2, 4, 6).
""")
code(r"""
from src.vqc import VQC
from src.vqc_fast import FastVQC, angle_states
rng = np.random.default_rng(3); X = rng.uniform(-3, 3, size=(40, 8)); y = rng.integers(0, 2, 40).astype(float)
slow, fast = VQC(8, 4, 1.0), FastVQC(8, 4, 1.0); th = rng.uniform(-np.pi, np.pi, fast.num_parameters)
d_out = np.abs(slow._expect_z(statevectors(slow.fm, X), th) - fast.expect_z(angle_states(X), th)).max()
loss, g = fast._loss_grad(th, angle_states(X), y); h = 1e-6; gn = np.zeros_like(th)
for j in range(len(th)):
    e = np.zeros_like(th); e[j] = h
    gn[j] = (fast._loss_grad(th + e, angle_states(X), y)[0] - fast._loss_grad(th - e, angle_states(X), y)[0]) / (2 * h)
print(f"fast VQC vs qiskit VQC outputs: {d_out:.1e}; exact gradient vs finite differences: {np.abs(g - gn).max():.1e}")
for reps in [1, 2, 3, 4, 5]:
    f = FastVQC(8, reps); th = rng.uniform(-np.pi, np.pi, f.num_parameters); base = f.expect_z(angle_states(X), th)
    used = [i for i in range(8) if np.abs(f.expect_z(angle_states(np.where(np.arange(8) == i, rng.uniform(-3, 3, X.shape), X)), th) - base).max() > 1e-10]
    print(f"light cone: {reps} layers -> output depends on features {used}")
""")
code(r"""
if RETRAIN_VQC:
    for q in [8, 2, 4, 6]:
        print(run("gold_vqc_full_budget.py", "0,1,2,3,4", q)[-800:])
else:
    print("Loaded saved full-budget VQC results (set RETRAIN_VQC = True to retrain).")
v8 = pd.read_csv(ROOT / "results" / "gold_vqc_full_budget_runs.csv")
print("8-qubit VQC, chosen settings:", v8.params.tolist())
v8[["acc", "f1", "auc", "auc_unseen", "seen_recall_fa5", "unseen_recall_fa5", "unseen_recall_fa1"]].agg(["mean", "std"]).round(3)
""")

md("## 5. Equal false alarm: who catches more new attacks when every model flags 5% of normal traffic?")
code(r"""
refs = pd.read_csv(ROOT / "results" / "gold_fairness_extras_runs.csv")
if RETRAIN_REFERENCES:
    run("gold_fairness_extras.py")
    compare(pd.read_csv(ROOT / "results" / "gold_fairness_extras_runs.csv"), refs, ["seed", "model"], ["acc", "unseen_recall_fa5"], "tuned references")
cols = ["acc", "auc", "auc_unseen", "seen_recall_fa5", "unseen_recall_fa5", "unseen_recall_fa1"]
eq = pd.concat([main[~main.model.str.startswith("ref:")][["seed", "model"] + cols],
                refs[refs.model.isin(["random forest (tuned)", "gradient boosting (tuned)"])][["seed", "model"] + cols],
                v8.assign(model="quantum VQC (8 qubits, uses 5-6 features)")[["seed", "model"] + cols]])
eq.groupby("model", sort=False)[cols].agg(["mean", "std"]).round(3).sort_values(("unseen_recall_fa5", "mean"), ascending=False)
""")
md(r"""
**At equal features.** Unseen-attack recall at 5% false alarm when every model uses the same 2, 4 or 6 PCA features
(VQC: `results/gold_vqc_full_budget_*_q{k}.csv`; kernels and logistic regression: sweep (b) below; classical surrogate:
logistic regression on the 3^k product features {1, cos, sin} that contain the k-qubit VQC exactly, same 25-setting budget).
""")
code(r"""
print(run("gold_vqc_surrogate_matched.py", OUT)[-1400:])
compare(pd.read_csv(OUT / "gold_vqc_surrogate_matched_runs.csv"), pd.read_csv(ROOT / "results" / "gold_vqc_surrogate_matched_runs.csv"),
        ["k", "seed"], ["unseen_recall_fa5", "acc"], "matched surrogate vs saved")
""")

md(r"""
## 6. The VQC is exactly a classical function (8 features)
With RX encoding the VQC output is a linear model on 3^8 = 6,561 product features (checked numerically). A generic
classical model on all of them (L2 logistic regression) is trained on the same data. Note: this surrogate sees all 8
features while the tuned VQC sees 5 to 6, so the matched comparison in section 5 is the fair one.
""")
code(r"""
print(run("gold_vqc_surrogate.py", OUT)[:200])
compare(pd.read_csv(OUT / "gold_vqc_surrogate_runs.csv"), pd.read_csv(ROOT / "results" / "gold_vqc_surrogate_runs.csv"),
        ["seed"], ["unseen_recall@FA0.05", "auc_unseen"], "8-feature surrogate vs saved")
""")

md(r"""
## 7. Geometry: can a quantum kernel beat classical here at all?
`g_min` (section 3) is about 2 to 3 for every tuned quantum kernel, far below $\sqrt{N} \approx 22$: by Huang et al.'s test,
no labelling of this data gives these kernels a large advantage. **Positive control:** labels engineered from the
quantum kernel's geometry (against its closest classical kernel). Prediction: the quantum win grows with g.
""")
code(r"""
print(run("gold_e_control.py", OUT)[-1500:])
compare(pd.read_csv(OUT / "gold_e_control_runs.csv"), pd.read_csv(ROOT / "results" / "gold_e_control_runs.csv"),
        ["seed", "scale", "labels", "split"], ["quantum_acc", "classical_acc"], "control vs saved")
""")

md(r"""
## 8. Sweeps (5 seeds each): (a) encodings, (b) qubits / PCA features, (c) training size, (f) shot noise
Same protocol as section 3. Shot noise: every kernel entry estimated from a finite number of shots
(binomial sampling of the compute-uncompute circuit's all-zero probability).
""")
code(r"""
import os
env = dict(os.environ, SWEEP_SEEDS="0,1,2,3,4")
for part, label in [("a", "encodings"), ("b", "qubits"), ("c", "training size"), ("f", "shot noise")]:
    t = time.time()
    run("gold_sweeps.py", part, OUT, env=env)
    keys = {"a": ["seed", "model"], "b": ["seed", "model", "n_qubits"], "c": ["seed", "model", "n_train"], "f": ["seed", "model", "shots"]}[part]
    new, old = pd.read_csv(OUT / f"gold_{part}_runs.csv"), pd.read_csv(ROOT / "results" / f"gold_{part}_runs_5seeds.csv")
    for k in keys:
        if new[k].dtype != old[k].dtype: new[k], old[k] = new[k].astype(str), old[k].astype(str)
    compare(new, old, keys, ["acc", "unseen_recall_fa5"], f"sweep ({part}) {label}, {time.time() - t:.0f}s")
    print(pd.read_csv(OUT / f"gold_{part}_summary.csv", header=[0, 1], index_col=list(range(len(keys) - 1))).round(3).to_string(), "\n")
""")

md(r"""
## 9. Thresholds set without any test data
Each model's threshold = 95th percentile of its scores on 5,000 held-out normal rows of KDDTrain+. Because KDDTest+ is
shifted, the false-alarm rate this produces on test differs by model, so these thresholds cannot rank detectors;
we report them as a calibration caveat.
""")
code(r"""
print(run("gold_threshold_from_train.py", OUT)[-1600:])
""")

md(r"""
## 10. Hardware cost of the VQC, and significance
VQC readout estimated from N shots at inference (5 repeats per seed); then paired tests for every claim in the report
(two-sided exact sign test and paired t-test over seeds; seeds share one test set, so p-values are indicative).
""")
code(r"""
for script in ["gold_vqc_shots.py", "gold_significance.py"]:
    print(run(script)[-3500:])
""")

md("## 11. Figures (every value read from `results/`; `scripts/make_figures.py`)")
code(r"""
from IPython.display import Image, display
subprocess.run([sys.executable, str(ROOT / "scripts" / "make_figures.py")], check=True)
for f in ["fig_main", "fig_geometry", "fig_shots"]:
    display(Image(filename=str(ROOT / "results" / "figures" / f"{f}.png"), width=760))
print(f"Total notebook runtime: {(time.time() - T0) / 60:.1f} minutes")
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
nbf.write(nb, ROOT / "notebooks" / "qhorizon_submission.ipynb")
print("wrote notebooks/qhorizon_submission.ipynb with", len(cells), "cells")

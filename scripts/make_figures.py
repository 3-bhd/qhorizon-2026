"""Report and slide figures. Every number plotted is read from results/ (nothing typed in by hand).
Usage: python scripts/make_figures.py [names...]   (default: all available)
Writes results/figures/<name>.pdf (report) and .png (slides).
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
RES, FIG = ROOT / "results", ROOT / "results" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
QUANTUM, CLASSICAL, THIRD = "#257de0", "#f47230", "#00b894"   # validated categorical slots 1-3
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
                     "ytick.color": TEXT2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "font.family": "DejaVu Sans"})


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIG / f"{name}.png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


def geometry():
    """Claim H2: tuned quantum kernels are near-classical (small g); a quantum win needs large g, and appears only on
    labels engineered from the quantum geometry."""
    a = pd.read_csv(RES / "gold_a_runs_5seeds.csv"); b = pd.read_csv(RES / "gold_b_runs_5seeds.csv")
    b = b[(b.model == "quantum ZZ (pi-map)") & (b.n_qubits != 8)]  # 8 qubits is already in sweep (a)
    tuned = pd.concat([a.g_min.dropna(), b.g_min.dropna()])
    e = pd.read_csv(RES / "gold_e_control_runs.csv")
    pts = e.groupby(["seed", "scale", "labels"]).agg(g=("g_min", "first"), gap=("quantum_minus_classical", "mean")).reset_index()
    n = 500
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    ax.axvspan(tuned.min(), tuned.max(), color=QUANTUM, alpha=0.10, lw=0)
    ax.text(np.sqrt(tuned.min() * tuned.max()), 0.105, f"tuned ZZ kernels\n(12 encodings,\n2 to 10 qubits,\n5 seeds: {len(tuned)} runs)\ng = {tuned.min():.1f} to {tuned.max():.1f}",
            ha="center", va="top", color=TEXT2, fontsize=7.5)
    ax.axvline(np.sqrt(n), color=TEXT2, ls="--", lw=1)
    ax.text(np.sqrt(n) * 1.06, 0.152, r"$\sqrt{N}$ = 22", color=TEXT2, fontsize=7.5, va="top")
    ax.axhline(0, color=TEXT2, lw=0.8)
    for lab, col, mk, txt in [("engineered", QUANTUM, "o", "labels engineered to favour quantum"),
                              ("real", CLASSICAL, "s", "real attack / normal labels")]:
        p = pts[pts.labels == lab]
        ax.scatter(p.g, p.gap, s=34, color=col, marker=mk, edgecolor="white", linewidth=1.2, zorder=3)
        last = p.loc[p.g.idxmax()]
        ax.annotate(txt, (last.g, last.gap), xytext=(-8, 10 if lab == "engineered" else -12), textcoords="offset points",
                    ha="right", color=TEXT, fontsize=7.5)
    ax.set_xscale("log"); ax.set_xlim(1, 40); ax.set_ylim(-0.1, 0.16)
    ax.set_xlabel("geometric difference g to the closest classical kernel (log scale)")
    ax.set_ylabel("quantum minus best classical\naccuracy (held-out split)")
    ax.set_xticks([1, 2, 5, 10, 20, 40]); ax.set_xticklabels(["1", "2", "5", "10", "20", "40"])
    save(fig, "fig_geometry")


def shots():
    """Claim H3: the tuned ZZ kernel's values sit near 1, so finite shots erase the differences the SVM needs."""
    f = pd.read_csv(RES / "gold_f_runs_5seeds.csv")
    rbf = pd.read_csv(RES / "silver_runs.csv").query("model == 'RBF SVM'").acc
    fin = f[f.shots != "exact"].assign(shots=lambda d: d.shots.astype(int))
    exact = f[f.shots == "exact"].acc
    g = fin.groupby("shots").acc.agg(["mean", "std"])
    fig, ax = plt.subplots(figsize=(3.6, 2.7))
    ax.axhline(exact.mean(), color=QUANTUM, ls="--", lw=1)
    ax.text(105, exact.mean() + 0.004, f"quantum ZZ, exact simulation ({exact.mean():.3f})", color=TEXT, fontsize=7.5)
    ax.axhline(rbf.mean(), color=CLASSICAL, ls=":", lw=1.2)
    ax.text(18000, rbf.mean() - 0.004, f"classical RBF SVM ({rbf.mean():.3f})", color=TEXT, fontsize=7.5, ha="right", va="top")
    ax.errorbar(g.index, g["mean"], yerr=g["std"], color=QUANTUM, marker="o", ms=5, lw=2, capsize=3,
                mec="white", mew=1.2)
    for x, (m, sd) in g.iterrows():
        ax.annotate(f"{m:.3f}", (x, m), xytext=(6, -12), textcoords="offset points", fontsize=7.5, color=TEXT)
    ax.set_xscale("log"); ax.set_xticks([100, 1000, 10000]); ax.set_xticklabels(["100", "1,000", "10,000"])
    ax.set_xlim(70, 20000); ax.set_ylim(0.6, 0.8)
    ax.set_xlabel("shots per kernel entry"); ax.set_ylabel("test accuracy (KDDTest+)")
    save(fig, "fig_shots")


def main_comparison():
    """Left, claim H1: test accuracy, every model on the same 8 PCA features (the VQC's light cone means it uses only
    the first layers+1 of them; labelled). Right, claim H4: unseen-attack recall at 5% test false alarm against the
    number of features each model actually uses (2, 4, 6), 5 seeds, mean +- std.
    Sources: silver_runs.csv, gold_vqc_full_budget_runs.csv, gold_b_runs_5seeds.csv,
    gold_vqc_full_budget_0_1_2_3_4_q{2,4,6}.csv, gold_vqc_surrogate_matched_runs.csv, gold_fairness_extras_runs.csv."""
    sil = pd.read_csv(RES / "silver_runs.csv")
    fx = pd.read_csv(RES / "gold_fairness_extras_runs.csv")
    v8 = pd.read_csv(RES / "gold_vqc_full_budget_runs.csv")
    import json
    eff = v8.params.map(lambda p: json.loads(p)["reps"] + 1)
    acc = [(f"VQC (uses only {eff.min()} to {eff.max()} of the 8)", v8.acc, QUANTUM),
           ("ZZ kernel", sil[sil.model == "quantum ZZ (pi-map)"].acc, QUANTUM),
           ("ZZ kernel (xy map)", sil[sil.model == "quantum ZZ (xy-map)"].acc, QUANTUM),
           ("angle kernel = classical twin", sil[sil.model == "quantum angle"].acc, THIRD),
           ("RBF SVM", sil[sil.model == "RBF SVM"].acc, CLASSICAL),
           ("logistic regression", sil[sil.model == "logistic regression"].acc, CLASSICAL),
           ("random forest (tuned)", fx[fx.model == "random forest (tuned)"].acc, CLASSICAL),
           ("gradient boosting (tuned)", fx[fx.model == "gradient boosting (tuned)"].acc, CLASSICAL)]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw={"width_ratios": [1.05, 1]})
    for i, (lab, x, c) in enumerate(acc):
        y = len(acc) - 1 - i
        a1.scatter(x, np.full(len(x), y), s=14, color=c, alpha=0.55, edgecolor="none", zorder=2)
        a1.scatter([x.mean()], [y], s=70, marker="|", color=TEXT, linewidth=2, zorder=3)
        a1.annotate(f"{x.mean():.2f}", (x.mean(), y), xytext=(0, 6), textcoords="offset points", ha="center", fontsize=7, color=TEXT)
    a1.set_yticks(range(len(acc))); a1.set_yticklabels([a[0] for a in acc][::-1], fontsize=7.5)
    a1.set_xlim(0.65, 0.85); a1.grid(axis="y", visible=False)
    a1.set_title("test accuracy, 8 PCA features", fontsize=9, color=TEXT, loc="left")

    b = pd.read_csv(RES / "gold_b_runs_5seeds.csv")
    sur = pd.read_csv(RES / "gold_vqc_surrogate_matched_runs.csv")
    vq = pd.concat([pd.read_csv(RES / f"gold_vqc_full_budget_0_1_2_3_4_q{k}.csv").assign(k=k) for k in [2, 4, 6]])
    ks = [2, 4, 6]
    series = [("VQC", vq.groupby("k").unseen_recall_fa5, QUANTUM, "o"),
              ("logistic regression", b[b.model == "logistic regression"].groupby("n_qubits").unseen_recall_fa5, CLASSICAL, "s"),
              ("ZZ kernel", b[b.model == "quantum ZZ (pi-map)"].groupby("n_qubits").unseen_recall_fa5, THIRD, "^"),
              ("RBF SVM", b[b.model == "RBF SVM"].groupby("n_qubits").unseen_recall_fa5, "#f2a600", "D"),
              ("classical surrogate of the VQC", sur.groupby("k").unseen_recall_fa5, "#ee7fac", "v")]
    ends = []
    for j, (lab, g, c, mk) in enumerate(series):
        m, sd = g.mean().reindex(ks), g.std().reindex(ks)
        dx = (j - 2) * 0.09  # small horizontal offsets so error bars do not sit on top of each other
        a2.errorbar(np.array(ks) + dx, m, yerr=sd, color=c, marker=mk, ms=5, lw=2, capsize=2, mec="white", mew=1,
                    elinewidth=1, zorder=3)
        ends.append([m[6], lab, 6 + dx])
    ends.sort(key=lambda e: e[0])
    for i in range(1, len(ends)):  # keep end labels at least 0.055 apart vertically
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + 0.055)
    for y, lab, x in ends:
        a2.annotate(lab, (6.3, y), va="center", fontsize=7.5, color=TEXT)
    a2.set_xticks(ks); a2.set_xlim(1.6, 9.6); a2.set_ylim(0, 0.8)
    a2.set_xlabel("features the model actually uses")
    a2.set_title("unseen-attack recall at 5% false alarm", fontsize=9, color=TEXT, loc="left")
    fig.tight_layout(w_pad=1.5)
    save(fig, "fig_main")


def table():
    """Main results table (LaTeX), 5 seeds, mean (std). Written to report/main_table.tex."""
    sil = pd.read_csv(RES / "silver_runs.csv")
    fa = pd.read_csv(RES / "gold_fa_runs.csv"); fa = fa[fa.tuning != "alignment (d2)"]
    d = sil.merge(fa[["seed", "model", "auc_unseen", "unseen_recall@FA0.05", "unseen_recall@FA0.01"]], on=["seed", "model"])
    d = d.rename(columns={"unseen_recall@FA0.05": "u5", "unseen_recall@FA0.01": "u1"})
    fx = pd.read_csv(RES / "gold_fairness_extras_runs.csv").rename(columns={"unseen_recall_fa5": "u5", "unseen_recall_fa1": "u1"})
    v = pd.read_csv(RES / "gold_vqc_full_budget_runs.csv").rename(columns={"unseen_recall_fa5": "u5", "unseen_recall_fa1": "u1"})
    rows = [("ZZ kernel, $(\\pi-x_i)(\\pi-x_j)$ map", d[d.model == "quantum ZZ (pi-map)"]),
            ("ZZ kernel, $x_ix_j$ map", d[d.model == "quantum ZZ (xy-map)"]),
            ("Angle kernel = classical twin", d[d.model == "quantum angle"]),
            ("VQC (uses 5 or 6 features)", v),
            ("RBF SVM", d[d.model == "RBF SVM"]), ("Logistic regression", d[d.model == "logistic regression"]),
            ("Random forest (tuned)", fx[fx.model == "random forest (tuned)"]),
            ("Gradient boosting (tuned)", fx[fx.model == "gradient boosting (tuned)"])]
    cols = [("acc", "Accuracy"), ("auc_unseen", "AUC unseen"), ("u5", "Unseen @5\\% FA"), ("u1", "Unseen @1\\% FA")]
    best = {c: max(r[c].mean() for _, r in rows) for c, _ in cols}
    lines = ["\\resizebox{\\linewidth}{!}{%", "\\begin{tabular}{l" + "c" * len(cols) + "}", "\\toprule",
             "Model (8 PCA features, 500 rows) & " + " & ".join(h for _, h in cols) + " \\\\", "\\midrule"]
    for name, r in rows:
        cells = []
        for c, _ in cols:
            m, sd = r[c].mean(), r[c].std()
            txt = f"{m:.3f} {{\\scriptsize ({sd:.3f})}}"
            cells.append(f"\\textbf{{{txt}}}" if (c in ("u5", "u1", "auc_unseen") and abs(m - best[c]) < 1e-12) else txt)  # no bold on the tied accuracy columns
        lines.append(name + " & " + " & ".join(cells) + " \\\\")
        if name.startswith("VQC"):
            lines.append("\\midrule")
    lines += ["\\bottomrule", "\\end{tabular}}"]
    (ROOT / "report" / "main_table.tex").write_text("\n".join(lines) + "\n")
    print("wrote report/main_table.tex")


def slide_panels():
    """Slide versions of fig_main: each panel on its own, larger text. Same data and code paths as main_comparison."""
    import json
    rc = dict(plt.rcParams)
    plt.rcParams.update({"font.size": 15})
    sil = pd.read_csv(RES / "silver_runs.csv"); fx = pd.read_csv(RES / "gold_fairness_extras_runs.csv")
    v8 = pd.read_csv(RES / "gold_vqc_full_budget_runs.csv")
    acc = [("VQC", v8.acc, QUANTUM), ("ZZ kernel", sil[sil.model == "quantum ZZ (pi-map)"].acc, QUANTUM),
           ("angle kernel = classical twin", sil[sil.model == "quantum angle"].acc, THIRD),
           ("RBF SVM", sil[sil.model == "RBF SVM"].acc, CLASSICAL), ("logistic regression", sil[sil.model == "logistic regression"].acc, CLASSICAL),
           ("random forest", fx[fx.model == "random forest (tuned)"].acc, CLASSICAL),
           ("gradient boosting", fx[fx.model == "gradient boosting (tuned)"].acc, CLASSICAL)]
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    for i, (lab, x, c) in enumerate(acc):
        y = len(acc) - 1 - i
        ax.scatter(x, np.full(len(x), y), s=40, color=c, alpha=0.6, edgecolor="none", zorder=2)
        ax.scatter([x.mean()], [y], s=260, marker="|", color=TEXT, linewidth=3, zorder=3)
        ax.annotate(f"{x.mean():.2f}", (x.mean(), y), xytext=(0, 10), textcoords="offset points", ha="center", fontsize=13, color=TEXT)
    ax.set_yticks(range(len(acc))); ax.set_yticklabels([a[0] for a in acc][::-1])
    ax.set_xlim(0.70, 0.84); ax.grid(axis="y", visible=False); ax.set_xlabel("test accuracy on KDDTest+ (5 seeds)")
    save(fig, "slide_accuracy")

    b = pd.read_csv(RES / "gold_b_runs_5seeds.csv"); sur = pd.read_csv(RES / "gold_vqc_surrogate_matched_runs.csv")
    vq = pd.concat([pd.read_csv(RES / f"gold_vqc_full_budget_0_1_2_3_4_q{k}.csv").assign(k=k) for k in [2, 4, 6]])
    ks = [2, 4, 6]
    series = [("VQC", vq.groupby("k").unseen_recall_fa5, QUANTUM, "o"),
              ("logistic regression", b[b.model == "logistic regression"].groupby("n_qubits").unseen_recall_fa5, CLASSICAL, "s"),
              ("ZZ kernel", b[b.model == "quantum ZZ (pi-map)"].groupby("n_qubits").unseen_recall_fa5, THIRD, "^"),
              ("RBF SVM", b[b.model == "RBF SVM"].groupby("n_qubits").unseen_recall_fa5, "#f2a600", "D"),
              ("classical model, same\nfunction class as VQC", sur.groupby("k").unseen_recall_fa5, "#ee7fac", "v")]
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    ends = []
    for j, (lab, g, c, mk) in enumerate(series):
        m = g.mean().reindex(ks)
        ax.plot(ks, m, color=c, marker=mk, ms=9, lw=3, mec="white", mew=1.5, zorder=3)
        ends.append([m[6], lab])
    ends.sort(key=lambda e: e[0])
    for i in range(1, len(ends)):
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + 0.075)
    for y, lab in ends:
        ax.annotate(lab, (6.25, y), va="center", fontsize=13, color=TEXT)
    ax.set_xticks(ks); ax.set_xlim(1.7, 9.8); ax.set_ylim(0, 0.7)
    ax.set_xlabel("features the model actually uses"); ax.set_ylabel("new attacks caught\nat 5% false alarm")
    save(fig, "slide_unseen")
    plt.rcParams.update(rc)


FIGS = {"geometry": geometry, "shots": shots, "main": main_comparison, "table": table, "slides": slide_panels}
if __name__ == "__main__":
    for name in (sys.argv[1:] or FIGS):
        FIGS[name]()

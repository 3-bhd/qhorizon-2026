# Does network traffic have a quantum shape?

Q//Horizon 2026 entry (AUC x Afretec Network). Quantum vs classical intrusion detection on NSL-KDD.

**Question.** Can a quantum classifier detect network attacks, including attack types it never saw in training, and can
we tell *before training* whether the data has the structure a quantum kernel needs to beat a classical one?

## Results in one paragraph
On the same 8 PCA features, 500 training rows and 25-setting tuning budget, quantum kernels (ZZ feature map, angle
encoding), a variational quantum classifier (VQC) and classical models all reach 0.76 to 0.78 accuracy on KDDTest+
(no significant differences). The geometric test of Huang et al. (2021) predicts this before training: every tuned
quantum kernel is within g = 1.0 to 3.9 of a classical kernel, far below sqrt(N) = 22, and a positive control shows a
quantum win appears only on labels engineered from a large-g kernel, which then loses on real traffic. On the 3,750
attacks of types absent from training, the VQC flags 57% at a 5% false-alarm rate, against at most 34% for any other
8-feature model. The reason is its light cone: with Z readout on qubit 0 and a CNOT chain, an r-layer VQC uses only
the first r+1 features, and fewer features help every model on unseen attacks. At equal features the VQC matches
logistic regression and clearly beats a generic classical model of its own function class. See `report/report.pdf`.

## Reproduce
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
bash scripts/get_data.sh                      # downloads NSL-KDD and checks MD5 sums
jupyter nbconvert --to notebook --execute notebooks/qhorizon_submission.ipynb --output qhorizon_submission.ipynb
```
Runtime: 13 to 25 minutes on a laptop (measured: 25.0 min on an Intel i7-1185G7 with Python 3.14; 12.6 min on a
2-core Linux workspace with Python 3.13). Run it locally from the cloned repository; it is not set up for Colab. All
circuits are simulated exactly (statevector), at most 10 qubits. Each notebook section recomputes its results and prints
the largest difference from the saved results in `results/`: zero, or at most 0.004 (a few test rows) from
floating-point differences between machines.

Two long runs are loaded from `results/` by default; set the flags at the top of the notebook to recompute them:
- `RETRAIN_VQC = True`: full-budget VQC at 8 and 2/4/6 qubits (about 2 hours).
- `RETRAIN_REFERENCES = True`: tuned random forest and gradient boosting (about 5 minutes).

## Layout
| Path | Contents |
|---|---|
| `notebooks/qhorizon_submission.ipynb` | The submission notebook (built by `scripts/build_notebook.py`) |
| `src/` | Data pipeline (`data.py`), kernels (`kernels.py`, `fast_zz.py`), VQC (`vqc.py`, `vqc_fast.py`), geometry tests (`geometry.py`), shared protocol (`pipeline.py`), surrogate features (`surrogate.py`) |
| `experiments/` | One script per experiment; `check_*.py` verify the fast simulators against Qiskit |
| `results/` | Every saved result (CSV), logs, and `figures/` |
| `report/` | LaTeX source and PDF; `main_table.tex` is generated from `results/` |
| `docs/DECISIONS.md` | Every design decision, with its reason and date, including corrections |
| `scripts/` | Data download, figure and table generation, notebook builder |

## Data
NSL-KDD (Tavallaee et al., 2009), official split KDDTrain+ / KDDTest+. Not committed; `scripts/get_data.sh` downloads
it from a public GitHub mirror and checks MD5 sums. The official UNB page currently lists the dataset as unavailable,
and one widely shared mirror (Zenodo record 17424143) has an altered test file; see `data/README.md`.

## Credits
- Qiskit (`zz_feature_map`, `real_amplitudes`, `Statevector`) and qiskit-machine-learning (`FidelityStatevectorKernel`,
  used only to cross-check our kernels); scikit-learn for SVMs and classical models. No code copied from other projects.
- Geometric difference and engineered labels: H.-Y. Huang et al., "Power of data in quantum machine learning",
  Nature Communications 12, 2631 (2021). ZZ feature map: V. Havlicek et al., Nature 567, 209 (2019).

## AI use
We used Claude (Anthropic) as an assistant: it proposed options, wrote and ran code on our instructions, and drafted
text. We set the study design and its specifications, made and reviewed every run decision, and rejected or corrected
several of its proposals; all are logged in `docs/DECISIONS.md`. Every number comes from code in this repository.

## Team APP19
Omar Abdelhady (lead), Mahmoud Ghazaly, Omar Helmy, Jerome Maged. Contributions are listed in the report, Section 5.

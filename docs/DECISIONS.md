# Decision log

Team APP19 worked through one shared session led by Omar Abdelhady. Omar made and approved every decision;
Mahmoud Ghazaly, Omar Helmy and Jerome Maged ran and checked the phases; code was written with Claude under
these decisions (see README, AI use). Entries are logged under Omar as lead. Newest changes at the bottom;
items marked PENDING were resolved in later entries.

| # | Decision | Status |
|---|---|---|
| Idea | NSL-KDD; quantum vs classical with geometric test, positive control, classical twin, focus on unseen attacks | Approved 27 Nov |
| Framework | Qiskit (Omar has used it in the QC labs) | Approved 27 Nov |
| D1 | Training subsample: 500 points, class-balanced, 5 random seeds | Approved |
| D2 | Test: full KDDTest+ (22,544). If time: extend to other test sets (KDDTest-21 available) | Approved |
| D3 | Preprocessing: drop difficulty, drop constant num_outbound_cmds, one-hot 3 categoricals (ignore unknown), log1p skewed counts, standardize, PCA; all fit on training subsample only | Approved |
| D4 | Qubits: main result at 8; sweep 2, 4, 6, 8, 10 | Approved |
| D5 | Quantum: ZZ feature-map kernel (main), angle-encoding kernel, small VQC | Approved |
| D6 | Classical: RBF SVM (fair head-to-head), logistic regression, classical twin kernel; random forest and gradient boosting as labelled strongest-classical references | Approved |
| D7 | Tuning: same 5-fold CV and same number of settings per model, training data only (C; RBF gamma; quantum feature scale) | Approved |
| D8 | Kernels from Qiskit statevectors (inner products), cross-checked against qiskit-machine-learning on sample entries | Approved |
| D9 | Experiments a to f; aim to do all; f (shot noise) cut first if needed | Approved |
| D10 | Notebook runtime under ~15 minutes on laptop | Approved; final measured runtime 13 to 25 minutes |
| D11 | Dataset not committed to the public repo; README gives download links + md5; notebook checks files | Approved |
| D12 | Public GitHub repo under 3-bhd and notebook + README + requirements uploaded to Moodle | Approved |

## Notes and findings
- 27 Nov 18:30: Zenodo mirror (record 17424143) test file found altered (binary labels only, no difficulty,
  306 `imap4` service values replaced with `Attack4`). Train file identical in values to the original.
  Switched to original-format files from two independent GitHub mirrors (defcom17/NSL_KDD and
  jmnwong/NSL-KDD-Dataset), which are byte-identical to each other. md5 in data/checksums.md5.
  The Zenodo link must not be given in the README as the source.
- 27 Nov 18:40: Bronze done (results/bronze_seed0.txt). Qiskit ZZ default pair phase is 2(pi - x_i)(pi - x_j);
  with standardized features it concentrated the kernel (median 0.002). Approved: tune scale AND add an
  xy-map ZZ variant (phi = x_i * x_j), reported separately (Option 2).
- 27 Nov 18:41: ZZ entanglement "linear" (7 pairs) as main model, chosen by Claude without asking, then
  approved by Omar. "full" (28 pairs) to be tested in experiment (a).
- 27 Nov 18:55: Silver run 1 done (results/silver_summary.csv). Grid-edge selections found (ZZ pi-map always
  picked the smallest scale 0.03; C=100 top value often). PENDING: widen grids and rerun.
  VQC: 20 to 130 s per fit; equal tuning budget infeasible. PENDING: Omar's choice of option 1, 2 or 3.
- 27 Nov 19:05: VQC option 1 approved (reduced, disclosed tuning); option 2 (fast gradients) kept as optional
  later work. Grids widened to 25 settings per model (approved); v1 results archived as results/silver_v1_grid16_*.
- 27 Nov 19:15: Silver v2 done (results/silver_runs.csv, silver_log.txt). Beyond-edge probe (scale to 0.001,
  C to 1e5, seeds 0 and 2): CV flat 0.97 to 0.98, test swings 0.74 to 0.82 with no pattern, so no further widening.
  Tie-break rule: first maximum in loop order (smallest scale/gamma, then smallest C), same for all models; disclose.
- 27 Nov 19:29: VQC done (results/vqc_runs.csv). Chosen reps=4, scale=1.0 on seed 0 CV.
- 27 Nov 19:34: Gold order approved: (d) geometry -> (e) engineered-label control -> equal false-alarm
  comparison -> (a) encodings -> (b) qubits -> (c) training size -> (f) shot noise. Sweeps at 3 seeds
  (0, 1, 2), main table at 5. Rules: sweep claims limited to accuracy/F1 trends; unseen-attack claims only
  from 5-seed results; borderline sweep effects rerun at 5 seeds. Equal false-alarm thresholds set on test
  normal traffic only, disclosed as an evaluation choice.
  REVISIT AT THE END (expansion candidates): 5 seeds for sweeps; VQC option 2 (exact gradients, full budget);
  KDDTest-21; threshold from held-out training data instead of test normals; full entanglement as main model.
- 27 Nov 19:41: Approved (d2) verification: alignment-based selection of scale/gamma for every kernel model,
  C by CV, 5 seeds; g_min over classical family (RBF all gammas + twin all scales).
- 27 Nov 19:52: (d2) done (results/gold_d2_*). Accuracy unchanged. Alignment selection raises unseen recall for
  every kernel model, classical included (RBF 0.283 -> 0.363). ZZ pi-map 0.398 +- 0.093 vs RBF 0.363 +- 0.046:
  within noise, 3 of 5 seeds favour quantum. g_min vs classical family: ZZ pi 2.6, ZZ xy 3.2, angle 1.0, all far
  below sqrt(N) = 22.4 and stable across lambda. The single-seed g = 127 was an artifact of one ill-conditioned RBF.
- 27 Nov 19:53: Main table stays CV-tuned (pre-registered); alignment tuning reported as a separate Gold finding.
  Omar: every decision to be revisited once the product is presentable.
- 27 Nov 19:54: (e) done (results/gold_e_*). Small g (2.3 to 2.7, scales 0.1/0.3): no quantum win on engineered
  labels (gap -0.001, +0.009). Large g (22, scale 1.0): quantum wins 15/15 splits by +0.125; same kernel on real
  labels loses by -0.074 (0/15). Prediction (win tracks g) confirmed.
- 27 Nov 19:58: src/fast_zz.py (vectorized ZZ statevectors) verified vs qiskit to 5.8e-15 over 48 configs
  (2-10 qubits, linear/full, reps 1-3, both maps); ~100x faster. Proposed for sweeps (a), (b) and the notebook.
- 27 Nov 20:08: Equal false-alarm done (results/gold_fa_*; scores saved in results/scores/).
  CORRECTION to (d2): at 5% false alarm and by AUC, alignment tuning is WORSE on unseen attacks for most kernels
  (ZZ pi unseen recall 0.176 -> 0.098; AUC unseen 0.849 -> 0.785). The d2 gain held only at the default threshold
  (about 8% false alarm). Not a headline; report as operating-point dependent.
  UNEXPECTED: VQC unseen recall at 5% FA = 0.523 +- 0.086, best of all models (LogReg 0.344, RF 0.258, RBF 0.217,
  ZZ pi 0.176); above every kernel model on all 5 seeds; at 1% FA 0.238 vs next best 0.089. Broad across attack
  types (mscan 0.84, apache2 0.73, httptunnel 0.68, mailbomb 0.35 where all others score 0).
- 27 Nov 20:14: VQC surrogate done (results/gold_vqc_surrogate_*). VQC output = linear model on 3^8 = 6561 trig
  features to 8.5e-15 (proved numerically). Generic L2 logistic regression on those features: unseen recall @5% FA
  0.221 vs VQC 0.523 (VQC higher on 5/5 seeds). The edge comes from the circuit's specific 40-parameter family,
  not from the function class.
- 27 Nov 20:19: Sweeps a, b, c, f done with fast_zz (results/gold_{a,b,c,f}_*). Sweep at 500/8q reproduces
  Silver v2 seeds 0-2 exactly (ZZ pi 0.778, RBF 0.751): pipeline consistency check passed.
  (a) all 12 ZZ encodings 0.740-0.778 acc, within noise; g_min 1.2-3.4 for all (near-classical once tuned).
  (b) qubits 2-10: accuracy flat; unseen recall @5% FA highest at 2 dims for every model (0.49-0.58), falls with dims.
  (c) training size 100-1000: no quantum advantage at small N; twin best at 1000 (0.807).
  (f) shots 100/1000/10000: acc 0.666/0.709/0.737 vs exact 0.778; tuned kernel values near 1 need many shots.
- 27 Nov 20:36: VQC init robustness done (results/gold_vqc_init_*). 20 fits (5 data seeds x 4 inits): unseen recall
  @5% FA 0.542 +- 0.076, min 0.407; 20/20 above LogReg mean (0.344) and RBF mean (0.217). Caveat: inits are drawn
  in [-0.1, 0.1], and several inits converge to the identical solution, so this tests nearby starts only.
- 27 Nov 20:37: Notebook VQC handling (a) approved: load saved VQC results by default, RETRAIN_VQC flag retrains.
- 27 Nov 20:52: notebooks/qhorizon_submission.ipynb built (scripts/build_notebook.py) and executed end to end:
  9.0 min, no errors. All reproducibility checks pass (zero difference, except main comparison: max one test row,
  float rounding fast_zz vs qiskit). RETRAIN_VQC path tested on seed 1: identical to saved. Control (e) and
  surrogate now use fast_zz / take an output dir; control results identical (diff 0.0).
- 27 Nov 21:03: Revisit items approved: (3) sweeps at 5 seeds, (4) VQC wide-range init, (1) VQC exact gradients +
  full equal budget, (2) thresholds from held-out training normals. Dropped: KDDTest-21 (no claim needs it), full
  entanglement as main model (sweep a showed no benefit). Report format: LaTeX (Omar). Main judge wants every
  figure accurate and purposeful; nothing extra.
- 27 Nov 21:15: src/vqc_fast.py (exact adjoint gradients) verified: states/outputs vs qiskit VQC <= 7.8e-16,
  gradient vs central finite differences <= 5.6e-10. Correction: the old VQC's early stop was genuine convergence
  (fast version reaches the same train acc 0.850, converged), not finite-difference noise.
  Full budget: 25 settings (reps 1-5 x scale 0.3/0.6/1.0/1.5/2.0; Claude's grid choice, flagged) x 5-fold x 5 seeds;
  ~50-60 min. Also scores 5,000 held-out training normals per seed for item 2.
- 27 Nov 21:20: Sweeps at 5 seeds done (results/gold_{a,b,c,f}_runs_5seeds.csv, gold_sweeps_5seeds_log.txt).
  (b) 2-dim effect holds: every model's unseen recall @5% FA is higher at 2 dims than at 8 on all 5 seeds.
  CONSEQUENCE FOR H4: logistic regression on 2 PCA features reaches 0.602 +- 0.035 unseen recall @5% FA, above the
  VQC's 0.523 on 8 features. H4 can only claim the VQC edge at equal features (8). Wording pending Omar.
- 27 Nov 21:24: VQC wide-range starts [-pi, pi] (10 fits): unseen recall @5% FA 0.564 +- 0.050, min 0.498
  (narrow starts: 0.542 +- 0.076, min 0.407). Not dependent on starting near zero.
- 27 Nov 22:08: VQC full equal budget done (results/gold_vqc_full_budget_runs.csv, _cv.csv, _summary.txt).
  Accuracy 0.771 (now tied with all models; reduced-budget VQC was 0.674). Unseen recall @5% test FA 0.569 +- 0.048,
  above every other model on 5/5 seeds; @1% FA 0.285 vs next best 0.089. BUT threshold-free AUC on unseen attacks:
  VQC 0.857 < random forest 0.885: the VQC's edge is at LOW false-alarm rates, not over all thresholds.
  Caveats: chosen reps = 5 (grid top) on 4/5 seeds, scale at grid top (2.0) on 1 seed; L-BFGS hit maxiter (150) on
  seeds 0 and 3. REVISIT: extend VQC grid (reps 6-8) and maxiter.
  Item 2 rerun with all VQC seeds: training-derived thresholds land at different test FA per model (VQC 1.9%, most
  ~9%, LogReg 5.4%), so they cannot rank detectors; report as a calibration-under-shift caveat.
- 27 Nov 22:30: FINDING (changes H4). Light cone of the VQC: readout Z_0 + linear CNOT chain means each layer adds one
  qubit to the backward light cone, so a VQC with r layers depends ONLY on the first r+1 PCA features (verified on
  src/vqc.py and src/vqc_fast.py: randomizing the other features changes the output by <= 8.9e-16). Consequences:
  the "8-qubit" VQC with 4-5 layers effectively uses 5-6 features; the "equal features (8)" framing of H4 is wrong.
  Explains identical seed-1 results at 4, 6 and 8 qubits (reps 4: features 0-4 in all three) and why CV picks the
  largest layer count. Links to the 2-dim finding (fewer features, better unseen recall for every model).
  2-qubit VQC 0.610 vs LogReg@2 0.602 (VQC higher 4/5 seeds); 4-qubit VQC 0.572 vs LogReg@4 0.539 (4/5).
  PENDING Omar: fair re-test at equal effective features + light-cone-restricted surrogate; H4 rewrite.
- 27 Nov 22:40: Matched-feature surrogate (results/gold_vqc_surrogate_matched_*): at k = 2, 4, 6 features the VQC beats
  the generic classical model of its own function class on unseen recall @5% FA (0.610 vs 0.468, 4/5; 0.572 vs 0.319,
  5/5; 0.552 vs 0.197, 5/5), equal accuracy. Plain logistic regression stays close to the VQC (1 to 9 points behind).
  fig_main reworked: right panel = unseen recall vs features actually used (2, 4, 6). Item 4 (wider VQC grid) dropped:
  more layers only reach more features. H4 direction approved: "simpler models generalize to new attacks; the VQC is
  simple by construction (light cone + 40 parameters)".
- 27 Nov 22:51: Tuned RF/GB references (results/gold_fairness_extras_runs.csv): no conclusion changes. Notebook rebuilt
  with final results (full-budget VQC loaded, RETRAIN_VQC / RETRAIN_REFERENCES flags; light-cone check; matched surrogate;
  5-seed sweeps; training-threshold caveat; figures): 12.2 min, 0 errors, all reproducibility checks pass.
  Report draft complete except repo link, AI-use approval and who-did-what (4 pages).
- 27 Nov 23:10: Significance (results/gold_significance.csv): H1 ties p >= 0.38; VQC(8q) vs every model unseen@5%
  paired t p = 0.0006 to 0.04; VQC vs matched surrogate pooled 14/15, p < 1e-4; fewer features help p = 0.002 to 0.011.
  CORRECTION: VQC vs logistic regression at equal features pooled 12/15 but paired t p = 0.12 -> "matches", not
  "ahead". Earlier one-sided p-values quoted in chat corrected to two-sided.
  VQC shot noise at inference (results/gold_vqc_shots_*): 8q unseen@5% 0.569 exact, 0.568 @1000, 0.554 @100; robust,
  unlike kernels. Report H4 rewritten; limitations paragraph added. Notebook section 10 added (shots + significance).
- 27 Nov 23:20: Report table overflowed the page (Omar). Fixed: shorter model names, F1 column dropped (tracks accuracy, no claim), resizebox safety, quantum/classical rule, caption updated. 0 overfull boxes, 4 pages.
- 27 Nov 23:30: Omar's clean rerun failed: laptop had stale src/kernels.py and src/vqc.py (15 files out of date, 8 missing; some syncs had copied files before their last edit). Resynced all; verified by MD5 that all 26 code/notebook/report files on the laptop are identical to the workspace. Laptop runs Python 3.14 (workspace 3.13); pinned packages installed fine.
- 27 Nov 23:32: Slides built as an editable deck (Omar's choice): 6 talk slides (cover, setup, tie, why, VQC, takeaways) + 5 backup slides (shots, surrogate, light cone, data checks, thresholds/limits), speaker notes with presenter placeholders. Charts are slide versions of the report figures (scripts/make_figures.py slides). Preview checked: no overflow; light-cone labels fixed. Deck: https://claude.ai/artifact/PoA5ZiXhnX1fayjqbjcWgE
- 27 Nov 23:58: Clean rerun on Omar's laptop PASSED (Python 3.14, i7-1185G7): 0 errors, all 8 reproducibility checks within 0.004 (largest: matched surrogate, solver differences across CPUs), main table byte-identical; 25.0 min. Colab support dropped (Omar). Runtime/tolerance wording updated in README, report, notebook header and takeaways slide. The notebook executed on Omar's laptop (with its outputs) is the submission copy.
- 28 Nov 18:05: Found that results/scores/ was never synced to the laptop: there, the VQC shot-noise section crashed inside a subprocess and the training-threshold table silently dropped the VQC row, while the notebook reported 0 errors. Fixed: notebook run() helper raises on any script failure; threshold script raises on missing VQC scores (tested: both exit 1 when a score file is missing); the 40 VQC score files (4.3 MB) ship in the repo, other scores gitignored. Clean rerun: 20.6 min, 0 errors, VQC rows present. Submission notebook = this run. Omar creates and pushes the GitHub repo himself; Claude is not a git contributor; AI-use statement stays (competition rule).

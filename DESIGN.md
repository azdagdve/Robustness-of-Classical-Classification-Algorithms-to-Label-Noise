# DESIGN.md: full benchmark design

Project: *Robustness of Classical Classification Algorithms to Label Noise: An Empirical Benchmark*.
This file records every design decision of the full run. It was written and committed **before**
any full-run model was fitted. The only results seen before writing it are the pilot runs (3 and 6
datasets, November) and the clean (0% noise) screening of rule 5 below. Changes made after the
commit are listed under *Amendments* at the end, with date and reason.

Code: `benchmark/` (`select_datasets.py`, `noise_matched.py`, `common.py`, `run_full.py`,
`aggregate.py`, `analyze.py`). The pilot files (`run_pilot.py`, `noise.py`, `pilot*_*`) are not changed.

## 1. Research questions and hypotheses
- Main: How does increasing label noise affect the performance of classical classifiers, and which factors determine their robustness?
- RQ1: Does the noise type (symmetric vs class-dependent) change how algorithms degrade?
- RQ2 (exploratory): Which dataset characteristics (size, features, classes, imbalance) are associated with robustness?
- RQ3: Do hyperparameters (Decision Tree leaf size, KNN k) change robustness?
- H1: Random Forest loses less than a single Decision Tree.
- H2: Boosting degrades faster than bagging (tested with equal base learners: depth-3 trees).
- H3: Class-dependent noise hurts more than symmetric noise at the same noise level.
- H4: Robustness is higher on larger datasets (tested inside RQ2).

## 2. Datasets
Candidates: all 72 datasets of OpenML-CC18 (suite 99). CC18 itself already requires 500 to 100,000
rows, at least 20 observations per class, minority/majority ratio above 0.05 and fewer than 5,000
features [12]. All six pilot datasets (31, 37, 54, 40984, 1494, 1464) are in the suite.

Rules, applied in this order (first failed rule recorded in `results/full/dataset_selection.csv`):
1. Rows <= 10,000 (compute budget). Checked on OpenML metadata; larger datasets are not downloaded.
2. <= 500 features **after one-hot encoding** of categorical features (missing values are imputed, so they do not count as a level).
3. <= 20 classes.
4. Several versions or views of one source: keep the lowest OpenML id. In CC18 this applies to the `mfeat-*` series (six feature sets of the same digits; `mfeat-factors`, id 12, kept) and to `dna` (40670), a binarised version of the splice-junction data in `splice` (46, kept).
5. Clean screening: the 6 main classifiers, seed 0, stratified 5-fold CV, clean labels. Exclude a dataset if the **best** clean balanced accuracy is below 1/K + 0.10.
6. More than 20 left: random sample of 20 with `pandas.DataFrame.sample(20, random_state=2026)`. (Fewer than 12 left would have raised the row limit to 20,000; not needed.)

Outcome: 72 candidates; rule 1 excluded 16, rule 2 excluded 4 (isolet, cnae-9, Bioresponse,
Internet-Advertisements), rule 3 none beyond these, rule 4 excluded 6 (5 `mfeat-*` views, `dna`),
rule 5 excluded 1 (`analcatdata_dmft`, best 0.218 < 0.267), rule 6 left out 25 of 45 by the random
sample. Blood-transfusion passes rule 5 (best 0.638 >= 0.600) and is in the sample.

The 20 datasets (`results/full/full_datasets.csv`): breast-w, diabetes, sick, spambase, splice,
satimage, analcatdata_authorship, pc4, kc1, pc1, banknote-authentication,
blood-transfusion-service-center, qsar-biodeg, semeion, wdbc, GesturePhaseSegmentationProcessed,
cylinder-bands, dresses-sales, texture, wilt. 13 binary, 7 multi-class (3 to 11 classes);
500 to 9,873 rows; imbalance ratio 0.057 to 1.0.

Target column: the CC18 task's target (`task.target_name`). Labels are encoded to 0..K-1 with
`LabelEncoder` (alphabetical), which fixes the class order used by the noise rules.

## 3. Classifiers (scikit-learn 1.9.0)
Every model gets `random_state = seed` where it has one; `n_jobs = 1` inside models (parallelism is over CV cells).

| Name | Definition | Role |
|---|---|---|
| KNN (k=5) | `KNeighborsClassifier(n_neighbors=5)` | main |
| Naive Bayes | `GaussianNB()` | main |
| Decision Tree | `DecisionTreeClassifier()` (defaults, min_samples_leaf=1) | main |
| Random Forest | `RandomForestClassifier(n_estimators=100)` | main |
| Logistic Regression | `LogisticRegression(max_iter=2000)` | main |
| AdaBoost | `AdaBoostClassifier()` (default: 50 depth-1 stumps, SAMME) | main |
| AdaBoost-d3 | `AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=3), n_estimators=50)` | H2 only |
| Bagging-d3 | `BaggingClassifier(estimator=DecisionTreeClassifier(max_depth=3), n_estimators=50)` | H2 only |
| Decision Tree (leaf=10), (leaf=50) | `DecisionTreeClassifier(min_samples_leaf=10 / 50)` | RQ3 only |
| KNN (k=1), (k=15) | `KNeighborsClassifier(n_neighbors=1 / 15)` | RQ3 only |

Fully grown trees are not used inside AdaBoost (sklearn stops boosting after one tree with zero
training error). The main Friedman analysis uses only the 6 main classifiers.

Preprocessing (identical for all models, inside the pipeline, fitted on the training fold only):
numeric features: median imputation + standardisation; categorical features: most-frequent
imputation + one-hot encoding (`handle_unknown="ignore"`, dense). Features that are entirely
missing are dropped by the imputer (this happens for `TBG` in `sick`).

## 4. Noise
Only training labels are corrupted; test labels are never changed (asserted after every fit and
after every dataset). Levels x = 0, 0.1, 0.2, 0.3, 0.4 (0.4 cap: at 0.5 binary labels carry no
information [1]; [6] uses 0 to 40%).

- **Symmetric (NCAR)** [1], [8]: exactly round(x * n) training labels, chosen uniformly at random,
  each moved to a class drawn uniformly from the other K - 1 classes (`noise.add_symmetric_noise`, unchanged from the pilot).
- **Class-dependent (NAR), multi-class** [1], [2]: class c flips to class (c + 1) mod K; exactly
  round(x * n_c) labels per class (unchanged pilot rule). The flipped fraction is x up to rounding,
  so it is already matched to symmetric noise. The target class (c + 1) mod K is arbitrary: it
  follows the alphabetical label encoding, not class similarity.
- **Class-dependent (NAR), binary: matched rule (new, `noise_matched.py`)**. Minority flip rate =
  0.5 x majority flip rate, majority rate calibrated so the flipped fraction in the training fold
  equals x: r_maj = x / (pi_maj + 0.5 pi_min), r_min = 0.5 r_maj, with pi from the training-fold
  class counts (tie: smaller label index is the majority). Exactly round(r_maj n_maj) majority and
  round(r_min n_min) minority labels flip to the other class, so the effective noise is within 1/n
  of x. For x <= 0.4, r_maj + r_min < 1 (Natarajan et al. condition [7]). This replaces the pilot's
  binary rule (rates x and 0.5x), whose flipped fraction was only about 0.34 at a nominal 40%.
- Random streams: one generator per (seed, dataset id, fold, noise type, level):
  `numpy.random.default_rng([seed, did, fold, type_index, round(100 x)])`, type_index 0 = symmetric,
  1 = class-dependent (same definition as the pilot). One noisy label vector per cell, shared by
  all classifiers, including classifiers run at a later stage.
- The 0% cell is fitted once per fold and its result is used for both noise types.
- Logged per noisy training fold: `effective_noise` (fraction of changed labels),
  `minority_share_clean` and `minority_share_noisy` (share of the training fold's smallest class
  before and after noise), to check whether class-dependent noise rebalances the training labels.

## 5. Protocol
- Stratified 5-fold CV (`shuffle=True, random_state=seed`); noise injected inside each training fold.
- Seeds: target `[0, 1, 2, 3, 4]`. **Stage A** runs seeds 0-2 for the 6 main classifiers + AdaBoost-d3
  and Bagging-d3 and produces the full analysis. **Stage B** adds the RQ3 classifiers (seeds 0-2),
  then seeds 3 and 4 for all classifiers, if the time projected from Stage A allows (rule: 5 seeds
  only if the projected total is at most 2 hours; deadline 9 Dec morning). The analysis uses, per
  classifier, all seeds finished for every dataset; the number of seeds is reported in every summary.
- Resumable runner: each (dataset, seed, classifier group) is saved as its own file in
  `results/full/raw/` and skipped on restart; time per chunk in `results/full/run_log.txt`.
- Long jobs run under `caffeinate -i` on a MacBook (Apple M5, 10 cores), 8 parallel CV cells.

## 6. Metrics
All on the clean test fold, accuracies as fractions in [0, 1].
- Balanced accuracy (main); macro-F1 with `zero_division=0` (secondary).
- RLA_x = (A_0 - A_x) / A_0 and ELA_x = (1 - A_x) / A_0 [8], with A = balanced accuracy averaged
  over folds and seeds per dataset (ELA and RLA are computed from the averages, not per fold).
  Lower is more robust. Primary robustness score: **ELA_40**.
- AUC: area under the balanced-accuracy curve over x in [0, 0.4] (trapezoid), divided by 0.4, so it
  is the mean balanced accuracy over the noise range (higher = better).
- No ELA denominator is near zero: rule 5 guarantees a best clean balanced accuracy of at least
  1/K + 0.1; the smallest clean A_0 of any classifier is reported in REPORT.md.

## 7. Statistics (`analyze.py`)
Unit = dataset (average over folds and seeds first); N = 20. alpha = 0.05, two-sided.
- **Main comparison**: Friedman test over datasets on ELA_40 for the 6 main classifiers, separately
  for each noise type; average ranks (rank 1 = lowest ELA_40); Nemenyi post-hoc (scikit-posthocs)
  and a critical-difference diagram (CD = q_0.05 sqrt(k(k+1)/(6N)), q from Demsar 2006 [10]).
  Exploratory: pairwise Wilcoxon signed-rank tests for all 15 pairs, Holm-corrected within each
  noise type [11]. Friedman on AUC and RLA_40 as secondary metrics.
- **H1**: Wilcoxon RF vs DT on ELA_40, both noise types, Holm over the 2 tests. Secondary: AUC, RLA_40.
- **H2**: Wilcoxon AdaBoost-d3 vs Bagging-d3 on ELA_40 and on AUC (Holm over the 2 noise types per
  metric). Secondary: AdaBoost (stumps) vs Random Forest on ELA_40.
- **H3**: per main classifier, paired by dataset: ELA_40 class-dependent vs symmetric (Wilcoxon,
  Holm over the 6 classifiers); median paired difference; repeated separately for binary (13) and
  multi-class (7) datasets (exploratory, small N). Check that effective noise equals x.
- **H4 / RQ2** (exploratory): Spearman correlation of ELA_40, RLA_40 and AUC with log10(samples),
  features after one-hot, classes and imbalance ratio, per main classifier and for the mean over the
  6 classifiers; Benjamini-Hochberg over all correlations of the table.
- **RQ3**: Decision Tree leaf size {1, 10, 50} and KNN k {1, 5, 15}: ELA_40 and AUC per setting;
  Friedman (k = 3) plus pairwise Wilcoxon with Holm.
- Effect sizes next to every p-value: median paired difference and matched-pairs rank-biserial
  correlation r = (R+ - R-)/(R+ + R-). Zero differences are dropped (Wilcoxon default).
- A non-significant test is reported as such; no claim is made from it.

## 8. Outputs
`results/full/`: `dataset_selection.csv`, `screening_clean.csv`, `full_datasets.csv`, `full_raw.csv`,
`full_summary.csv`, `full_robustness.csv`, `full_seed_summary.csv`, `full_seed_sd_by_dataset.csv`,
`environment.txt`, `run_log.txt`, `tables/` (CSV + LaTeX booktabs). `figures/full/`: PNG (300 dpi) + PDF.

## 9. Deviations from PROJECT_NOTES.md
- 20 datasets instead of 12 to 15 (rule 6 cap of FULL_RUN_TASK.md).
- Binary class-dependent noise uses the matched rule (section 4), not the fixed rates x / 0.5x.
- H2 is tested with equal depth-3 base trees for boosting and bagging, in addition to the main AdaBoost-vs-RF contrast.

## Amendments
- **2026-12-08, after Stage A (factual correction):** the 20 datasets are **14 binary and 6
  multi-class** (splice, satimage, analcatdata_authorship, semeion, GesturePhaseSegmentationProcessed,
  texture), not 13 / 7 as written in section 2. Section 2's count was a counting error; the dataset
  list itself is unchanged.
- **2026-12-08, seeds:** Stage A (8 classifiers, 3 seeds, 20 datasets) took 607 s of wall time.
  The projected time for 5 seeds of all 12 classifiers is well under the 2-hour limit, so Stage B
  runs seeds 3 and 4 and the final analysis uses **5 seeds** for every classifier. Stage A outputs
  (3 seeds) are kept in `results/full/stageA_3seeds/` and `figures/full/stageA_3seeds/`.

# REPORT.md: full benchmark run (facts only)

Design: [DESIGN.md](DESIGN.md) (git `633f249`, committed before the full run; amendment `1b32ea9`).
All numbers below are from the final run: 20 datasets, 12 classifiers, **5 seeds**, 5-fold CV,
unit of analysis = dataset (mean over folds and seeds). ELA and RLA: lower = more robust; AUC and
balanced accuracy (BA): higher = better. No interpretation is given here.

## Checkpoints
- 2026-12-08: `python -m pytest -q` before any change: **37 passed**. After adding `noise_matched.py` and `tests/test_noise_matched.py` (88 new tests): **125 passed**. Final run at the end: **125 passed**.
- 2026-12-08 02:12: dataset selection done (20 datasets); DESIGN.md committed (git `633f249`) before the full run.
- 2026-12-08 02:26: **Stage A done.** 8 classifiers (6 main + AdaBoost-d3, Bagging-d3) x 20 datasets x 3 seeds; 24,000 rows; analysis, figures 1-6 and tables written. Snapshot kept in `results/full/stageA_3seeds/` and `figures/full/stageA_3seeds/`.
- 2026-12-08 02:38: **Stage B done.** RQ3 classifiers (seeds 0-4) and seeds 3-4 for the core classifiers; final aggregation and analysis on 5 seeds; figure 7 added. DESIGN.md amendment committed (`1b32ea9`).

## Datasets
- Candidates: 72 OpenML-CC18 datasets. All six pilot datasets (31, 37, 54, 40984, 1494, 1464) are in the suite.
- Rule 1 (rows > 10,000): 16 excluded. Rule 2 (> 500 features after one-hot): 4 (isolet, cnae-9, Bioresponse, Internet-Advertisements). Rule 3 (> 20 classes): none beyond those (isolet already failed rule 2). Rule 4 (same source): 6 (mfeat-fourier, -karhunen, -morphological, -zernike, -pixel; dna). Rule 5 (clean screening): 1 (analcatdata_dmft, best clean BA 0.218 < 1/6 + 0.1 = 0.267). Rule 6: 45 passed, 20 drawn with seed 2026; the other 25 left out: kr-vs-kp, balance-scale, mfeat-factors, cmc, optdigits, credit-approval, credit-g, tic-tac-toe, vehicle, eucalyptus, vowel, pc3, kc2, first-order-theorem-proving, ilpd, madelon, ozone-level-8hr, phoneme, wall-robot-navigation, churn, MiceProtein, car, steel-plates-fault, segment, climate-model-simulation-crashes.
- The 20-row limit fallback was not needed.
- **Used (20):** breast-w, diabetes, sick, spambase, splice, satimage, analcatdata_authorship, pc4, kc1, pc1, banknote-authentication, blood-transfusion-service-center, qsar-biodeg, semeion, wdbc, GesturePhaseSegmentationProcessed, cylinder-bands, dresses-sales, texture, wilt. **14 binary, 6 multi-class** (3 to 11 classes), 500 to 9,873 rows, 4 to 287 features after one-hot, imbalance ratio 0.057 to 1.0 (`results/full/full_datasets.csv`, `tables/table_datasets.*`).
- **Blood-transfusion survives rule 5** (best clean BA 0.638 ≥ 0.600) and is in the random sample.
- Pilot datasets in the final set: diabetes, qsar-biodeg, blood-transfusion. credit-g, vehicle and segment passed rules 1-5 but were not drawn by rule 6.

## Settings (as in DESIGN.md)
- Main classifiers: KNN (k=5), Naive Bayes, Decision Tree, Random Forest (100 trees), Logistic Regression (max_iter=2000), AdaBoost (stumps). H2: AdaBoost-d3, Bagging-d3 (depth-3 trees, 50 estimators). RQ3: Decision Tree min_samples_leaf 10 / 50, KNN k 1 / 15.
- Noise levels 0, 10, 20, 30, 40%; symmetric and class-dependent (binary: matched rule; multi-class: c → (c+1) mod K). Training labels only.
- Stratified 5-fold CV, seeds 0-4, `random_state` everywhere; 0% cell shared by both noise types.

## Runtime
Apple M5 (10 cores), 8 parallel CV cells, `caffeinate -i`. Python 3.14.6, scikit-learn 1.9.0 (full list: `results/full/environment.txt`).
- Selection incl. downloads and clean screening: about 2 min.
- Smoke test (breast-w, Gesture, seed 0): 55 s. Stage A core seeds 0-2: 607 s. RQ3 seeds 0-2: 53 s. Core seeds 3-4: 526 s. RQ3 seeds 3-4: 50 s. **Total model fitting: 1,291 s (21.5 min)**; 200 chunks, 60,000 result rows. Per-chunk times: `results/full/run_log.txt` (largest: GesturePhaseSegmentation, about 50 s per seed for the 8 core classifiers).
- `aggregate.py` + `analyze.py`: under 1 min.

## Noise checks
- Effective noise equals x: mean over all cells 0.1000 / 0.1999 / 0.2999 / 0.4001 (class-dependent) and 0.1000 / 0.2000 / 0.3000 / 0.4001 (symmetric); largest single deviation 0.0019 (class-dependent), 0.0011 (symmetric), within 1/n of the training fold (`tables/table_effective_noise.*`).
- Test labels: unchanged (assertion after every fit and every dataset; no failure).
- Minority share of the training labels (binary datasets, mean over 14): clean 0.270, after 40% symmetric noise 0.454, after 40% class-dependent noise 0.539. In multi-class datasets the smallest class's share rises less (e.g. satimage 0.097 → 0.130 sym / 0.143 cd; texture and semeion unchanged). Per dataset: `tables/table_minority_share.*`.

## Key numbers (5 seeds)
### Main comparison, 6 classifiers, ELA_40 (`tables/table_classifier_summary.*`, `table_tests.*`, fig. 3)
| Noise | Friedman chi2 (df 5) | p | Nemenyi CD | Average ranks (1 = lowest ELA_40) |
|---|---|---|---|---|
| symmetric | 15.29 | 0.0092 | 1.69 | RF 2.60, LR 3.05, AdaBoost 3.10, KNN 3.80, NB 3.80, DT 4.65 |
| class-dependent | 22.40 | 0.00044 | 1.69 | RF 2.20, LR 2.95, AdaBoost 3.35, KNN 3.70, NB 4.05, DT 4.75 |

Mean ELA_40 (sym / cd): RF 0.428 / 0.450, LR 0.521 / 0.548, AdaBoost 0.531 / 0.599, KNN 0.529 / 0.537, NB 0.587 / 0.629, DT 0.627 / 0.605.
Secondary metrics, Friedman: AUC p = 0.0017 (sym), 0.00021 (cd); RLA_40 p = 2.6e-6 (sym), 1.8e-5 (cd).
Pairwise Wilcoxon (15 pairs, Holm): significant only KNN−RF (sym p_adj = 1.4e-4, median diff +0.077, r = 0.97; cd p_adj = 0.0037, +0.066, r = 0.86) and DT−RF (sym p_adj = 6.7e-4, +0.112, r = 0.92; cd p_adj = 8.6e-5, +0.133, r = 0.98). All 15 pairs: `tables/table_pairwise.*`. Nemenyi p-values: `tables/nemenyi_p_*.csv`.

### H1: Random Forest vs Decision Tree (Wilcoxon, N = 20, Holm over 2)
- ELA_40, RF − DT: symmetric median −0.112, W = 8, p_adj = 4.8e-5, r = −0.92; class-dependent median −0.133, W = 2, p_adj = 1.1e-5, r = −0.98.
- Secondary: AUC RF − DT +0.100 (sym, p_adj 1.3e-5), +0.095 (cd, p_adj 3.8e-6); RLA_40 −0.085 (sym, p_adj 9.7e-4), −0.067 (cd, p_adj 9.7e-4).

### H2: AdaBoost-d3 vs Bagging-d3 (Wilcoxon, N = 20, Holm over the 2 noise types per metric)
- ELA_40, Ada-d3 − Bag-d3: symmetric median +0.003, p_adj = 1.0, r = −0.11; class-dependent −0.022, p_adj = 1.0, r = −0.17. AUC: +0.009 (p_adj 0.66), +0.007 (p_adj 0.76). **Not significant.**
- Mean clean BA differs: AdaBoost-d3 0.807, Bagging-d3 0.724. Mean RLA_40 (not tested): AdaBoost-d3 0.187 / 0.218, Bagging-d3 0.058 / 0.083 (sym / cd).
- Secondary, AdaBoost (stumps) − RF on ELA_40: sym −0.004 (p_adj 0.31), cd +0.017 (p_adj 0.31). Not significant.

### H3: class-dependent minus symmetric ELA_40, per classifier (Wilcoxon, Holm over 6) (fig. 5)
- All 20 datasets: significant only for Decision Tree (median −0.021, W = 25, p_adj = 0.010, r = −0.76; class-dependent lower ELA). Others p_adj = 1.0: KNN −0.009, NB −0.014, RF +0.004, LR +0.036, AdaBoost +0.034.
- Binary datasets (N = 14): significant only KNN (median −0.031, p_adj = 0.010, r = −0.89). Others p_adj ≥ 0.12, all medians negative.
- Multi-class datasets (N = 6): no test significant after Holm (smallest possible exact p with N = 6 is 0.031; all p_adj = 0.19). Medians: KNN +0.123, NB +0.209, DT −0.020, RF +0.177, LR +0.155, AdaBoost +0.315.
- Paired differences per dataset: `tables/h3_paired_differences.csv`.

### H4 / RQ2: Spearman correlations (exploratory, N = 20, BH over 168 correlations) (fig. 6)
- Mean over the 6 classifiers: no correlation significant after BH. Largest: class-dependent RLA_40 vs classes rho = 0.647 (p = 0.002, p_BH = 0.057); vs imbalance ratio rho = 0.562 (p_BH = 0.12). log10(samples) vs ELA_40: rho = −0.035 (sym), −0.006 (cd).
- Per classifier, 3 of 168 significant after BH, all class-dependent RLA_40: Naive Bayes vs classes rho = 0.748 (p_BH = 0.013), Decision Tree vs classes rho = 0.687 (p_BH = 0.046), Random Forest vs imbalance ratio rho = 0.774 (p_BH = 0.010). Full table: `tables/rq2_spearman_all.csv`.

### RQ3: hyperparameters (fig. 7, `tables/table_rq3.*`)
- Decision Tree leaf 1 / 10 / 50, mean ELA_40: sym 0.627 / 0.582 / 0.529 (Friedman p = 3.9e-4), cd 0.605 / 0.587 / 0.561 (p = 0.0078). Mean AUC: sym 0.657 / 0.701 / 0.720 (p = 7.9e-5), cd 0.670 / 0.698 / 0.722 (p = 2.1e-4). Pairwise (Holm): all three pairs significant for sym ELA_40 and for AUC (both types); for cd ELA_40 none after Holm (p_adj 0.072-0.076).
- KNN k 1 / 5 / 15, mean ELA_40: sym 0.594 / 0.529 / 0.480 (Friedman p = 0.041), cd 0.577 / 0.537 / 0.511 (p = 0.0067). Mean AUC: sym 0.671 / 0.729 / 0.747 (p = 0.0029), cd 0.681 / 0.728 / 0.746 (p = 0.0020). Pairwise sym ELA_40: all three pairs p_adj = 0.036; cd ELA_40: only k=1 vs k=5 (p_adj = 0.028); AUC: k=1 vs 5 and k=1 vs 15 significant in both types, k=5 vs 15 significant only for cd (p_adj = 0.021).

### Seed variability
SD over the 5 seeds of the dataset-mean ELA_40 per classifier: at most 0.015 (`full_seed_summary.csv`). Largest per-dataset SD of ELA_40: 0.114 (sick, AdaBoost, symmetric) (`full_seed_sd_by_dataset.csv`).

### Sensitivity analysis (added 2026-12-08; `analyze.py --sensitivity-only`)
The main Friedman test, H1 and H3 (all on ELA_40, same tests and Holm families as above) repeated on
two dataset subsets. All other outputs are unchanged (checked by hash). Files:
`tables/sensitivity_tests.csv`, `tables/sensitivity_ranks.csv`, `tables/sensitivity_datasets.csv`.
- **S1, without texture and GesturePhaseSegmentationProcessed** (N = 18).
- **S2, clean BA >= 0.60 for all 6 main classifiers** (N = 14). Excluded: GesturePhaseSegmentationProcessed, blood-transfusion-service-center, dresses-sales, kc1, pc1, texture.

| Test | All (N = 20) | S1 (N = 18) | S2 (N = 14) |
|---|---|---|---|
| Friedman, symmetric | chi2 15.29, p = 0.0092 | chi2 13.87, p = 0.016 | chi2 16.57, p = 0.0054 |
| Friedman, class-dependent | chi2 22.40, p = 0.00044 | chi2 20.76, p = 0.00090 | chi2 21.10, p = 0.00077 |
| H1 RF − DT, symmetric | −0.112, p_adj 4.8e-5, r −0.92 | −0.105, p_adj 1.9e-4, r −0.91 | −0.126, p_adj 2.4e-4, r −0.98 |
| H1 RF − DT, class-dependent | −0.133, p_adj 1.1e-5, r −0.98 | −0.120, p_adj 4.6e-5, r −0.98 | −0.142, p_adj 2.4e-4, r −1.00 |
| H3 Decision Tree (cd − sym) | −0.021, p_adj 0.010, r −0.76 | −0.026, p_adj 0.028, r −0.73 | −0.028, p_adj 0.0037, r −0.94 |
| H3, other 5 classifiers | all p_adj = 1.0 | all p_adj = 1.0 | p_adj 0.86 (AdaBoost) to 1.0 |

(H1/H3 cells: median paired difference, Holm-adjusted p, rank-biserial r.) In all three sets, the
same tests are significant at alpha = 0.05 and the median differences have the same sign.
Random Forest has the lowest and Decision Tree the highest average rank for both noise types in
all three sets (`sensitivity_ranks.csv`).

## Unexpected observations and problems
1. **Noise did not reduce BA in 40 of 480 dataset x classifier x type cells** (BA at 40% ≥ clean BA). By dataset: pc1 10, kc1 8, pc4 5, blood-transfusion 3, dresses-sales 3, sick 3, texture 3, satimage 2, semeion 2, wilt 1. 26 of the 40 are class-dependent, 14 symmetric. Examples (main classifiers): kc1 AdaBoost cd 0.573 → 0.691; kc1 LR cd 0.592 → 0.680; pc1 LR cd 0.554 → 0.610; blood-transfusion LR cd 0.547 → 0.593; sick AdaBoost cd 0.877 → 0.925; semeion NB sym 0.778 → 0.805.
2. **texture, AdaBoost (stumps):** clean BA 0.494, then 0.756 / 0.759 / 0.773 / 0.760 at 10-40% symmetric noise; ELA_40 on texture is therefore not comparable to the other classifiers.
3. **ELA_40 > 1 in 25 cells** (22 on GesturePhaseSegmentationProcessed, 2 texture, 1 dresses-sales): happens when clean BA is low (Gesture: clean BA 0.34-0.59 depending on classifier). No denominator is near zero: smallest clean BA of any cell is 0.343 (Gesture, Naive Bayes).
4. **Datasets close to the rule-5 threshold:** dresses-sales clean BA 0.500-0.589 depending on classifier (Naive Bayes 0.500, Decision Tree 0.519); rule 5 uses the best classifier at seed 0 (0.623). Blood-transfusion clean BA 0.547-0.623.
5. **Logistic Regression on sick and wilt** (imbalanced, minority share 0.06 / 0.05) drops to about 0.50-0.58 BA already at 10% symmetric noise (sick 0.798 → 0.578; wilt 0.633 → 0.504).
6. **Bagging-d3 and AdaBoost-d3 differ in clean BA** (0.724 vs 0.807), which enters ELA via A_0.
7. **Symmetric noise also shifts the label balance** in binary data (minority share 0.270 → 0.454 at 40%), not only class-dependent noise (→ 0.539).
8. **sick has a feature (TBG) with no observed values**; the imputer drops it (scikit-learn UserWarning, 2,160 times in the Stage A log; harmless).
9. **DESIGN.md counting error:** the first commit said 13 binary / 7 multi-class; the correct split is 14 / 6 (amendment `1b32ea9`, dataset list unchanged).
10. Deviations from FULL_RUN_TASK.md: raw results are saved per (dataset, seed, classifier group) (`results/full/raw/raw_<dataset>_s<seed>_<group>.csv`), not one file per dataset, so stages and seeds could be added without rerunning. The new noise rule lives in a new module `noise_matched.py` so that the pilot's `noise.py` stays unchanged. Additional outputs not requested: `full_seed_sd_by_dataset.csv`, `tables/tests_all.csv`, `tables/table_minority_share.*`, `tables/table_effective_noise.*`, Stage A snapshot.
11. Git commits use a placeholder author ("Label-noise project", noreply@example.com) because no git identity was configured; change with `git commit --amend --reset-author` if needed. The pilot files and unrelated files in the project folder are not committed.

## Files to bring back
- `benchmark/REPORT.md`, `benchmark/DESIGN.md`
- `benchmark/results/full/*.csv` (full_datasets, dataset_selection, screening_clean, full_summary, full_robustness, full_seed_summary, full_seed_sd_by_dataset, full_raw (10 MB)) and `environment.txt`, `run_log.txt`
- `benchmark/results/full/tables/*` (CSV + `.tex`)
- `benchmark/figures/full/*` (PNG 300 dpi + PDF): fig1_degradation, fig2_per_dataset_symmetric / _class_dependent, fig3_cd_diagrams, fig4_heatmap_ela40, fig5_h3_paired_differences, fig6_rq2_traits, fig7_rq3_hyperparameters

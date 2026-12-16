# Robustness of Classical Classification Algorithms to Label Noise: An Empirical Benchmark

Code, results and analysis for the Scientific Writing project (HS 2026, University of Basel) by Azad Ağdeve.

## What this repository does

Training labels are often wrong. This benchmark measures how much balanced accuracy six classical classifiers lose when 0 to 40% of the **training** labels are corrupted, evaluated on **clean** test data.

- **Data:** 20 datasets from OpenML-CC18 (14 binary, 6 multi-class), selected by six fixed rules (`select_datasets.py`).
- **Classifiers:** KNN (k=5), Gaussian Naive Bayes, Decision Tree, Random Forest, Logistic Regression, AdaBoost (stumps). Additional models for H2 (AdaBoost vs. Bagging, depth-3 trees) and RQ3 (Decision Tree leaf size 10/50, KNN k = 1/15).
- **Noise:** symmetric (NCAR) and class-dependent (NAR) noise, with matched effective noise rates (`noise_matched.py`).
- **Protocol:** stratified 5-fold cross-validation, noise added inside each training fold only, seeds 0 to 4.
- **Metrics:** balanced accuracy, relative loss of accuracy (RLA), equalized loss of accuracy (ELA, primary measure ELA at 40% noise), AUC of the degradation curve.
- **Statistics:** the dataset is the unit of analysis (N = 20); Friedman + Nemenyi, Wilcoxon + Holm, Spearman + Benjamini-Hochberg, effect sizes.

Main findings (details in the paper and in `REPORT.md`): Random Forest was the most robust classifier on average and the single Decision Tree the least robust; boosting and bagging with the same base trees did not differ significantly; class-dependent noise was not more harmful than symmetric noise; no dataset characteristic was significant after correction; larger leaves and more neighbours lowered the ELA.

## Setup

Python 3.14 and scikit-learn 1.9 were used (see `results/full/environment.txt`); recent Python 3 versions should work.

```bash
pip install -r requirements.txt
python -m pytest -q        # unit tests for noise, matched noise and metrics
```

## Reproducing the results

```bash
python select_datasets.py                          # selects the 20 datasets (downloads OpenML-CC18 data, about 2 min)
python run_full.py --group core --seeds 0 1 2      # six main classifiers, seeds 0-2
python run_full.py --group rq3  --seeds 0 1 2      # RQ3 / H2 classifiers
python run_full.py --group core --seeds 3 4
python run_full.py --group rq3  --seeds 3 4
python aggregate.py                                # combines the raw chunks into the summary CSV files
python analyze.py                                  # tests, tables, figures
python analyze.py --sensitivity-only               # only the sensitivity analysis
```

`run_full.py` saves each (dataset, seed, group) chunk and skips finished chunks when restarted. Fitting all models took about 21.5 minutes on an Apple M5 MacBook (60,000 result rows).

## Repository structure

| Path | Content |
|---|---|
| `select_datasets.py` | the six dataset selection rules |
| `common.py` | data loading, preprocessing pipeline, all classifiers |
| `noise.py`, `noise_matched.py` | symmetric and class-dependent noise; matched noise rule for binary data |
| `metrics.py` | balanced accuracy, macro-F1, RLA, ELA, AUC |
| `run_full.py` | full experiment |
| `aggregate.py` | combines raw results into summaries |
| `analyze.py` | statistical tests, tables, figures, sensitivity analysis |
| `run_pilot.py`, `plot_curves.py` | the earlier pilot (outputs not included) |
| `tests/` | unit tests |
| `DESIGN.md` | study design written before the full run |
| `REPORT.md` | results and deviations from the design |
| `results/full/full_raw.csv` | one row per seed, fold, noise cell and classifier |
| `results/full/full_summary.csv`, `full_robustness.csv` | means per dataset/classifier; ELA, RLA, AUC |
| `results/full/tables/` | all test and summary tables used in the paper |
| `results/full/*_log.txt` | run, selection and analysis logs |
| `figures/` | the figures of the paper (PDF) |

The intermediate per-chunk files (`results/full/raw/`) are not included; `full_raw.csv` contains the same rows.

## Notes

- Test labels are never changed; the code asserts this after every fit.
- Effective noise was checked in every training fold (mean within 0.0001 of the nominal level).
- Macro-F1 is recorded in the raw results but not analysed.
- Results depend on default hyperparameters and on 20 small and medium tabular datasets.

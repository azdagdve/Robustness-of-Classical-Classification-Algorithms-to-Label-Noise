"""Combine the raw chunks of run_full.py into the summary CSVs.

Usage:  python aggregate.py
Per classifier group, only seeds finished for EVERY dataset are used, so a
partly finished seed never mixes into the averages.

Writes to results/full/:
  full_raw.csv                 all rows (seeds used only)
  full_summary.csv             mean over folds and seeds per dataset x classifier x type x level,
                               with ELA, RLA (from the averaged accuracies) and effective noise
  full_robustness.csv          per dataset x classifier x type: clean, 40%, AUC, ELA_40, RLA_40,
                               macro-F1 clean / 40%
  full_seed_summary.csv        mean and SD over seeds of the dataset-mean scores, per classifier x type
  full_seed_sd_by_dataset.csv  SD over seeds per dataset x classifier x type
"""

from __future__ import annotations

import pandas as pd

from common import FULL_DIR, GROUPS
from metrics import degradation_auc, ela, rla

RAW_DIR = FULL_DIR / "raw"
KEYS = ["dataset", "classifier", "noise_type"]


def load_raw() -> pd.DataFrame:
    parts = [pd.read_csv(p) for p in sorted(RAW_DIR.glob("raw_*.csv"))]
    if not parts:
        raise SystemExit("no raw chunks found")
    raw = pd.concat(parts, ignore_index=True)
    n_ds = pd.read_csv(FULL_DIR / "full_datasets.csv").dataset.nunique()
    keep = []
    for group in GROUPS:
        g = raw[raw.group == group]
        if g.empty:
            continue
        per_seed = g.groupby("seed").dataset.nunique()
        complete = sorted(per_seed[per_seed == n_ds].index)
        print(f"group {group}: complete seeds {complete} "
              f"(partial: {sorted(set(per_seed.index) - set(complete))})")
        keep.append(g[g.seed.isin(complete)])
    return pd.concat(keep, ignore_index=True)


def robustness_of(g: pd.DataFrame) -> pd.Series:
    g = g.sort_values("noise_level")
    a0 = g.loc[g.noise_level == 0, "balanced_accuracy"].item()
    a40 = g.loc[g.noise_level == 0.4, "balanced_accuracy"].item()
    return pd.Series({
        "bal_acc_clean": a0, "bal_acc_40": a40,
        "AUC": degradation_auc(g.noise_level, g.balanced_accuracy),
        "ELA_40": ela(a40, a0), "RLA_40": rla(a40, a0),
        "macro_f1_clean": g.loc[g.noise_level == 0, "macro_f1"].item(),
        "macro_f1_40": g.loc[g.noise_level == 0.4, "macro_f1"].item(),
    })


def main():
    raw = load_raw()
    raw.to_csv(FULL_DIR / "full_raw.csv", index=False)
    n_seeds = raw.groupby("classifier").seed.nunique().rename("n_seeds")

    summ = (raw.groupby(KEYS + ["noise_level"], as_index=False)
               [["balanced_accuracy", "macro_f1", "effective_noise",
                 "minority_share_clean", "minority_share_noisy"]].mean())
    a0 = summ[summ.noise_level == 0].set_index(KEYS).balanced_accuracy
    a0_col = summ.set_index(KEYS).index.map(a0)
    summ["ELA"] = [ela(a, b) for a, b in zip(summ.balanced_accuracy, a0_col)]
    summ["RLA"] = [rla(a, b) for a, b in zip(summ.balanced_accuracy, a0_col)]
    summ = summ.merge(n_seeds, on="classifier")
    summ.to_csv(FULL_DIR / "full_summary.csv", index=False)

    rob = summ.groupby(KEYS).apply(robustness_of, include_groups=False).reset_index()
    rob = rob.merge(n_seeds, on="classifier")
    rob.to_csv(FULL_DIR / "full_robustness.csv", index=False)

    # per seed: average over folds, robustness per dataset
    per_seed = (raw.groupby(["seed"] + KEYS + ["noise_level"], as_index=False)
                   [["balanced_accuracy", "macro_f1"]].mean())
    rob_seed = (per_seed.groupby(["seed"] + KEYS)
                        .apply(robustness_of, include_groups=False).reset_index())
    metrics = ["bal_acc_clean", "bal_acc_40", "AUC", "ELA_40", "RLA_40"]
    sd_ds = rob_seed.groupby(KEYS)[metrics].std().add_suffix("_sd").reset_index()
    sd_ds.to_csv(FULL_DIR / "full_seed_sd_by_dataset.csv", index=False)
    by_seed = rob_seed.groupby(["seed", "noise_type", "classifier"])[metrics].mean()
    stats = by_seed.groupby(["noise_type", "classifier"]).agg(["mean", "std"])
    stats.columns = [f"{m}_{s}" for m, s in stats.columns]
    stats = stats.reset_index().merge(n_seeds, on="classifier")
    stats.to_csv(FULL_DIR / "full_seed_summary.csv", index=False)
    print(f"{len(raw)} raw rows, {raw.dataset.nunique()} datasets, "
          f"{raw.classifier.nunique()} classifiers -> summaries written")


if __name__ == "__main__":
    main()

"""Pilot run: a few OpenML-CC18 datasets, 6 classifiers, two noise types.

Usage:  python run_pilot.py
Writes, with <PREFIX> set below:
results/<PREFIX>_raw.csv (one row per seed x fold x classifier x noise cell),
results/<PREFIX>_summary.csv (averaged over folds and seeds, with ELA / RLA),
results/<PREFIX>_robustness.csv (degradation AUC, ELA@40%),
results/<PREFIX>_seed_summary.csv (mean and SD over seeds) and
results/<PREFIX>_datasets.csv (dataset traits for RQ2).
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import openml
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from metrics import balanced_accuracy, degradation_auc, ela, macro_f1, rla
from noise import effective_noise_rate, noisy_train_labels

# ---------------------------------------------------------------- settings
PREFIX = "pilot6"  # output file prefix; the 3-dataset pilot used "pilot"
DATASETS = {  # OpenML dataset id -> name; all six are in OpenML-CC18
    31: "credit-g",       # binary, 1000 rows, 13 categorical features
    37: "diabetes",       # binary, 768 rows, numeric
    54: "vehicle",        # 4 classes, 846 rows, numeric
    40984: "segment",     # 7 classes, 2310 rows, numeric, balanced
    1494: "qsar-biodeg",  # binary, 1055 rows, numeric
    1464: "blood-transfusion",  # binary, 748 rows, numeric (OpenML: blood-transfusion-service-center)
}
SEEDS = [0, 1, 2]                            # 5 for the final run if time allows
NOISE_LEVELS = [0.0, 0.1, 0.2, 0.3, 0.4]
NOISE_TYPES = ["symmetric", "class_dependent"]
N_FOLDS = 5
OUT_DIR = Path(__file__).resolve().parent / "results"
# -------------------------------------------------------------------------

N_CLASSES: dict[int, int] = {}  # filled while loading


def make_classifiers(seed: int) -> dict:
    return {
        "KNN (k=5)": KNeighborsClassifier(n_neighbors=5),
        "Naive Bayes": GaussianNB(),
        "Decision Tree": DecisionTreeClassifier(random_state=seed),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=-1),
        "Logistic Regression": LogisticRegression(max_iter=2000, random_state=seed),
        "AdaBoost": AdaBoostClassifier(random_state=seed),
    }


def make_preprocessor(categorical_cols, numeric_cols) -> ColumnTransformer:
    """One pipeline for every model; fitted on the training fold only."""
    numeric = Pipeline([("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler())])
    categorical = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                            ("onehot", OneHotEncoder(handle_unknown="ignore",
                                                     sparse_output=False))])
    return ColumnTransformer([("num", numeric, numeric_cols),
                              ("cat", categorical, categorical_cols)])


def load_dataset(did: int):
    d = openml.datasets.get_dataset(did, download_data=True)
    X, y, is_cat, names = d.get_data(target=d.default_target_attribute)
    cat_cols = [n for n, c in zip(names, is_cat) if c]
    num_cols = [n for n, c in zip(names, is_cat) if not c]
    X[cat_cols] = X[cat_cols].astype("object")  # uniform dtype for the imputer
    y_enc = LabelEncoder().fit_transform(y.astype(str))
    return X, y_enc.astype(int), cat_cols, num_cols


def dataset_traits(name, did, X, y) -> dict:
    counts = np.bincount(y)
    return {"dataset": name, "openml_id": did, "n_samples": len(y),
            "n_features": X.shape[1], "n_classes": len(counts),
            "imbalance_ratio": counts.min() / counts.max()}


def noise_rng(seed, did, fold, noise_type, level) -> np.random.Generator:
    """Independent, reproducible stream per cell; shared by all classifiers."""
    type_id = NOISE_TYPES.index(noise_type)
    return np.random.default_rng([seed, did, fold, type_id, int(round(level * 100))])


def run() -> pd.DataFrame:
    rows, traits = [], []
    for did, name in DATASETS.items():
        X, y, cat_cols, num_cols = load_dataset(did)
        traits.append(dataset_traits(name, did, X, y))
        y_original = y.copy()
        n_classes = int(y.max() + 1)
        N_CLASSES[did] = n_classes
        print(f"\n{name}: {X.shape[0]} rows, {X.shape[1]} features, {n_classes} classes")
        for seed in SEEDS:
            skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
            for fold, (tr, te) in enumerate(skf.split(X, y)):
                X_tr, X_te = X.iloc[tr], X.iloc[te]
                y_te = y[te].copy()
                for noise_type in NOISE_TYPES:
                    for level in NOISE_LEVELS:
                        y_tr = noisy_train_labels(y, tr, noise_type, level,
                                                  noise_rng(seed, did, fold, noise_type, level),
                                                  n_classes)
                        eff = effective_noise_rate(y[tr], y_tr)
                        for clf_name, clf in make_classifiers(seed).items():
                            model = Pipeline([("prep", make_preprocessor(cat_cols, num_cols)),
                                              ("clf", clf)])
                            t0 = time.perf_counter()
                            model.fit(X_tr, y_tr)
                            pred = model.predict(X_te)
                            secs = time.perf_counter() - t0
                            rows.append({
                                "dataset": name, "openml_id": did, "seed": seed, "fold": fold,
                                "noise_type": noise_type, "noise_level": level,
                                "effective_noise": eff, "classifier": clf_name,
                                "balanced_accuracy": balanced_accuracy(y_te, pred),
                                "macro_f1": macro_f1(y_te, pred), "fit_seconds": secs,
                            })
                # test labels must be exactly the clean ones after all cells
                assert np.array_equal(y_te, y_original[te]), "test labels were modified!"
            print(f"  seed {seed}: {N_FOLDS} folds done")
        assert np.array_equal(y, y_original), "label vector was modified!"
    OUT_DIR.mkdir(exist_ok=True)
    pd.DataFrame(traits).to_csv(OUT_DIR / f"{PREFIX}_datasets.csv", index=False)
    raw = pd.DataFrame(rows)
    raw.to_csv(OUT_DIR / f"{PREFIX}_raw.csv", index=False)
    return raw


def summarise(raw: pd.DataFrame):
    keys = ["dataset", "classifier", "noise_type", "noise_level"]
    summ = (raw.groupby(keys, as_index=False)
               [["balanced_accuracy", "macro_f1", "effective_noise"]].mean())
    a0 = (summ[summ.noise_level == 0]
          .set_index(["dataset", "classifier", "noise_type"])["balanced_accuracy"])
    a0_col = summ.set_index(["dataset", "classifier", "noise_type"]).index.map(a0)
    summ["ELA"] = [ela(a, b) for a, b in zip(summ.balanced_accuracy, a0_col)]
    summ["RLA"] = [rla(a, b) for a, b in zip(summ.balanced_accuracy, a0_col)]
    summ.to_csv(OUT_DIR / f"{PREFIX}_summary.csv", index=False)

    rob = (summ.groupby(["dataset", "classifier", "noise_type"])
               .apply(lambda g: pd.Series({
                   "bal_acc_clean": g.loc[g.noise_level == 0, "balanced_accuracy"].item(),
                   "bal_acc_40": g.loc[g.noise_level == 0.4, "balanced_accuracy"].item(),
                   "AUC": degradation_auc(g.noise_level, g.balanced_accuracy),
                   "ELA_40": g.loc[g.noise_level == 0.4, "ELA"].item(),
                   "RLA_40": g.loc[g.noise_level == 0.4, "RLA"].item(),
               }), include_groups=False)
               .reset_index())
    rob.to_csv(OUT_DIR / f"{PREFIX}_robustness.csv", index=False)
    return summ, rob


def sanity_checks(raw, summ, rob):
    pd.set_option("display.width", 200, "display.precision", 3,
                  "display.max_columns", None)
    print("\n=== Check 1: clean (0%) balanced accuracy, mean over folds and seeds ===")
    clean = (summ[(summ.noise_level == 0) & (summ.noise_type == "symmetric")]
             .pivot(index="classifier", columns="dataset", values="balanced_accuracy"))
    print(clean)
    # balanced accuracy of a constant / random guess is 1/K
    chance = raw.groupby("dataset")["openml_id"].first().map(
        lambda did: 1 / N_CLASSES[did])
    margin = clean - chance
    weak = margin[margin < 0.1].stack().dropna()
    print("All clean scores are at least 0.10 above chance (1/K)."
          if weak.empty else f"WARNING, within 0.10 of chance:\n{weak}")

    print("\n=== Check 2: drop from 0% to 40% symmetric noise ===")
    sym = rob[rob.noise_type == "symmetric"].copy()
    sym["drop"] = sym.bal_acc_clean - sym.bal_acc_40
    print(sym.pivot(index="classifier", columns="dataset", values="drop"))
    print(f"{(sym['drop'] > 0).sum()} of {len(sym)} dataset x classifier pairs lost accuracy.")

    print("\n=== Check 3: test labels and injected noise ===")
    print("Test labels compared with the originals after every fold: unchanged (assertions passed).")
    eff = (raw.groupby(["dataset", "noise_type", "noise_level"])["effective_noise"]
              .mean().unstack("noise_level"))
    print("Actual fraction of flipped training labels:")
    print(eff)


def seed_summary(raw: pd.DataFrame) -> pd.DataFrame:
    """Final summary as mean and SD over seeds.

    For each seed: average over folds per dataset, compute ELA_40 / RLA_40 / AUC
    per dataset, then average over datasets. The spread is across those
    per-seed values (seed-to-seed variability of the dataset-mean result).
    """
    keys = ["seed", "dataset", "classifier", "noise_type"]
    per = (raw.groupby(keys + ["noise_level"], as_index=False)
              .balanced_accuracy.mean())

    def per_cell(g):
        a0 = g.loc[g.noise_level == 0, "balanced_accuracy"].item()
        a40 = g.loc[g.noise_level == 0.4, "balanced_accuracy"].item()
        return pd.Series({"bal_acc_clean": a0, "bal_acc_40": a40,
                          "ELA_40": ela(a40, a0), "RLA_40": rla(a40, a0),
                          "AUC": degradation_auc(g.noise_level, g.balanced_accuracy)})

    cells = per.groupby(keys).apply(per_cell, include_groups=False).reset_index()
    by_seed = cells.groupby(["seed", "noise_type", "classifier"]).mean(numeric_only=True)
    stats = by_seed.groupby(["noise_type", "classifier"]).agg(["mean", "std"])
    stats.columns = [f"{m}_{s}" for m, s in stats.columns]
    stats = stats.reset_index().sort_values(["noise_type", "ELA_40_mean"])
    stats.to_csv(OUT_DIR / f"{PREFIX}_seed_summary.csv", index=False)

    print(f"\n=== Final summary: mean ± SD over {raw.seed.nunique()} seeds "
          f"(each seed = mean over {raw.dataset.nunique()} datasets) ===")
    cols = ["bal_acc_clean", "bal_acc_40", "ELA_40", "RLA_40", "AUC"]
    for nt, g in stats.groupby("noise_type", sort=False):
        print(f"\n{nt} noise (sorted by ELA_40, lower = more robust)")
        table = pd.DataFrame({c: [f"{m:.3f} ± {s:.3f}" for m, s in
                                  zip(g[f"{c}_mean"], g[f"{c}_std"])] for c in cols},
                             index=g.classifier)
        print(table.to_string())
    return stats


if __name__ == "__main__":
    t0 = time.perf_counter()
    raw = run()
    summ, rob = summarise(raw)
    sanity_checks(raw, summ, rob)
    seed_summary(raw)
    print(f"\n{len(raw)} model fits in {time.perf_counter() - t0:.0f} s. Results in {OUT_DIR}")

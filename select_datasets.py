"""Dataset selection for the full run (FULL_RUN_TASK.md, section 1).

Usage:  python select_datasets.py
Writes results/full/dataset_selection.csv (pass/fail and reason for every
OpenML-CC18 dataset), results/full/full_datasets.csv (traits of the selected
datasets) and results/full/screening_clean.csv (clean accuracies, rule 5).

Rules, in this order:
 1. rows <= ROW_LIMIT (10,000)
 2. <= 500 features after one-hot encoding of categorical features
 3. <= 20 classes
 4. several versions / views of one source: keep only the lowest OpenML id
 5. best clean balanced accuracy of the 6 main classifiers (seed 0, 5-fold CV)
    must be >= 1/K + 0.10
 6. more than 20 left: seeded random sample of 20 (seed 2026);
    fewer than 12: raise ROW_LIMIT to 20,000 and redo
Only dataset traits and clean (0% noise) accuracy are used.
"""

from __future__ import annotations

import re
import time

import numpy as np
import openml
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedKFold

from common import (CC18_SUITE, FULL_DIR, MAIN, load_dataset, make_pipeline,
                    onehot_width, traits)
from metrics import balanced_accuracy

ROW_LIMITS = [10_000, 20_000]
MAX_FEATURES = 500
MAX_CLASSES = 20
MIN_MARGIN = 0.10
MAX_DATASETS, MIN_DATASETS = 20, 12
SAMPLE_SEED = 2026
SCREEN_SEED, N_FOLDS = 0, 5
PILOT_IDS = [31, 37, 54, 40984, 1494, 1464]
N_JOBS = 8


SAME_SOURCE = {"dna": "splice"}  # dna = binarised version of the splice-junction data


def source_group(name: str) -> str:
    """Datasets that are views of one source share a group key.
    In CC18: the mfeat-* series (six feature sets of the same handwritten
    digits) and dna / splice (the same primate splice-junction sequences)."""
    m = re.match(r"^(mfeat)-", name)
    return m.group(1) if m else SAME_SOURCE.get(name, name)


def screen_one(X, y, cat_cols, num_cols, clf, fold, tr, te):
    model = make_pipeline(clf, SCREEN_SEED, cat_cols, num_cols)
    model.fit(X.iloc[tr], y[tr])
    return clf, fold, balanced_accuracy(y[te], model.predict(X.iloc[te]))


def clean_screen(did, target):
    X, y, cat_cols, num_cols = load_dataset(did, target)
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SCREEN_SEED)
    jobs = [(clf, f, tr, te) for f, (tr, te) in enumerate(skf.split(X, y)) for clf in MAIN]
    out = Parallel(n_jobs=N_JOBS)(delayed(screen_one)(X, y, cat_cols, num_cols, *j) for j in jobs)
    df = pd.DataFrame(out, columns=["classifier", "fold", "balanced_accuracy"])
    return df.groupby("classifier").balanced_accuracy.mean()


def main():
    FULL_DIR.mkdir(parents=True, exist_ok=True)
    suite = openml.study.get_suite(CC18_SUITE)
    tasks = openml.tasks.list_tasks(task_id=suite.tasks, output_format="dataframe")
    tasks = tasks[["tid", "did", "name", "target_feature", "NumberOfInstances",
                   "NumberOfFeatures", "NumberOfClasses"]].drop_duplicates("did")
    print(f"OpenML-CC18: {len(suite.data)} datasets, {len(tasks)} tasks listed")
    for did in PILOT_IDS:
        print(f"  pilot dataset {did} in CC18: {did in suite.data}")

    # traits for every candidate; datasets above the largest row limit fail
    # rule 1 on OpenML's metadata alone and are not downloaded
    rows = []
    for t in tasks.sort_values("did").itertuples():
        if t.NumberOfInstances > max(ROW_LIMITS):
            rows.append({"openml_id": int(t.did), "task_id": int(t.tid), "dataset": t.name,
                         "target": t.target_feature, "n_samples": int(t.NumberOfInstances),
                         "n_features_raw": int(t.NumberOfFeatures) - 1,
                         "n_classes": int(t.NumberOfClasses), "load_error": ""})
            continue
        try:
            X, y, cat_cols, num_cols = load_dataset(int(t.did), t.target_feature)
            rows.append({"openml_id": int(t.did), "task_id": int(t.tid), "dataset": t.name,
                         "target": t.target_feature, "n_features_raw": X.shape[1],
                         "n_features_onehot": onehot_width(X, cat_cols, num_cols),
                         "n_categorical": len(cat_cols), **traits(y), "load_error": ""})
        except Exception as e:  # noqa: BLE001  record and exclude
            rows.append({"openml_id": int(t.did), "task_id": int(t.tid), "dataset": t.name,
                         "target": t.target_feature, "load_error": repr(e)[:200]})
            print(f"  load failed {t.did} {t.name}: {e!r}")
    cand = pd.DataFrame(rows)
    cand["source_group"] = cand.dataset.map(source_group)

    for row_limit in ROW_LIMITS:
        sel = cand.copy()
        sel["row_limit"] = row_limit
        sel["status"], sel["reason"] = "pass", ""

        def fail(mask, reason):
            m = mask & (sel.status == "pass")
            sel.loc[m, "status"], sel.loc[m, "reason"] = "fail", reason

        fail(sel.load_error.fillna("") != "", "rule 0: could not be loaded")
        fail(sel.n_samples > row_limit, f"rule 1: rows > {row_limit}")
        fail(sel.n_features_onehot > MAX_FEATURES, f"rule 2: > {MAX_FEATURES} features after one-hot")
        fail(sel.n_classes > MAX_CLASSES, f"rule 3: > {MAX_CLASSES} classes")
        alive = sel[sel.status == "pass"]
        keep = alive.groupby("source_group").openml_id.transform("min")
        dup = sel.openml_id.isin(alive[alive.openml_id != keep].openml_id)
        fail(dup, "rule 4: other view of the same source (lower id kept)")

        # rule 5: clean screening (reuse earlier screening results if present)
        screen_path = FULL_DIR / "screening_clean.csv"
        done = pd.read_csv(screen_path) if screen_path.exists() else pd.DataFrame()
        for r in sel[sel.status == "pass"].itertuples():
            if not done.empty and r.openml_id in set(done.openml_id):
                continue
            t0 = time.perf_counter()
            acc = clean_screen(r.openml_id, r.target)
            part = acc.rename("balanced_accuracy").reset_index()
            part.insert(0, "openml_id", r.openml_id)
            part.insert(1, "dataset", r.dataset)
            done = pd.concat([done, part], ignore_index=True)
            done.to_csv(screen_path, index=False)
            print(f"  screened {r.dataset:35s} best {acc.max():.3f} "
                  f"({time.perf_counter() - t0:.0f} s)")
        best = done.groupby("openml_id").balanced_accuracy.max()
        sel["best_clean_bal_acc"] = sel.openml_id.map(best)
        sel["chance"] = 1 / sel.n_classes
        fail((sel.best_clean_bal_acc < sel.chance + MIN_MARGIN),
             f"rule 5: best clean balanced accuracy < 1/K + {MIN_MARGIN}")

        passing = sel[sel.status == "pass"]
        if len(passing) > MAX_DATASETS:
            chosen = passing.sample(MAX_DATASETS, random_state=SAMPLE_SEED).openml_id
            fail(~sel.openml_id.isin(chosen), f"rule 6: not in random sample of {MAX_DATASETS} (seed {SAMPLE_SEED})")
        n_sel = (sel.status == "pass").sum()
        print(f"Row limit {row_limit}: {n_sel} datasets selected")
        if n_sel >= MIN_DATASETS:
            break

    sel["selected"] = sel.status == "pass"
    cols = ["openml_id", "task_id", "dataset", "selected", "reason", "row_limit", "n_samples",
            "n_features_raw", "n_features_onehot", "n_categorical", "n_classes",
            "imbalance_ratio", "best_clean_bal_acc", "chance", "source_group", "load_error"]
    sel = sel[cols].sort_values(["selected", "openml_id"], ascending=[False, True])
    sel.to_csv(FULL_DIR / "dataset_selection.csv", index=False)
    chosen = sel[sel.selected][["dataset", "openml_id", "task_id", "n_samples",
                                "n_features_raw", "n_features_onehot", "n_classes",
                                "imbalance_ratio", "best_clean_bal_acc"]]
    chosen.to_csv(FULL_DIR / "full_datasets.csv", index=False)
    pd.set_option("display.width", 200, "display.max_rows", 200)
    print(sel.groupby("reason", dropna=False).size())
    print(chosen.to_string(index=False))
    for did in PILOT_IDS:
        r = sel[sel.openml_id == did].iloc[0]
        print(f"pilot {did} {r.dataset}: selected={r.selected} {r.reason}")


if __name__ == "__main__":
    main()

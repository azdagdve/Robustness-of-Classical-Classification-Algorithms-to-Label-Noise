"""Full benchmark run (FULL_RUN_TASK.md, section 4).

Usage:
    caffeinate -i python run_full.py --group core --seeds 0 1 2     # Stage A
    caffeinate -i python run_full.py --group rq3  --seeds 0 1 2     # Stage B
    caffeinate -i python run_full.py --group core --seeds 3 4       # Stage B
    python aggregate.py                                              # CSV summaries

Resumable: every (dataset, seed, classifier group) is saved as its own file
results/full/raw/raw_<dataset>_s<seed>_<group>.csv as soon as it finishes;
existing files are skipped on restart. Noisy labels depend only on
(seed, dataset, fold, noise type, level), never on the group, so groups and
seeds run at different times see identical corruption.
"""

from __future__ import annotations

import argparse
import time
from datetime import datetime

import numpy as np
import openml
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedKFold

from common import FULL_DIR, GROUPS, load_dataset, make_pipeline
from metrics import balanced_accuracy, macro_f1
from noise_matched import minority_share, noisy_train_labels

# ---------------------------------------------------------------- settings
DATASET_FILE = FULL_DIR / "full_datasets.csv"    # written by select_datasets.py
NOISE_LEVELS = [0.0, 0.1, 0.2, 0.3, 0.4]
NOISE_TYPES = ["symmetric", "class_dependent"]
N_FOLDS = 5
N_JOBS = 8                                       # parallel CV cells (10-core MacBook)
RAW_DIR = FULL_DIR / "raw"
LOG = FULL_DIR / "run_log.txt"
# -------------------------------------------------------------------------


def noise_rng(seed, did, fold, noise_type, level) -> np.random.Generator:
    """Same stream definition as the pilot: one per (seed, dataset, fold, type, level)."""
    return np.random.default_rng([seed, did, fold, NOISE_TYPES.index(noise_type),
                                  int(round(level * 100))])


def run_cell(X, y, cat_cols, num_cols, did, seed, fold, tr, te, noise_type, level,
             classifiers, n_classes):
    y_orig_te = y[te].copy()
    if level == 0:
        y_tr = y[tr].copy()                      # clean cell, shared by both types
    else:
        y_tr = noisy_train_labels(y, tr, noise_type, level,
                                  noise_rng(seed, did, fold, noise_type, level), n_classes)
    base = {"fold": fold, "noise_level": level,
            "effective_noise": float(np.mean(y_tr != y[tr])),
            "minority_share_clean": minority_share(y[tr], y[tr]),
            "minority_share_noisy": minority_share(y[tr], y_tr)}
    rows = []
    for clf in classifiers:
        model = make_pipeline(clf, seed, cat_cols, num_cols)
        t0 = time.perf_counter()
        model.fit(X.iloc[tr], y_tr)
        pred = model.predict(X.iloc[te])
        secs = time.perf_counter() - t0
        assert np.array_equal(y[te], y_orig_te), "test labels were modified"
        rec = {**base, "classifier": clf, "balanced_accuracy": balanced_accuracy(y[te], pred),
               "macro_f1": macro_f1(y[te], pred), "fit_seconds": secs}
        types = NOISE_TYPES if level == 0 else [noise_type]
        for t in types:
            rows.append({**rec, "noise_type": t, "shared_clean": level == 0})
    return rows


def run_chunk(row, seed, group) -> pd.DataFrame:
    did, name = int(row.openml_id), row.dataset
    target = openml.tasks.get_task(int(row.task_id), download_splits=False).target_name
    X, y, cat_cols, num_cols = load_dataset(did, target)
    y_before = y.copy()
    n_classes = int(y.max() + 1)
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
    cells = [("clean", 0.0)] + [(t, l) for t in NOISE_TYPES for l in NOISE_LEVELS if l > 0]
    jobs = [(fold, tr, te, t, l) for fold, (tr, te) in enumerate(skf.split(X, y))
            for t, l in cells]
    out = Parallel(n_jobs=N_JOBS)(
        delayed(run_cell)(X, y, cat_cols, num_cols, did, seed, fold, tr, te, t, l,
                          GROUPS[group], n_classes)
        for fold, tr, te, t, l in jobs)
    assert np.array_equal(y, y_before), "label vector was modified"
    df = pd.DataFrame([r for rows in out for r in rows])
    df.insert(0, "dataset", name)
    df.insert(1, "openml_id", did)
    df.insert(2, "seed", seed)
    df.insert(3, "group", group)
    return df


def log(msg: str):
    line = f"{datetime.now():%Y-%m-%d %H:%M:%S}  {msg}"
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", choices=list(GROUPS), default="core")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--datasets", nargs="*", help="restrict to these dataset names")
    args = ap.parse_args()
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    ds = pd.read_csv(DATASET_FILE)
    if args.datasets:
        ds = ds[ds.dataset.isin(args.datasets)]
    log(f"start group={args.group} seeds={args.seeds} datasets={len(ds)} "
        f"classifiers={GROUPS[args.group]}")
    t_all = time.perf_counter()
    for row in ds.itertuples():
        for seed in args.seeds:
            path = RAW_DIR / f"raw_{row.dataset}_s{seed}_{args.group}.csv"
            if path.exists():
                continue
            t0 = time.perf_counter()
            df = run_chunk(row, seed, args.group)
            df.to_csv(path, index=False)
            log(f"{row.dataset:35s} seed {seed} {args.group}: {len(df)} rows, "
                f"{time.perf_counter() - t0:.0f} s")
    log(f"done group={args.group} seeds={args.seeds} in {time.perf_counter() - t_all:.0f} s")


if __name__ == "__main__":
    main()

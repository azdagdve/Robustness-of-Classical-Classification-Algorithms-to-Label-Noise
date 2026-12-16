"""Shared pieces for the full benchmark: data loading, preprocessing, classifiers.

Copied from run_pilot.py (which stays unchanged) and extended with the extra
classifiers of the full run.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import openml
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import AdaBoostClassifier, BaggingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

HERE = Path(__file__).resolve().parent
FULL_DIR = HERE / "results" / "full"
FIG_DIR = HERE / "figures" / "full"
TABLE_DIR = FULL_DIR / "tables"
CC18_SUITE = 99

MAIN = ["KNN (k=5)", "Naive Bayes", "Decision Tree", "Random Forest",
        "Logistic Regression", "AdaBoost"]
H2 = ["AdaBoost-d3", "Bagging-d3"]
RQ3 = ["Decision Tree (leaf=10)", "Decision Tree (leaf=50)", "KNN (k=1)", "KNN (k=15)"]
GROUPS = {"core": MAIN + H2, "rq3": RQ3}


def make_classifier(name: str, seed: int):
    """Every model with random_state = seed where it has one; n_jobs = 1
    (parallelism is over CV cells instead)."""
    d3 = lambda: DecisionTreeClassifier(max_depth=3, random_state=seed)
    factories = {
        "KNN (k=5)": lambda: KNeighborsClassifier(n_neighbors=5),
        "Naive Bayes": lambda: GaussianNB(),
        "Decision Tree": lambda: DecisionTreeClassifier(random_state=seed),
        "Random Forest": lambda: RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=1),
        "Logistic Regression": lambda: LogisticRegression(max_iter=2000, random_state=seed),
        "AdaBoost": lambda: AdaBoostClassifier(random_state=seed),
        "AdaBoost-d3": lambda: AdaBoostClassifier(estimator=d3(), n_estimators=50, random_state=seed),
        "Bagging-d3": lambda: BaggingClassifier(estimator=d3(), n_estimators=50,
                                                random_state=seed, n_jobs=1),
        "Decision Tree (leaf=10)": lambda: DecisionTreeClassifier(min_samples_leaf=10, random_state=seed),
        "Decision Tree (leaf=50)": lambda: DecisionTreeClassifier(min_samples_leaf=50, random_state=seed),
        "KNN (k=1)": lambda: KNeighborsClassifier(n_neighbors=1),
        "KNN (k=15)": lambda: KNeighborsClassifier(n_neighbors=15),
    }
    return factories[name]()


def make_preprocessor(categorical_cols, numeric_cols) -> ColumnTransformer:
    """One preprocessing pipeline for every model, fitted on the training fold only."""
    numeric = Pipeline([("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler())])
    categorical = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                            ("onehot", OneHotEncoder(handle_unknown="ignore",
                                                     sparse_output=False))])
    return ColumnTransformer([("num", numeric, numeric_cols),
                              ("cat", categorical, categorical_cols)])


def make_pipeline(name, seed, categorical_cols, numeric_cols) -> Pipeline:
    return Pipeline([("prep", make_preprocessor(categorical_cols, numeric_cols)),
                     ("clf", make_classifier(name, seed))])


def load_dataset(did: int, target: str | None = None):
    """Return X (DataFrame), y (int 0..K-1), categorical cols, numeric cols."""
    d = openml.datasets.get_dataset(did, download_data=True, download_qualities=False,
                                    download_features_meta_data=False)
    X, y, is_cat, names = d.get_data(target=target or d.default_target_attribute)
    cat_cols = [n for n, c in zip(names, is_cat) if c]
    num_cols = [n for n, c in zip(names, is_cat) if not c]
    if cat_cols:
        X[cat_cols] = X[cat_cols].astype("object")
    if num_cols:
        X[num_cols] = X[num_cols].astype(float)
    y_enc = LabelEncoder().fit_transform(y.astype(str)).astype(int)
    return X, y_enc, cat_cols, num_cols


def onehot_width(X: pd.DataFrame, cat_cols, num_cols) -> int:
    """Number of features after one-hot encoding (missing values imputed, so not a level)."""
    return len(num_cols) + int(sum(X[c].dropna().nunique() for c in cat_cols))


def traits(y) -> dict:
    counts = np.bincount(y)
    return {"n_samples": int(len(y)), "n_classes": int(len(counts)),
            "imbalance_ratio": float(counts.min() / counts.max())}

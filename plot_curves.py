"""Degradation curves from results/<PREFIX>_summary.csv.

Usage:  python plot_curves.py [PREFIX]      (default: pilot6)

figures/<PREFIX>_degradation.png             mean over datasets and seeds, one panel per noise type
figures/<PREFIX>_degradation_by_dataset.png  one row per dataset (mean over seeds)
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

PREFIX = sys.argv[1] if len(sys.argv) > 1 else "pilot6"
HERE = Path(__file__).resolve().parent
SUMMARY = HERE / "results" / f"{PREFIX}_summary.csv"
RAW = HERE / "results" / f"{PREFIX}_raw.csv"
FIG_DIR = HERE / "figures"

# fixed classifier -> colour / marker (colour follows the entity, never its rank)
STYLE = {
    "Random Forest":       ("#2a78d6", "o"),
    "Decision Tree":       ("#eb6834", "s"),
    "AdaBoost":            ("#1baf7a", "^"),
    "KNN (k=5)":           ("#eda100", "D"),
    "Logistic Regression": ("#e87ba4", "v"),
    "Naive Bayes":         ("#008300", "P"),
}
PANELS = {"symmetric": "Symmetric noise", "class_dependent": "Class-dependent noise"}
INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e1e0d9", "#fcfcfb"

plt.rcParams.update({
    "font.family": "Arial", "font.size": 13, "axes.edgecolor": "#c3c2b7",
    "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
})


def draw(ax, df, title):
    for clf, (color, marker) in STYLE.items():
        d = df[df.classifier == clf].sort_values("noise_level")
        ax.plot(d.noise_level * 100, d.balanced_accuracy, color=color, lw=2,
                marker=marker, ms=8, mec=SURFACE, mew=1.5, label=clf)
    ax.set_title(title, color=INK, fontsize=15, loc="left", pad=10)
    ax.set_xticks([0, 10, 20, 30, 40])
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def main():
    s = pd.read_csv(SUMMARY)  # already averaged over folds and seeds per dataset
    raw = pd.read_csv(RAW, usecols=["dataset", "seed", "fold"])
    FIG_DIR.mkdir(exist_ok=True)
    n_ds, n_seeds, n_folds = raw.dataset.nunique(), raw.seed.nunique(), raw.fold.nunique()
    caption = (f"{n_ds} OpenML-CC18 datasets, {n_seeds} seed{'s' * (n_seeds > 1)}, "
               f"{n_folds}-fold CV")

    # 1) mean over datasets and seeds (dataset is the unit)
    mean = (s.groupby(["classifier", "noise_type", "noise_level"], as_index=False)
              .balanced_accuracy.mean())
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.6), sharey=True)
    for ax, (nt, title) in zip(axes, PANELS.items()):
        draw(ax, mean[mean.noise_type == nt], title)
        ax.set_xlabel("Training labels corrupted (%)")
    axes[0].set_ylabel("Balanced accuracy (clean test set)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=6, frameon=False,
               bbox_to_anchor=(0.5, 1.0), fontsize=12, handlelength=1.8)
    fig.text(0.01, 0.005, caption, fontsize=11, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 0.92))
    fig.savefig(FIG_DIR / f"{PREFIX}_degradation.png", dpi=200)
    plt.close(fig)

    # 2) one row per dataset
    datasets = sorted(s.dataset.unique())
    fig, axes = plt.subplots(len(datasets), 2, figsize=(13, 4.2 * len(datasets)),
                             sharex=True)
    for r, ds in enumerate(datasets):
        for c, (nt, title) in enumerate(PANELS.items()):
            ax = axes[r, c]
            draw(ax, s[(s.dataset == ds) & (s.noise_type == nt)], f"{ds}: {title.lower()}")
            if c == 0:
                ax.set_ylabel("Balanced accuracy")
        lo = s[s.dataset == ds].balanced_accuracy.min()
        hi = s[s.dataset == ds].balanced_accuracy.max()
        for ax in axes[r]:
            ax.set_ylim(lo - 0.03, hi + 0.03)
    for ax in axes[-1]:
        ax.set_xlabel("Training labels corrupted (%)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=6, frameon=False, fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    fig.savefig(FIG_DIR / f"{PREFIX}_degradation_by_dataset.png", dpi=150)
    plt.close(fig)
    print(f"Saved figures to {FIG_DIR}")


if __name__ == "__main__":
    main()

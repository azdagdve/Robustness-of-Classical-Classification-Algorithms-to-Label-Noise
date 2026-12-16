"""Statistics, figures and tables for the full run (FULL_RUN_TASK.md, sections 5-6).

Usage:  python aggregate.py && python analyze.py
        python analyze.py --sensitivity-only   (only the sensitivity analysis;
                                                 all other outputs untouched)
Reads results/full/full_robustness.csv, full_summary.csv, full_datasets.csv,
dataset_selection.csv. Writes tables to results/full/tables/ (CSV + LaTeX
booktabs) and figures to figures/full/ (PNG 300 dpi + PDF).

Unit of analysis = dataset (folds and seeds are averaged first).
Primary robustness score: ELA at 40% (lower = more robust).
Every p-value is reported with an effect size (median paired difference and
matched-pairs rank-biserial correlation). Results are reported, not interpreted.
"""

from __future__ import annotations

import itertools
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scikit_posthocs as sp
from scipy import stats
from statsmodels.stats.multitest import multipletests

from common import FIG_DIR, FULL_DIR, H2, MAIN, RQ3, TABLE_DIR

ALPHA = 0.05
TYPES = {"symmetric": "Symmetric noise", "class_dependent": "Class-dependent noise"}
# Nemenyi critical values q_0.05 (Demsar 2006, Table 5a), k = number of classifiers
Q05 = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031}

COLOR = {
    "Random Forest": "#2a78d6", "Decision Tree": "#eb6834", "AdaBoost": "#1baf7a",
    "KNN (k=5)": "#eda100", "Logistic Regression": "#e87ba4", "Naive Bayes": "#008300",
    "AdaBoost-d3": "#6250d6", "Bagging-d3": "#e34948",
    "Decision Tree (leaf=10)": "#eb6834", "Decision Tree (leaf=50)": "#eb6834",
    "KNN (k=1)": "#eda100", "KNN (k=15)": "#eda100",
}
MARKER = {"Random Forest": "o", "Decision Tree": "s", "AdaBoost": "^", "KNN (k=5)": "D",
          "Logistic Regression": "v", "Naive Bayes": "P", "AdaBoost-d3": "X", "Bagging-d3": "h"}
INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e1e0d9", "#ffffff"
plt.rcParams.update({
    "font.family": "Arial", "font.size": 11, "axes.edgecolor": "#c3c2b7",
    "axes.labelcolor": "#2c2c2a", "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 12,
    "axes.titlelocation": "left", "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "savefig.dpi": 300, "pdf.fonttype": 42,
})

TESTS: list[dict] = []          # every inferential test, collected for one table


# ------------------------------------------------------------------ helpers
def save_fig(fig, name):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def latex_escape(s) -> str:
    s = str(s)
    for a, b in [("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("_", r"\_"),
                 ("#", r"\#"), ("$", r"\$"), ("~", r"\textasciitilde{}")]:
        s = s.replace(a, b)
    return s


def fmt(v, digits=3):
    if isinstance(v, (float, np.floating)):
        if np.isnan(v):
            return "--"
        if 0 < abs(v) < 10 ** (-digits):
            return f"{v:.1e}"
        return f"{v:.{digits}f}"
    return str(v)


def save_table(df: pd.DataFrame, name: str, caption: str, digits=3):
    """CSV (full precision) + LaTeX booktabs table."""
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(TABLE_DIR / f"{name}.csv", index=False)
    align = "".join("r" if pd.api.types.is_numeric_dtype(df[c]) else "l" for c in df.columns)
    lines = [r"\begin{table}[t]", r"\centering", r"\small",
             f"\\caption{{{latex_escape(caption)}}}", f"\\label{{tab:{name}}}",
             f"\\begin{{tabular}}{{{align}}}", r"\toprule",
             " & ".join(latex_escape(c) for c in df.columns) + r" \\", r"\midrule"]
    for _, row in df.iterrows():
        lines.append(" & ".join(latex_escape(fmt(v, digits)) for v in row) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (TABLE_DIR / f"{name}.tex").write_text("\n".join(lines) + "\n")


def wilcoxon_paired(a, b) -> dict:
    """Two-sided Wilcoxon signed-rank test on a - b (zero differences dropped).
    Effect sizes: median of a - b and matched-pairs rank-biserial r
    (r = (R+ - R-) / (R+ + R-); r > 0 means a tends to be larger)."""
    d = np.asarray(a, float) - np.asarray(b, float)
    nz = d[d != 0]
    out = {"n": len(d), "n_nonzero": len(nz), "median_diff": float(np.median(d))}
    if len(nz) < 2:
        return {**out, "W": np.nan, "p": np.nan, "rank_biserial": np.nan}
    ranks = stats.rankdata(np.abs(nz))
    r_plus, r_minus = ranks[nz > 0].sum(), ranks[nz < 0].sum()
    res = stats.wilcoxon(nz)
    return {**out, "W": float(res.statistic), "p": float(res.pvalue),
            "rank_biserial": float((r_plus - r_minus) / (r_plus + r_minus))}


def holm(ps):
    ps = np.asarray(ps, float)
    adj = np.full_like(ps, np.nan)
    ok = ~np.isnan(ps)
    if ok.any():
        adj[ok] = multipletests(ps[ok], method="holm")[1]
    return adj


def add_tests(rows, family, correction="Holm"):
    adj = holm([r["p"] for r in rows]) if correction == "Holm" else [r["p"] for r in rows]
    for r, pa in zip(rows, adj):
        TESTS.append({"family": family, **r, "p_adj": pa, "correction": correction,
                      "significant": bool(pa < ALPHA) if not np.isnan(pa) else False})


def pivot(rob, noise_type, metric, classifiers):
    p = (rob[(rob.noise_type == noise_type) & rob.classifier.isin(classifiers)]
         .pivot(index="dataset", columns="classifier", values=metric))
    return p[classifiers].dropna()


def avg_ranks(p: pd.DataFrame, lower_better=True) -> pd.Series:
    r = p.rank(axis=1, ascending=lower_better, method="average")
    return r.mean().sort_values()


# ------------------------------------------------------------- analyses
def friedman_block(rob, noise_type, classifiers, metric="ELA_40", family="Main"):
    p = pivot(rob, noise_type, metric, classifiers)
    ranks = avg_ranks(p, lower_better=metric in ("ELA_40", "RLA_40"))
    chi2, pval = stats.friedmanchisquare(*[p[c] for c in classifiers])
    n, k = p.shape
    ff = (n - 1) * chi2 / (n * (k - 1) - chi2) if n * (k - 1) != chi2 else np.inf
    cd = Q05[k] * np.sqrt(k * (k + 1) / (6 * n))
    TESTS.append({"family": f"{family}: Friedman", "test": "Friedman", "noise_type": noise_type,
                  "metric": metric, "comparison": " vs ".join(classifiers), "n": n,
                  "statistic": chi2, "p": pval, "p_adj": pval, "correction": "none",
                  "significant": bool(pval < ALPHA), "iman_davenport_F": ff,
                  "nemenyi_CD": cd, "median_diff": np.nan, "rank_biserial": np.nan})
    nemenyi = sp.posthoc_nemenyi_friedman(p.values)
    nemenyi.index = nemenyi.columns = classifiers
    return p, ranks, chi2, pval, cd, nemenyi


def pairwise_wilcoxon(p, noise_type, metric, family):
    rows = []
    for a, b in itertools.combinations(p.columns, 2):
        rows.append({"test": "Wilcoxon", "noise_type": noise_type, "metric": metric,
                     "comparison": f"{a} - {b}", **wilcoxon_paired(p[a], p[b])})
    add_tests(rows, family)


def cd_diagram(ranks: pd.Series, cd: float, title: str, ax):
    """Demsar-style critical-difference diagram; bars join classifiers whose
    average ranks differ by less than the Nemenyi CD."""
    k = len(ranks)
    names, r = list(ranks.index), ranks.values
    lo, hi = 1, k
    ax.set_xlim(lo - 0.3, hi + 0.3)
    ax.set_ylim(0.32, 1.02)
    ax.axis("off")
    ax.set_title(title, loc="left", fontsize=11.5, color=INK, pad=2)
    y_axis = 0.82
    ax.plot([lo, hi], [y_axis, y_axis], color=INK, lw=1)
    for t in range(lo, hi + 1):
        ax.plot([t, t], [y_axis, y_axis + 0.03], color=INK, lw=1)
        ax.text(t, y_axis + 0.05, str(t), ha="center", va="bottom", fontsize=10)
    # CD bar, right of its label
    ax.plot([hi - cd, hi], [0.98, 0.98], color=INK, lw=2)
    ax.text(hi - cd - 0.06, 0.98, f"CD = {cd:.2f}", ha="right", va="center", fontsize=9)
    half = (k + 1) // 2
    for i, (name, rank) in enumerate(zip(names, r)):
        left = i < half
        yy = 0.62 - 0.11 * (i if left else (k - 1 - i))
        xx = lo - 0.25 if left else hi + 0.25
        ax.plot([rank, rank, xx], [y_axis, yy, yy], color=MUTED, lw=0.9)
        ax.plot(rank, y_axis, "o", color=COLOR.get(name, INK), ms=6, zorder=3)
        ax.text(xx + (-0.05 if left else 0.05), yy,
                f"{name} ({rank:.2f})", ha="right" if left else "left", va="center",
                fontsize=10)
    # cliques: maximal runs (sorted by rank) whose rank span < CD
    cliques = []
    for i in range(k):
        j = i
        while j + 1 < k and r[j + 1] - r[i] < cd:
            j += 1
        if j > i and not any(a <= i and j <= b for a, b in cliques):
            cliques.append((i, j))
    for n_c, (i, j) in enumerate(cliques):
        yy = y_axis - 0.06 - 0.045 * n_c
        ax.plot([r[i] - 0.03, r[j] + 0.03], [yy, yy], color=INK, lw=3, solid_capstyle="round")


# ------------------------------------------------------------------ main
def main():
    rob = pd.read_csv(FULL_DIR / "full_robustness.csv")
    summ = pd.read_csv(FULL_DIR / "full_summary.csv")
    ds = pd.read_csv(FULL_DIR / "full_datasets.csv")
    sel = pd.read_csv(FULL_DIR / "dataset_selection.csv")
    raw_cols = ["dataset", "noise_type", "noise_level", "effective_noise", "classifier",
                "seed", "fold", "minority_share_clean", "minority_share_noisy"]
    raw = pd.read_csv(FULL_DIR / "full_raw.csv", usecols=raw_cols)
    have = set(rob.classifier)
    n_ds = rob.dataset.nunique()
    seeds = raw.groupby("classifier").seed.nunique()
    print(f"{n_ds} datasets; seeds per classifier: {seeds.to_dict()}")
    binary = set(ds[ds.n_classes == 2].dataset)

    # ---------------- Table: datasets
    t_ds = ds.assign(imbalance_ratio=ds.imbalance_ratio.round(3))[
        ["dataset", "openml_id", "n_samples", "n_features_raw", "n_features_onehot",
         "n_classes", "imbalance_ratio", "best_clean_bal_acc"]].sort_values("dataset")
    t_ds.columns = ["Dataset", "OpenML id", "Samples", "Features", "Features (one-hot)",
                    "Classes", "Imbalance ratio", "Best clean BA"]
    save_table(t_ds, "table_datasets", "Datasets used (OpenML-CC18). Imbalance ratio = "
               "minority/majority class size; best clean BA = best balanced accuracy of the "
               "6 main classifiers at 0% noise in the screening run (seed 0).")

    # ---------------- Table: selection rules
    reasons = sel.reason.fillna("").replace("", "selected").value_counts().rename_axis(
        "Outcome").reset_index(name="Datasets")
    save_table(reasons, "table_selection_counts", "Outcome of the dataset selection rules "
               "applied to the 72 OpenML-CC18 datasets (first failed rule).")
    excl = sel[~sel.selected & sel.reason.str.startswith(("rule 2", "rule 3", "rule 4", "rule 5", "rule 6"),
                                                         na=False)]
    excl = excl[["dataset", "openml_id", "n_samples", "n_classes", "reason"]]
    excl.columns = ["Dataset", "OpenML id", "Samples", "Classes", "Excluded by"]
    save_table(excl, "table_selection_excluded", "Datasets within the row limit that were "
               "excluded, with the first rule they failed.")

    # ---------------- Main comparison (6 classifiers)
    fig, axes = plt.subplots(2, 1, figsize=(8.5, 4.6))
    fig.subplots_adjust(hspace=0.35)
    rank_rows = []
    for ax, (nt, label) in zip(axes, TYPES.items()):
        p, ranks, chi2, pval, cd, nem = friedman_block(rob, nt, MAIN)
        pairwise_wilcoxon(p, nt, "ELA_40", "Main: pairwise (15 pairs)")
        nem.to_csv(TABLE_DIR / f"nemenyi_p_{nt}.csv")
        cd_diagram(ranks, cd, f"{label}: average rank of ELA at 40% "
                   f"(Friedman p = {fmt(pval)}, N = {p.shape[0]})", ax)
        for c in MAIN:
            sub = rob[(rob.noise_type == nt) & (rob.classifier == c)]
            rank_rows.append({"Noise": nt, "Classifier": c, "Mean ELA_40": sub.ELA_40.mean(),
                              "Mean RLA_40": sub.RLA_40.mean(), "Mean AUC": sub.AUC.mean(),
                              "Mean BA clean": sub.bal_acc_clean.mean(),
                              "Mean BA 40%": sub.bal_acc_40.mean(),
                              "Mean macro-F1 40%": sub.macro_f1_40.mean(),
                              "Avg rank (ELA_40)": ranks[c]})
        # secondary metrics: Friedman only
        for metric in ["AUC", "RLA_40"]:
            friedman_block(rob, nt, MAIN, metric, family="Main (secondary metric)")
    save_fig(fig, "fig3_cd_diagrams")
    t_rank = pd.DataFrame(rank_rows).sort_values(["Noise", "Avg rank (ELA_40)"])
    save_table(t_rank, "table_classifier_summary", "Mean robustness per classifier over "
               f"{n_ds} datasets (ELA and RLA at 40% noise: lower is more robust; AUC = "
               "normalised area under the balanced-accuracy curve, 0-40%) and average Friedman "
               "rank of ELA_40 (1 = most robust).")

    # ---------------- H1: Random Forest vs Decision Tree
    for metric in ["ELA_40", "AUC", "RLA_40"]:
        rows = []
        for nt in TYPES:
            p = pivot(rob, nt, metric, ["Random Forest", "Decision Tree"])
            rows.append({"test": "Wilcoxon", "noise_type": nt, "metric": metric,
                         "comparison": "Random Forest - Decision Tree",
                         **wilcoxon_paired(p["Random Forest"], p["Decision Tree"])})
        add_tests(rows, "H1" + ("" if metric == "ELA_40" else " (secondary metric)"))

    # ---------------- H2: AdaBoost-d3 vs Bagging-d3 (+ AdaBoost vs RF)
    if set(H2) <= have:
        for metric in ["ELA_40", "AUC"]:
            rows = []
            for nt in TYPES:
                p = pivot(rob, nt, metric, H2)
                rows.append({"test": "Wilcoxon", "noise_type": nt, "metric": metric,
                             "comparison": "AdaBoost-d3 - Bagging-d3",
                             **wilcoxon_paired(p["AdaBoost-d3"], p["Bagging-d3"])})
            add_tests(rows, "H2")
        rows = []
        for nt in TYPES:
            p = pivot(rob, nt, "ELA_40", ["AdaBoost", "Random Forest"])
            rows.append({"test": "Wilcoxon", "noise_type": nt, "metric": "ELA_40",
                         "comparison": "AdaBoost (stumps) - Random Forest",
                         **wilcoxon_paired(p["AdaBoost"], p["Random Forest"])})
        add_tests(rows, "H2 (secondary)")

    # ---------------- H3: class-dependent vs symmetric, per classifier
    h3_points = []
    for subset, dsets in [("all", set(rob.dataset)), ("binary", binary),
                          ("multi-class", set(rob.dataset) - binary)]:
        rows = []
        for c in MAIN:
            sub = rob[(rob.classifier == c) & rob.dataset.isin(dsets)]
            p = sub.pivot(index="dataset", columns="noise_type", values="ELA_40").dropna()
            rows.append({"test": "Wilcoxon", "noise_type": "class_dependent - symmetric",
                         "metric": "ELA_40", "comparison": f"{c} [{subset} datasets]",
                         **wilcoxon_paired(p["class_dependent"], p["symmetric"])})
            if subset == "all":
                for d, v in (p["class_dependent"] - p["symmetric"]).items():
                    h3_points.append({"classifier": c, "dataset": d, "diff": v,
                                      "binary": d in binary})
        add_tests(rows, f"H3 ({subset} datasets)")
    h3 = pd.DataFrame(h3_points)
    h3.to_csv(TABLE_DIR / "h3_paired_differences.csv", index=False)

    # effective-noise check and label-balance shift
    eff = raw[raw.noise_level > 0].copy()
    eff["abs_err"] = (eff.effective_noise - eff.noise_level).abs()
    eff_tab = (eff.groupby(["noise_type", "noise_level"])
                  .agg(mean_effective=("effective_noise", "mean"),
                       max_abs_error=("abs_err", "max")).reset_index())
    save_table(eff_tab, "table_effective_noise", "Injected noise: mean actual fraction of "
               "flipped training labels and the largest deviation from the nominal level "
               "over all datasets, seeds and folds.", digits=4)
    bal = (raw[raw.noise_level.isin([0.0, 0.4])]
           .drop_duplicates(["dataset", "seed", "fold", "noise_type", "noise_level"])
           .groupby(["dataset", "noise_type", "noise_level"])
           [["minority_share_clean", "minority_share_noisy"]].mean().reset_index())
    bal = bal[bal.noise_level == 0.4].pivot(index="dataset", columns="noise_type",
                                            values=["minority_share_clean", "minority_share_noisy"])
    bal.columns = [f"{a}_{b}" for a, b in bal.columns]
    bal = bal.reset_index()[["dataset", "minority_share_clean_symmetric",
                             "minority_share_noisy_symmetric",
                             "minority_share_noisy_class_dependent"]]
    bal.columns = ["Dataset", "Minority share clean", "Minority share, 40% symmetric",
                   "Minority share, 40% class-dependent"]
    bal["Binary"] = bal.Dataset.isin(binary).map({True: "yes", False: "no"})
    save_table(bal, "table_minority_share", "Share of the smallest class among the training "
               "labels before noise and after 40% noise (mean over seeds and folds).")

    # ---------------- RQ2: Spearman with dataset traits
    tr = ds.set_index("dataset")
    traits = pd.DataFrame({"log10(samples)": np.log10(tr.n_samples),
                           "features (one-hot)": tr.n_features_onehot,
                           "classes": tr.n_classes, "imbalance ratio": tr.imbalance_ratio})
    corr_rows = []
    main_rob = rob[rob.classifier.isin(MAIN)]
    for nt in TYPES:
        for metric in ["ELA_40", "RLA_40", "AUC"]:
            series = {c: main_rob[(main_rob.noise_type == nt) & (main_rob.classifier == c)]
                      .set_index("dataset")[metric] for c in MAIN}
            series["mean of 6 classifiers"] = pd.concat(series.values(), axis=1).mean(axis=1)
            for c, s in series.items():
                for t in traits:
                    x = traits.loc[s.index, t]
                    rho, pv = stats.spearmanr(x, s)
                    corr_rows.append({"noise_type": nt, "metric": metric, "classifier": c,
                                      "trait": t, "n": len(s), "rho": rho, "p": pv})
    corr = pd.DataFrame(corr_rows)
    corr["p_BH"] = multipletests(corr.p.fillna(1), method="fdr_bh")[1]
    corr.to_csv(TABLE_DIR / "rq2_spearman_all.csv", index=False)
    rq2_main = corr[corr.classifier == "mean of 6 classifiers"][
        ["noise_type", "metric", "trait", "n", "rho", "p", "p_BH"]]
    save_table(rq2_main, "table_rq2_spearman", "Exploratory Spearman correlations between "
               "dataset traits and robustness (mean over the 6 main classifiers). p_BH: "
               "Benjamini-Hochberg over all correlations of the full table "
               f"(rq2_spearman_all.csv, {len(corr)} tests). N is small.")

    # ---------------- RQ3
    rq3_rows = []
    rq3_sets = {"Decision Tree leaf size": ["Decision Tree", "Decision Tree (leaf=10)",
                                            "Decision Tree (leaf=50)"],
                "KNN k": ["KNN (k=1)", "KNN (k=5)", "KNN (k=15)"]}
    if set(RQ3) <= have:
        for setting, clfs in rq3_sets.items():
            for nt in TYPES:
                for metric in ["ELA_40", "AUC"]:
                    friedman_block(rob, nt, clfs, metric, family=f"RQ3 {setting}")
                    p = pivot(rob, nt, metric, clfs)
                    pairwise_wilcoxon(p, nt, metric, f"RQ3 {setting}: pairwise")
                    for c in clfs:
                        rq3_rows.append({"Setting": setting, "Noise": nt, "Metric": metric,
                                         "Classifier": c, "Mean": p[c].mean(),
                                         "Median": p[c].median()})
        save_table(pd.DataFrame(rq3_rows), "table_rq3", "RQ3: robustness of the Decision "
                   "Tree for min_samples_leaf 1/10/50 and of KNN for k = 1/5/15 (mean and "
                   "median over datasets).")

    # ---------------- tests table
    tests = pd.DataFrame(TESTS)
    cols = ["family", "test", "noise_type", "metric", "comparison", "n", "statistic", "W", "p",
            "correction", "p_adj", "significant", "median_diff", "rank_biserial",
            "iman_davenport_F", "nemenyi_CD"]
    tests = tests.reindex(columns=cols)
    tests.to_csv(TABLE_DIR / "tests_all.csv", index=False)
    show = tests[~tests.family.str.contains("pairwise")].copy()
    show["stat"] = show.statistic.fillna(show.W)
    show = show[["family", "noise_type", "metric", "comparison", "n", "stat", "p", "p_adj",
                 "median_diff", "rank_biserial"]]
    show.columns = ["Family", "Noise", "Metric", "Comparison", "N", "Statistic", "p",
                    "p (adj.)", "Median diff.", "Rank-biserial r"]
    save_table(show, "table_tests", "Hypothesis tests. Friedman: chi-square statistic; "
               "Wilcoxon: W, two-sided, Holm-adjusted within each family; median diff. = "
               "median of the paired differences (first minus second); rank-biserial r > 0 "
               "means the first is larger (for ELA: less robust).")
    pw = tests[tests.family.str.contains("pairwise")][
        ["family", "noise_type", "metric", "comparison", "n", "W", "p", "p_adj",
         "median_diff", "rank_biserial"]]
    pw.columns = ["Family", "Noise", "Metric", "Comparison", "N", "W", "p", "p (Holm)",
                  "Median diff.", "Rank-biserial r"]
    save_table(pw, "table_pairwise", "Pairwise Wilcoxon signed-rank tests (Holm within each "
               "family of pairs).")

    # ---------------- figures
    fig1_degradation(summ, n_ds)
    fig2_small_multiples(summ)
    fig4_heatmap(rob)
    fig5_h3(h3)
    fig6_rq2(rob, traits)
    if rq3_rows:
        fig7_rq3(rob, rq3_sets)
    print(show.to_string(index=False, float_format=lambda v: f"{v:.4g}"))


def fig1_degradation(summ, n_ds):
    s = summ[summ.classifier.isin(MAIN)]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    for ax, (nt, label) in zip(axes, TYPES.items()):
        for c in MAIN:
            d = s[(s.noise_type == nt) & (s.classifier == c)]
            g = d.groupby("noise_level").balanced_accuracy
            m, se = g.mean(), g.std() / np.sqrt(g.count())
            x = m.index * 100
            ax.fill_between(x, m - 1.96 * se, m + 1.96 * se, color=COLOR[c], alpha=0.06, lw=0)
            ax.plot(x, m, color=COLOR[c], lw=2, marker=MARKER[c], ms=7, mec=SURFACE,
                    mew=1.2, label=c)
        ax.set_title(label)
        ax.set_xticks([0, 10, 20, 30, 40])
        ax.set_xlabel("Training labels corrupted (%)")
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Balanced accuracy on clean test folds")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=6, frameon=False, bbox_to_anchor=(0.5, 1.07))
    fig.text(0.0, -0.04, f"Mean over {n_ds} OpenML-CC18 datasets (each averaged over seeds and "
             "5 folds); band = 95% CI of the mean across datasets.", fontsize=9, color=MUTED)
    fig.tight_layout()
    save_fig(fig, "fig1_degradation")


def fig2_small_multiples(summ):
    s = summ[summ.classifier.isin(MAIN)]
    dsets = sorted(s.dataset.unique())
    ncol = 5
    nrow = int(np.ceil(len(dsets) / ncol))
    for nt, label in TYPES.items():
        fig, axes = plt.subplots(nrow, ncol, figsize=(14, 2.6 * nrow), sharex=True)
        for ax, d in zip(axes.flat, dsets):
            for c in MAIN:
                v = s[(s.dataset == d) & (s.noise_type == nt) & (s.classifier == c)].sort_values("noise_level")
                ax.plot(v.noise_level * 100, v.balanced_accuracy, color=COLOR[c], lw=1.5,
                        marker=MARKER[c], ms=4, label=c)
            ax.set_title(d, fontsize=10)
            ax.set_xticks([0, 20, 40])
            ax.grid(axis="y", color=GRID, lw=0.6)
            ax.tick_params(labelsize=8)
        for ax in axes.flat[len(dsets):]:
            ax.axis("off")
        for ax in axes[:, 0]:
            ax.set_ylabel("Balanced acc.", fontsize=9)
        for ax in axes[-1]:
            ax.set_xlabel("Noise (%)", fontsize=9)
        h, l = axes.flat[0].get_legend_handles_labels()
        fig.legend(h, l, loc="upper center", ncol=6, frameon=False, bbox_to_anchor=(0.5, 1.02))
        fig.suptitle(f"{label}, per dataset", x=0.01, ha="left", y=1.05, fontsize=12)
        fig.tight_layout()
        save_fig(fig, f"fig2_per_dataset_{nt}")


def fig4_heatmap(rob):
    fig, axes = plt.subplots(1, 2, figsize=(12, 0.34 * rob.dataset.nunique() + 2.2), sharey=True)
    vmax = rob[rob.classifier.isin(MAIN)].ELA_40.quantile(0.98)
    vmin = rob[rob.classifier.isin(MAIN)].ELA_40.min()
    order = (rob[rob.classifier.isin(MAIN)].groupby("dataset").ELA_40.mean()
             .sort_values().index)
    for ax, (nt, label) in zip(axes, TYPES.items()):
        p = pivot(rob, nt, "ELA_40", MAIN).loc[order]
        im = ax.imshow(p.values, cmap="Blues", vmin=vmin, vmax=vmax, aspect="auto")
        for i in range(p.shape[0]):
            for j in range(p.shape[1]):
                v = p.values[i, j]
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7.5,
                        color="white" if v > vmin + 0.6 * (vmax - vmin) else INK)
        ax.set_xticks(range(len(MAIN)), [c.replace(" ", "\n", 1) for c in MAIN], fontsize=8.5)
        ax.set_yticks(range(len(order)), order, fontsize=8.5)
        ax.set_title(f"{label}: ELA at 40%")
        ax.spines[:].set_visible(False)
    cb = fig.colorbar(im, ax=axes, shrink=0.6, pad=0.02)
    cb.set_label("ELA_40 (lower = more robust)")
    save_fig(fig, "fig4_heatmap_ela40")


def fig5_h3(h3):
    fig, ax = plt.subplots(figsize=(9, 4.4))
    rng = np.random.default_rng(0)
    for i, c in enumerate(MAIN):
        d = h3[h3.classifier == c]
        for is_bin, mk, lab in [(True, "o", "binary dataset"), (False, "^", "multi-class dataset")]:
            v = d[d.binary == is_bin]["diff"]
            ax.scatter(i + rng.uniform(-0.18, 0.18, len(v)), v, s=28, marker=mk,
                       color=COLOR[c], edgecolor=SURFACE, lw=0.6, alpha=0.9,
                       label=lab if i == 0 else None)
        med = d["diff"].median()
        ax.plot([i - 0.3, i + 0.3], [med, med], color=INK, lw=2)
    ax.axhline(0, color="#c3c2b7", lw=1)
    ax.set_xticks(range(len(MAIN)), [c.replace(" ", "\n", 1) for c in MAIN])
    ax.set_ylabel("ELA_40: class-dependent minus symmetric")
    ax.set_title("Paired difference per dataset (black bar = median); above 0 = class-dependent "
                 "noise hurts more")
    leg = ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2,
                    fontsize=9)
    for h in leg.legend_handles:
        h.set_color(MUTED)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    save_fig(fig, "fig5_h3_paired_differences")


def fig6_rq2(rob, traits):
    m = (rob[rob.classifier.isin(MAIN)].groupby(["noise_type", "dataset"]).ELA_40.mean()
         .reset_index())
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.6), sharey=True)
    for ax, t in zip(axes, traits.columns):
        rhos = []
        for nt, label, col, mk in [("symmetric", "symmetric", "#2a78d6", "o"),
                                   ("class_dependent", "class-dependent", "#eb6834", "s")]:
            d = m[m.noise_type == nt]
            x = traits.loc[d.dataset, t].values
            rhos.append(stats.spearmanr(x, d.ELA_40).statistic)
            ax.scatter(x, d.ELA_40, color=col, marker=mk, s=30, edgecolor=SURFACE, lw=0.6,
                       label=f"{label} noise")
        ax.set_xlabel(t)
        ax.set_title(f"Spearman rho: sym {rhos[0]:.2f}, cd {rhos[1]:.2f}", fontsize=9.5)
        if t == "features (one-hot)":
            ax.set_xscale("log")
        ax.grid(color=GRID, lw=0.6)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Mean ELA_40 of 6 classifiers")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.08))
    fig.suptitle("Robustness vs dataset traits (exploratory; one point per dataset)",
                 x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    save_fig(fig, "fig6_rq2_traits")


def fig7_rq3(rob, rq3_sets):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    xs = {"Decision Tree leaf size": ([1, 10, 50], "min_samples_leaf"),
          "KNN k": ([1, 5, 15], "k (neighbours)")}
    for ax, (setting, clfs) in zip(axes, rq3_sets.items()):
        x, xl = xs[setting]
        for nt, label, col, mk, dodge in [("symmetric", "symmetric", "#2a78d6", "o", 0.95),
                                          ("class_dependent", "class-dependent", "#eb6834", "s", 1.05)]:
            p = pivot(rob, nt, "ELA_40", clfs)
            m, se = p.mean(), p.std() / np.sqrt(len(p))
            ax.errorbar(np.array(x) * dodge, m.values, yerr=1.96 * se.values, color=col,
                        marker=mk, ms=7,
                        lw=2, capsize=4, label=label)
        ax.set_xscale("log")
        ax.set_xticks(x, [str(v) for v in x])
        ax.minorticks_off()
        ax.set_xlabel(xl)
        ax.set_title(setting.replace("Decision Tree", "Decision tree"))
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Mean ELA_40 over datasets (±95% CI)")
    axes[1].legend(frameon=False)
    fig.tight_layout()
    save_fig(fig, "fig7_rq3_hyperparameters")


# ------------------------------------------------------------ sensitivity
SENS_EXCLUDE = ["texture", "GesturePhaseSegmentationProcessed"]
SENS_MIN_CLEAN_BA = 0.60


def sensitivity_subsets(rob) -> dict:
    """Dataset subsets for the sensitivity analysis (reference = all datasets)."""
    all_ds = sorted(rob.dataset.unique())
    clean = (rob[rob.classifier.isin(MAIN) & (rob.noise_type == "symmetric")]
             .groupby("dataset").bal_acc_clean.min())          # clean cell is shared by both types
    return {
        "all datasets (reference)": all_ds,
        "without texture and GesturePhaseSegmentationProcessed":
            [d for d in all_ds if d not in SENS_EXCLUDE],
        f"clean BA >= {SENS_MIN_CLEAN_BA:.2f} for all 6 main classifiers":
            sorted(clean[clean >= SENS_MIN_CLEAN_BA].index),
    }, clean


def sensitivity(rob):
    """Repeat the main Friedman test, H1 and H3 (ELA_40) on dataset subsets.
    Separate from TESTS, so the main tables are not affected.
    Writes tables/sensitivity_tests.csv, sensitivity_ranks.csv, sensitivity_datasets.csv."""
    subsets, min_clean = sensitivity_subsets(rob)
    tests, ranks_rows, ds_rows = [], [], []
    for name, dsets in subsets.items():
        sub = rob[rob.dataset.isin(dsets)]
        for d in sorted(rob.dataset.unique()):
            ds_rows.append({"subset": name, "dataset": d, "included": d in dsets,
                            "min_clean_bal_acc_main": min_clean[d]})
        # main Friedman
        for nt in TYPES:
            p = pivot(sub, nt, "ELA_40", MAIN)
            chi2, pval = stats.friedmanchisquare(*[p[c] for c in MAIN])
            n, k = p.shape
            tests.append({"subset": name, "test": "Friedman (6 main)", "noise_type": nt,
                          "comparison": "6 main classifiers", "n": n, "statistic": chi2,
                          "p": pval, "p_adj": pval, "correction": "none",
                          "nemenyi_CD": Q05[k] * np.sqrt(k * (k + 1) / (6 * n))})
            for c, r in avg_ranks(p).items():
                ranks_rows.append({"subset": name, "noise_type": nt, "classifier": c,
                                   "avg_rank_ELA_40": r, "mean_ELA_40": p[c].mean(), "n": n})
        # H1
        rows = []
        for nt in TYPES:
            p = pivot(sub, nt, "ELA_40", ["Random Forest", "Decision Tree"])
            rows.append({"subset": name, "test": "H1 Wilcoxon", "noise_type": nt,
                         "comparison": "Random Forest - Decision Tree",
                         **wilcoxon_paired(p["Random Forest"], p["Decision Tree"])})
        for r, pa in zip(rows, holm([r["p"] for r in rows])):
            tests.append({**r, "statistic": r.pop("W"), "p_adj": pa, "correction": "Holm (2)"})
        # H3
        rows = []
        for c in MAIN:
            p = (sub[sub.classifier == c]
                 .pivot(index="dataset", columns="noise_type", values="ELA_40").dropna())
            rows.append({"subset": name, "test": "H3 Wilcoxon",
                         "noise_type": "class_dependent - symmetric", "comparison": c,
                         **wilcoxon_paired(p["class_dependent"], p["symmetric"])})
        for r, pa in zip(rows, holm([r["p"] for r in rows])):
            tests.append({**r, "statistic": r.pop("W"), "p_adj": pa, "correction": "Holm (6)"})
    out = pd.DataFrame(tests)
    out["metric"] = "ELA_40"
    out["significant"] = out.p_adj < ALPHA
    out = out[["subset", "test", "noise_type", "metric", "comparison", "n", "n_nonzero",
               "statistic", "p", "correction", "p_adj", "significant", "median_diff",
               "rank_biserial", "nemenyi_CD"]]
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    out.to_csv(TABLE_DIR / "sensitivity_tests.csv", index=False)
    pd.DataFrame(ranks_rows).to_csv(TABLE_DIR / "sensitivity_ranks.csv", index=False)
    pd.DataFrame(ds_rows).to_csv(TABLE_DIR / "sensitivity_datasets.csv", index=False)
    return out


if __name__ == "__main__":
    import sys
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=FutureWarning)
        if "--sensitivity-only" not in sys.argv:
            main()
        res = sensitivity(pd.read_csv(FULL_DIR / "full_robustness.csv"))
        print(res.to_string(index=False, float_format=lambda v: f"{v:.4g}"))

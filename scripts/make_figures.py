"""Phase 5: poster figures and the results table, from the saved CSV files.

    fig1_learning_curves  ROC-AUC and macro F1 vs training size (ACS)   RQ1
    fig2_scaling          error (1 - AUC) vs training size, log-log     RQ1
    fig3_shap             feature importance + rank agreement (ACS)     RQ2
    fig4_fairness         fairness gaps vs training size (ACS)          RQ2
    fig5_german           accuracy and fairness on German Credit        check
    table_main.csv/.tex   headline numbers for the poster table
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                      # noqa: E402
import numpy as np                                   # noqa: E402
import pandas as pd                                  # noqa: E402
from scipy.stats import spearmanr                    # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import config as C                                   # noqa: E402
from data import acs_test_and_pool, load             # noqa: E402
from evaluation import majority_baseline             # noqa: E402

INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({
    "font.size": 13, "axes.titlesize": 15, "axes.labelsize": 13,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "savefig.dpi": 200, "savefig.bbox": "tight", "figure.facecolor": "white",
})


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(C.FIG_DIR / f"{name}.{ext}")
    plt.close(fig)
    print(f"  figures/{name}.png")


def models_in(df):
    return [m for m in C.MODELS if m in set(df["model"])]


def line_by_model(ax, df, metric, label_ends=True):
    """Mean across seeds with a +/-1 SD band, one line per model."""
    for m in models_in(df):
        g = df[df.model == m].groupby("n_train")[metric].agg(["mean", "std"]).reset_index()
        g["std"] = g["std"].fillna(0)
        ax.plot(g.n_train, g["mean"], color=C.MODEL_COLORS[m], lw=2,
                marker=C.MODEL_MARKERS[m], ms=8, label=C.MODEL_LABELS[m])
        ax.fill_between(g.n_train, g["mean"] - g["std"], g["mean"] + g["std"],
                        color=C.MODEL_COLORS[m], alpha=0.15, lw=0)
    ax.set_xscale("log")
    sizes = sorted(df.n_train.unique())
    ax.set_xticks(sizes, [f"{s:,}" for s in sizes])
    ax.minorticks_off()
    ax.set_xlabel("Training rows (log scale)")


def fig_learning_curves(core):
    acs = core[core.dataset == "acs"]
    test, _ = acs_test_and_pool(load("acs").y)
    base = majority_baseline(load("acs").y[test])
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), layout="constrained")
    line_by_model(axes[0], acs, "roc_auc")
    axes[0].set(ylabel="ROC-AUC (higher is better)", title="Ranking quality")
    line_by_model(axes[1], acs, "macro_f1")
    axes[1].axhline(base["macro_f1"], color=MUTED, ls="--", lw=1.2)
    axes[1].annotate("Always predict majority class", (acs.n_train.min(), base["macro_f1"]),
                     xytext=(0, 6), textcoords="offset points", color=MUTED, fontsize=11)
    axes[1].set(ylabel="Macro F1 at threshold 0.5", title="Decisions at a fixed threshold")
    axes[0].legend(loc="lower right")
    fig.suptitle("ACS Income (New York, 2018): performance vs. training size, "
                 f"mean ± 1 SD over {acs.seed.nunique()} seeds", fontsize=15, x=0.01, ha="left")
    save(fig, "fig1_learning_curves")


def fig_scaling(core):
    acs = core[core.dataset == "acs"].copy()
    acs["error"] = 1 - acs["roc_auc"]
    fig, ax = plt.subplots(figsize=(6.5, 4.8), layout="constrained")
    fits = []
    for m in models_in(acs):
        g = acs[acs.model == m].groupby("n_train")["error"].mean()
        slope, intercept = np.polyfit(np.log10(g.index), np.log10(g.values), 1)
        fits.append({"model": m, "slope": slope})
        ax.plot(g.index, g.values, color=C.MODEL_COLORS[m], marker=C.MODEL_MARKERS[m],
                ms=8, lw=0, label=f"{C.MODEL_LABELS[m]} (slope {slope:.2f})")
        xs = np.array([g.index.min(), g.index.max()])
        ax.plot(xs, 10 ** (intercept + slope * np.log10(xs)), color=C.MODEL_COLORS[m], lw=1.5)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set(xlabel="Training rows (log scale)", ylabel="1 − ROC-AUC (log scale)",
           title="How fast each model improves with data")
    ax.legend(fontsize=11)
    pd.DataFrame(fits).to_csv(C.RESULTS_DIR / "scaling_slopes.csv", index=False)
    save(fig, "fig2_scaling")


def fig_shap(shap_df, dataset="acs", top=10):
    d = shap_df[shap_df.dataset == dataset]
    if d.empty:
        return
    pivot = d.pivot_table(index="feature", columns="model", values="mean_abs_shap")
    pivot = pivot[[m for m in C.MODELS if m in pivot.columns]]
    share = pivot / pivot.sum()                       # each model's importance sums to 1
    order = share.mean(axis=1).sort_values().index[-top:]
    models = list(share.columns)
    rho = pd.DataFrame(index=models, columns=models, dtype=float)
    for a in models:
        for b in models:
            rho.loc[a, b] = spearmanr(pivot[a], pivot[b]).statistic
    rho.to_csv(C.RESULTS_DIR / f"shap_rank_agreement_{dataset}.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5),
                                   gridspec_kw={"width_ratios": [1.6, 1]}, layout="constrained")
    h = 0.8 / len(models)
    y = np.arange(len(order))
    for i, m in enumerate(models):
        ax1.barh(y + (i - (len(models) - 1) / 2) * h, share.loc[order, m], height=h * 0.9,
                 color=C.MODEL_COLORS[m], label=C.MODEL_LABELS[m])
    ax1.set_yticks(y, [f.replace("_", " ") for f in order])
    ax1.set(xlabel="Share of total |SHAP| attribution",
            title=f"Top {len(order)} features per model")
    ax1.grid(axis="y", visible=False)
    ax1.legend(loc="lower right", fontsize=11)

    ax2.imshow(rho.to_numpy(dtype=float), cmap="Blues", vmin=0, vmax=1)
    labels = [C.MODEL_LABELS[m] for m in models]
    ax2.set_xticks(range(len(models)), labels, rotation=30, ha="right")
    ax2.set_yticks(range(len(models)), labels)
    ax2.grid(False)
    for i in range(len(models)):
        for j in range(len(models)):
            v = rho.iloc[i, j]
            ax2.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=12,
                     color="white" if v > 0.6 else INK)
    ax2.set_title("Do models agree on feature ranks?\n(Spearman ρ)")
    fig.suptitle("Explanations (KernelSHAP), ACS Income, 1,000 training rows",
                 fontsize=15, x=0.01, ha="left")
    save(fig, "fig3_shap")


def fig_fairness(fair):
    acs = fair[fair.dataset == "acs"]
    attrs = [a for a in ["sex", "race"] if a in set(acs.attribute)]
    fig, axes = plt.subplots(len(attrs), 2, figsize=(13, 4.3 * len(attrs)), squeeze=False, layout="constrained")
    for r, attr in enumerate(attrs):
        d = acs[acs.attribute == attr]
        for c, (metric, title) in enumerate([("eo_gap", "Equal-opportunity gap (TPR)"),
                                              ("dp_gap", "Demographic-parity gap")]):
            line_by_model(axes[r, c], d, metric)
            axes[r, c].set(ylabel=f"Gap across {attr} groups", title=title)
            axes[r, c].set_ylim(bottom=0)
    axes[0, 0].legend(loc="upper right", fontsize=11)
    fig.suptitle("Fairness gaps on ACS Income (0 = equal; lower is fairer), "
                 f"mean ± 1 SD over {acs.seed.nunique()} seeds", fontsize=15, x=0.01, ha="left")
    save(fig, "fig4_fairness")


def fig_german(core, fair):
    g = core[core.dataset == "german"]
    f = fair[fair.dataset == "german"]
    if g.empty:
        return
    models = models_in(g)
    panels = [("ROC-AUC", g, "roc_auc", None)] + [
        (f"Equal-opportunity gap ({a.replace('_', ' ')})", f[f.attribute == a], "eo_gap", a)
        for a in ["sex", "age_group"] if a in set(f.attribute)]
    fig, axes = plt.subplots(1, len(panels), figsize=(4.6 * len(panels), 4.3), layout="constrained")
    for ax, (title, d, metric, _) in zip(np.atleast_1d(axes), panels):
        stats = d.groupby("model")[metric].agg(["mean", "std"]).reindex(models)
        ax.bar(range(len(models)), stats["mean"], yerr=stats["std"], capsize=4,
               color=[C.MODEL_COLORS[m] for m in models], width=0.7)
        ax.set_xticks(range(len(models)), [C.MODEL_LABELS[m] for m in models],
                      rotation=25, ha="right")
        ax.set_title(title)
        ax.grid(axis="x", visible=False)
        for i, (v, s) in enumerate(zip(stats["mean"], stats["std"].fillna(0))):
            ax.annotate(f"{v:.2f}", (i, v + s), xytext=(0, 4), textcoords="offset points",
                        ha="center", fontsize=11, color=INK)
    fig.suptitle(f"German Credit (1,000 applicants, 70/30 splits, {g.seed.nunique()} seeds)",
                 fontsize=15, x=0.01, ha="left")
    save(fig, "fig5_german")


def table_main(core):
    acs = core[core.dataset == "acs"]
    ger = core[core.dataset == "german"]
    sizes = sorted(acs.n_train.unique())
    small, large = sizes[0], sizes[-1]

    def cell(d, metric):
        if d.empty:
            return "-"
        return f"{d[metric].mean():.3f} ± {d[metric].std(ddof=1) if len(d) > 1 else 0:.3f}"

    rows = []
    for m in models_in(core):
        rows.append({
            "Model": C.MODEL_LABELS[m],
            f"AUC, {small:,} rows": cell(acs[(acs.model == m) & (acs.n_train == small)], "roc_auc"),
            f"AUC, {large:,} rows": cell(acs[(acs.model == m) & (acs.n_train == large)], "roc_auc"),
            f"Macro F1, {large:,} rows": cell(acs[(acs.model == m) & (acs.n_train == large)],
                                              "macro_f1"),
            f"Fit + predict (s), {large:,} rows": (
                f"{(acs[(acs.model == m) & (acs.n_train == large)][['fit_s', 'predict_s']].sum(axis=1)).mean():.1f}"),
            "German Credit AUC": cell(ger[ger.model == m], "roc_auc"),
        })
    table = pd.DataFrame(rows)
    table.to_csv(C.RESULTS_DIR / "table_main.csv", index=False)
    tex = table.to_latex(index=False, escape=True).replace("±", r"$\pm$")
    (C.RESULTS_DIR / "table_main.tex").write_text(tex)
    print("\n" + table.to_string(index=False))


def main(argv=None):
    C.ensure_dirs()
    core = pd.read_csv(C.RESULTS_DIR / "core.csv")
    print("Writing figures:")
    if (core.dataset == "acs").any():
        fig_learning_curves(core)
        if core[core.dataset == "acs"].n_train.nunique() >= 2:
            fig_scaling(core)
    shap_csv = C.RESULTS_DIR / "shap_importance.csv"
    if shap_csv.exists():
        fig_shap(pd.read_csv(shap_csv))
    fair_csv = C.RESULTS_DIR / "fairness.csv"
    fair = pd.read_csv(fair_csv) if fair_csv.exists() else pd.DataFrame(
        columns=["dataset", "model", "n_train", "seed", "attribute", "dp_gap", "eo_gap"])
    if len(fair):
        fig_fairness(fair)
    fig_german(core, fair)
    table_main(core)


if __name__ == "__main__":
    main()

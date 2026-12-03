"""Poster figures about the data itself (no experiment results needed).

    fig6_scale            how small is small: training sizes vs the full dataset,
                          plus three example rows (the poster's data-example box)
    fig7_decision_maps    how each model draws its decision line, trained on two
                          features (age, hours per week) at 250 vs 5,000 rows
    fig8_data_map         2D map of the people (UMAP or t-SNE), colored by income,
                          with the 250-row training sample highlighted

    python scripts/make_data_figures.py                 # all three, UMAP map
    python scripts/make_data_figures.py --method tsne   # t-SNE map instead
    python scripts/make_data_figures.py --only map      # just one figure
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                       # noqa: E402
import numpy as np                                    # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import Rectangle              # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import config as C                                    # noqa: E402
from data import OCC_LABELS, acs_test_and_pool, acs_train_subsample, load  # noqa: E402
from make_figures import INK, MUTED, save             # noqa: E402  (shared style)
from models import build_model, make_preprocessor, warm_up_tabpfn  # noqa: E402

BLUE, ORANGE, NEUTRAL = "#2a78d6", "#eb6834", "#f0efec"
# diverging map for P(income > $50K): blue = low, gray = 0.5, orange = high
PROB_CMAP = LinearSegmentedColormap.from_list("prob", [BLUE, NEUTRAL, ORANGE])
# one sequential hue (light -> dark) for the nested size squares
SIZE_SHADES = ["#cde2fb", "#9ec5f4", "#5598e7", "#256abf", "#0d366b"]


# ------------------------------------------------------------ fig 6: scale

def fig_scale(ds):
    total = len(ds.y)
    boxes = [("All people", total), ("Test set", C.ACS_TEST_SIZE)] + [
        ("Training", n) for n in (5000, 1000, 250)]
    fig = plt.figure(figsize=(15, 6.2), layout="constrained")
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.35])
    ax = fig.add_subplot(gs[0])
    shades = ["#f0efec"] + SIZE_SHADES[1:]
    outside_y = {1000: 0.17, 250: 0.06}                # label rows for the tiny squares
    for (name, n), shade in zip(boxes, shades):
        side = np.sqrt(n / total)                      # area is proportional to rows
        ax.add_patch(Rectangle((0, 0), side, side, facecolor=shade,
                               edgecolor="white", linewidth=2))
        text = f"{name}: {n:,}\n({100 * n / total:.2g}% of all)"
        if n == total:
            ax.text(0.98, 0.97, f"All people: {n:,}", ha="right", va="top",
                    fontsize=14, color=INK)
        elif n in outside_y:
            ax.annotate(text, (side, side), xytext=(0.42, outside_y[n]), fontsize=12,
                        color=INK, va="center",
                        arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 1})
        else:
            ax.text(side - 0.01, side - 0.012, text, ha="right", va="top", fontsize=12,
                    color="white" if shade in SIZE_SHADES[3:] else INK)
    ax.set(xlim=(0, 1), ylim=(0, 1), aspect="equal")
    ax.axis("off")
    ax.set_title("How small is small? (area = number of people)", loc="left")

    # data-example box: three real rows, decoded into words
    ax2 = fig.add_subplot(gs[1])
    ax2.axis("off")
    rng = np.random.default_rng(7)
    rows = []
    for label in (1, 0, 1):
        i = rng.choice(np.flatnonzero(ds.y == label))
        x = ds.X.iloc[i]
        rows.append([f"{int(x.age)}", f"{int(x.education)}",
                     OCC_LABELS[int(x.occupation)] if x.occupation < len(OCC_LABELS) else "Unknown",
                     f"{int(x.hours_per_week)}", ds.groups.sex.iloc[i], ds.groups.race.iloc[i],
                     "Yes" if label else "No"])
    table = ax2.table(cellText=rows, loc="center", cellLoc="center",
                      colLabels=["Age", "Education\n(21 = BA)", "Occupation", "Hours /\nweek",
                                 "Sex", "Race", "Income\n> $50K?"])
    table.auto_set_font_size(False)
    table.set_fontsize(12)
    table.scale(1, 2.6)
    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor("#d9d8d4")
        if r == 0:
            cell.set_facecolor("#f0efec")
            cell.set_text_props(weight="bold")
    ax2.set_title("Three example people (10 features each; 6 shown)", loc="left")
    fig.suptitle(f"ACS Income, New York 2018: {total:,} people, "
                 f"{100 * ds.y.mean():.1f}% earn more than $50K", fontsize=16, x=0.01, ha="left")
    save(fig, "fig6_scale")


# -------------------------------------------------- fig 7: decision maps

def fig_decision_maps(ds, sizes=(250, 5000), grid=150):
    feats = ["age", "hours_per_week"]
    test, pool = acs_test_and_pool(ds.y)
    ages = np.linspace(17, 90, grid)
    hours = np.linspace(1, 99, grid)
    A, H = np.meshgrid(ages, hours)
    grid_df = ds.X[feats].iloc[:0].reindex(range(grid * grid))
    grid_df["age"], grid_df["hours_per_week"] = A.ravel(), H.ravel()

    models = C.MODELS
    if "tabpfn" in models:
        warm_up_tabpfn()
    fig, axes = plt.subplots(len(sizes), len(models), figsize=(4.2 * len(models), 3.9 * len(sizes)),
                             sharex=True, sharey=True, layout="constrained", squeeze=False)
    rng = np.random.default_rng(0)
    for r, n in enumerate(sizes):
        train = acs_train_subsample(ds.y, pool, n, seed=0)
        X_tr, y_tr = ds.X[feats].iloc[train], ds.y[train]
        shown = rng.choice(len(train), size=min(250, len(train)), replace=False)
        for c, m in enumerate(models):
            model = build_model(m, feats, [], seed=0).fit(X_tr, y_tr)
            prob = model.predict_proba(grid_df)[:, 1].reshape(A.shape)
            ax = axes[r, c]
            im = ax.pcolormesh(A, H, prob, cmap=PROB_CMAP, vmin=0, vmax=1, shading="auto")
            ax.contour(A, H, prob, levels=[0.5], colors=INK, linewidths=1.5)
            pts = X_tr.iloc[shown]
            jitter = rng.uniform(-0.4, 0.4, size=(len(pts), 2))
            ax.scatter(pts.age + jitter[:, 0], pts.hours_per_week + jitter[:, 1], s=9,
                       c=np.where(y_tr[shown] == 1, ORANGE, BLUE), edgecolors="white",
                       linewidths=0.4)
            ax.grid(False)
            if r == 0:
                ax.set_title(C.MODEL_LABELS[m])
            if c == 0:
                ax.set_ylabel(f"{n:,} training rows\nHours per week")
            if r == len(sizes) - 1:
                ax.set_xlabel("Age")
    bar = fig.colorbar(im, ax=axes, shrink=0.8, pad=0.01)
    bar.set_label("Predicted P(income > $50K)")
    fig.suptitle("How each model draws its line (trained on age and hours only; "
                 "black line = 0.5; dots = training people, orange = earns > $50K)",
                 fontsize=15, x=0.01, ha="left")
    save(fig, "fig7_decision_maps")


# ---------------------------------------------------------- fig 8: data map

def fig_data_map(ds, method="umap", n_points=8000):
    test, pool = acs_test_and_pool(ds.y)
    train250 = acs_train_subsample(ds.y, pool, 250, seed=0)
    rng = np.random.default_rng(0)
    others = rng.choice(np.setdiff1d(np.arange(len(ds.y)), train250),
                        size=n_points - len(train250), replace=False)
    idx = np.concatenate([others, train250])
    X = make_preprocessor(ds.numeric, ds.categorical).fit_transform(ds.X.iloc[idx])

    if method == "umap":
        import umap
        emb = umap.UMAP(n_neighbors=30, min_dist=0.3, random_state=0,
                        compatibility_layout=True).fit_transform(X)
    else:
        from sklearn.manifold import TSNE
        emb = TSNE(n_components=2, perplexity=40, init="pca", random_state=0).fit_transform(X)
    y = ds.y[idx]
    is_train = np.zeros(len(idx), bool)
    is_train[-len(train250):] = True

    fig, axes = plt.subplots(1, 2, figsize=(15, 7), layout="constrained")
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
    order = rng.permutation(len(idx))                  # no class drawn fully on top
    axes[0].scatter(emb[order, 0], emb[order, 1], s=4, alpha=0.6, linewidths=0,
                    c=np.where(y[order] == 1, ORANGE, BLUE))
    for color, label in [(ORANGE, "Earns > $50K"), (BLUE, "Earns ≤ $50K")]:
        axes[0].scatter([], [], s=40, c=color, label=label)
    axes[0].legend(loc="lower left", fontsize=12, markerscale=1.2)
    axes[0].set_title(f"{n_points:,} people, colored by income", loc="left")

    axes[1].scatter(emb[~is_train, 0], emb[~is_train, 1], s=4, c="#d9d8d4", linewidths=0)
    axes[1].scatter(emb[is_train, 0], emb[is_train, 1], s=28,
                    c=np.where(y[is_train] == 1, ORANGE, BLUE), edgecolors=INK, linewidths=0.6)
    axes[1].set_title("The 250 people a model sees at the smallest size", loc="left")
    name = "UMAP" if method == "umap" else "t-SNE"
    fig.suptitle(f"A map of the data ({name} of all 10 features): high and low earners overlap "
                 "almost everywhere", fontsize=16, x=0.01, ha="left")
    save(fig, f"fig8_data_map_{method}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=["umap", "tsne"], default="umap")
    ap.add_argument("--only", choices=["scale", "decision", "map"])
    args = ap.parse_args(argv)
    C.ensure_dirs()
    ds = load("acs")
    print("Writing data figures:")
    if args.only in (None, "scale"):
        fig_scale(ds)
    if args.only in (None, "map"):
        fig_data_map(ds, args.method)
    if args.only in (None, "decision"):
        fig_decision_maps(ds)


if __name__ == "__main__":
    main()

"""Phase 3 (RQ2, explanations): SHAP feature attributions for every model.

Uses KernelSHAP (Lundberg & Lee, 2017) for all four models, on the original
features (10 for ACS, 20 for German Credit), so the comparison is like for
like. Each model is refit at one training size and seed (ACS: 1,000 rows;
German Credit: its full training split).

Writes results/shap_importance.csv: mean |SHAP value| per model and feature.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import shap

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import config as C                                     # noqa: E402
from data import iter_runs, load                       # noqa: E402
from models import build_model, warm_up_tabpfn         # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["acs", "german"])
    ap.add_argument("--models", nargs="+", default=C.MODELS)
    ap.add_argument("--rows", type=int, default=C.SHAP_ROWS)
    ap.add_argument("--nsamples", type=int, default=C.SHAP_NSAMPLES)
    ap.add_argument("--background", type=int, default=C.SHAP_BACKGROUND)
    args = ap.parse_args(argv)

    C.ensure_dirs()
    out_csv = C.RESULTS_DIR / "shap_importance.csv"
    if "tabpfn" in args.models:
        warm_up_tabpfn()
    shap_rows = []
    for ds_name in args.datasets:
        ds = load(ds_name)
        size = [C.SHAP_ACS_SIZE] if ds_name == "acs" else None
        n, seed, train, test = next(r for r in iter_runs(ds, size, [C.SHAP_SEED]))
        X_tr, y_tr = ds.X.iloc[train], ds.y[train]
        rng = np.random.default_rng(C.SHAP_SEED)
        explain_idx = rng.choice(test, size=min(args.rows, len(test)), replace=False)
        X_explain = ds.X.loc[explain_idx]
        background = X_tr.sample(n=args.background, random_state=C.SHAP_SEED)
        columns, cat_cols = list(ds.X.columns), ds.categorical

        for model_name in args.models:
            model = build_model(model_name, ds.numeric, ds.categorical, seed).fit(X_tr, y_tr)

            def predict(a):
                frame = pd.DataFrame(a, columns=columns)
                frame[cat_cols] = frame[cat_cols].round().astype(int)
                return model.predict_proba(frame)[:, 1]

            t0 = time.perf_counter()
            explainer = shap.KernelExplainer(predict, background.to_numpy(dtype=float))
            values = explainer.shap_values(X_explain.to_numpy(dtype=float),
                                           nsamples=args.nsamples, silent=True)
            elapsed = time.perf_counter() - t0
            importance = np.abs(np.asarray(values)).mean(axis=0)
            for feature, imp in zip(columns, importance):
                shap_rows.append({"dataset": ds_name, "model": model_name, "feature": feature,
                                  "mean_abs_shap": imp, "n_train": n, "seed": seed})
            top = columns[int(np.argmax(importance))]
            print(f"{ds_name:7s} {model_name:8s} top feature: {top:22s} ({elapsed:.0f}s)")
            pd.DataFrame(shap_rows).to_csv(out_csv, index=False)
    print(f"\nWrote {out_csv}")


if __name__ == "__main__":
    main()

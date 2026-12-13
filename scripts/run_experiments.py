"""Phase 2 (RQ1): train every model at every training size and seed.

Writes one row per run to results/core.csv and saves each run's test-set
probabilities to results/preds/, so fairness metrics can be computed later
without retraining. Runs that already finished are skipped, so the script
can be stopped and restarted safely.

    python scripts/run_experiments.py                 # everything
    python scripts/run_experiments.py --quick         # 1 seed, 2 sizes: pipeline check
    python scripts/run_experiments.py --datasets german --models xgboost
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import config as C                                    # noqa: E402
from data import iter_runs, load                      # noqa: E402
from evaluation import performance                    # noqa: E402
from models import DEVICE, build_model, warm_up_tabpfn  # noqa: E402

CORE_CSV = C.RESULTS_DIR / "core.csv"


def pred_path(dataset, model, n, seed) -> Path:
    return C.PRED_DIR / f"{dataset}_{model}_n{n}_s{seed}.npy"


def test_path(dataset, seed) -> Path:
    return C.PRED_DIR / f"{dataset}_test_s{seed}.npz"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["acs", "german"])
    ap.add_argument("--models", nargs="+", default=C.MODELS)
    ap.add_argument("--seeds", nargs="+", type=int, default=C.SEEDS)
    ap.add_argument("--sizes", nargs="+", type=int, default=C.ACS_SIZES)
    ap.add_argument("--quick", action="store_true", help="1 seed and 2 sizes")
    args = ap.parse_args(argv)
    if args.quick:
        args.seeds, args.sizes = [0], [250, 1000]

    C.ensure_dirs()
    rows = pd.read_csv(CORE_CSV).to_dict("records") if CORE_CSV.exists() else []
    # Keep only finished runs whose saved predictions are present. The repo does
    # not ship results/preds/, so on a fresh copy every run is re-run instead of
    # being skipped (which would break the fairness step).
    rows = [r for r in rows
            if pred_path(r["dataset"], r["model"], r["n_train"], r["seed"]).exists()
            and test_path(r["dataset"], r["seed"]).exists()]
    done = {(r["dataset"], r["model"], r["n_train"], r["seed"]) for r in rows}
    print(f"Device: {DEVICE}. {len(done)} runs already in {CORE_CSV.name}.")
    if "tabpfn" in args.models:
        warm_up_tabpfn()

    for ds_name in args.datasets:
        ds = load(ds_name)
        print(f"\n{ds_name}: {len(ds.y):,} rows, {ds.X.shape[1]} features, "
              f"positive rate {ds.y.mean():.3f}")
        for n, seed, train, test in iter_runs(ds, args.sizes, args.seeds):
            # save the test labels and protected groups once per split
            if not test_path(ds_name, seed).exists():
                np.savez(test_path(ds_name, seed), idx=test, y=ds.y[test],
                         **{f"group_{c}": ds.groups[c].to_numpy()[test].astype(str)
                            for c in ds.groups.columns})
            X_tr, y_tr = ds.X.iloc[train], ds.y[train]
            X_te, y_te = ds.X.iloc[test], ds.y[test]
            for model_name in args.models:
                if (ds_name, model_name, n, seed) in done:
                    continue
                model = build_model(model_name, ds.numeric, ds.categorical, seed)
                t0 = time.perf_counter()
                model.fit(X_tr, y_tr)
                fit_s = time.perf_counter() - t0
                t0 = time.perf_counter()
                prob = model.predict_proba(X_te)[:, 1]
                pred_s = time.perf_counter() - t0
                np.save(pred_path(ds_name, model_name, n, seed), prob)

                row = {"dataset": ds_name, "model": model_name, "n_train": n, "seed": seed,
                       **performance(y_te, prob), "fit_s": fit_s, "predict_s": pred_s,
                       "best_params": str(getattr(model, "best_params_", ""))}
                rows.append(row)
                done.add((ds_name, model_name, n, seed))
                pd.DataFrame(rows).to_csv(CORE_CSV, index=False)   # save after every run
                print(f"  {model_name:8s} n={n:5d} seed={seed}  AUC={row['roc_auc']:.3f}  "
                      f"F1={row['macro_f1']:.3f}  fit={fit_s:6.1f}s  predict={pred_s:5.1f}s")
    print(f"\nDone. Results in {CORE_CSV}")


if __name__ == "__main__":
    main()
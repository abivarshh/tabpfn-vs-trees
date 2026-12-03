"""Phase 3 (RQ2, fairness): fairness gaps for every saved run.

Reads results/core.csv and the saved probabilities; no model is retrained.
Writes results/fairness.csv (one row per run and protected attribute) and
results/fairness_by_group.csv (per-group rates at the reference size).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import config as C                                     # noqa: E402
from evaluation import by_group, fairness_gaps         # noqa: E402
from run_experiments import CORE_CSV, pred_path, test_path  # noqa: E402


def main(argv=None):
    core = pd.read_csv(CORE_CSV)
    gap_rows, group_tables = [], []
    for r in core.itertuples():
        test = np.load(test_path(r.dataset, r.seed))
        prob = np.load(pred_path(r.dataset, r.model, r.n_train, r.seed))
        y = test["y"]
        for key in [k for k in test.files if k.startswith("group_")]:
            attr = key.removeprefix("group_")
            gaps = fairness_gaps(y, prob, test[key])
            gap_rows.append({"dataset": r.dataset, "model": r.model, "n_train": r.n_train,
                             "seed": r.seed, "attribute": attr, **gaps})
            reference = C.SHAP_ACS_SIZE if r.dataset == "acs" else r.n_train
            if r.n_train == reference:
                t = by_group(y, prob, test[key]).reset_index(names="group")
                t.insert(0, "attribute", attr)
                t.insert(0, "seed", r.seed)
                t.insert(0, "model", r.model)
                t.insert(0, "dataset", r.dataset)
                group_tables.append(t)

    gaps = pd.DataFrame(gap_rows)
    gaps.to_csv(C.RESULTS_DIR / "fairness.csv", index=False)
    groups = pd.concat(group_tables)
    summary = (groups.groupby(["dataset", "model", "attribute", "group"])
               .mean(numeric_only=True).drop(columns="seed").reset_index())
    summary.to_csv(C.RESULTS_DIR / "fairness_by_group.csv", index=False)

    small = summary[summary["n"] < 100]
    if len(small):
        print("Note: these test-set groups have under 100 people, so their rates are noisy:")
        print(small[["dataset", "attribute", "group", "n"]].drop_duplicates().to_string(index=False))
    print(gaps.groupby(["dataset", "attribute", "model"])[["dp_gap", "eo_gap"]]
          .mean().round(3).to_string())
    print(f"\nWrote fairness.csv and fairness_by_group.csv to {C.RESULTS_DIR}")


if __name__ == "__main__":
    main()

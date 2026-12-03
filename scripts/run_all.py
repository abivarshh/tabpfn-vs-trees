"""Run the whole project end to end, in order.

    python scripts/run_all.py            # full run (about 30-60 min on one GPU)
    python scripts/run_all.py --quick    # fast pipeline check (a few minutes)

Steps: download/cache data -> experiments (RQ1) -> fairness (RQ2) ->
SHAP (RQ2) -> figures and table -> model card. Each step reuses finished
work, so the command can be rerun after an interruption.
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import make_figures                                     # noqa: E402
import make_model_card                                  # noqa: E402
import run_experiments                                  # noqa: E402
import run_fairness                                     # noqa: E402
import run_shap                                         # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--skip-shap", action="store_true")
    args = ap.parse_args()

    start = time.perf_counter()
    print("== 1/5 Experiments")
    run_experiments.main(["--quick"] if args.quick else [])
    print("\n== 2/5 Fairness")
    run_fairness.main([])
    if not args.skip_shap:
        print("\n== 3/5 SHAP")
        run_shap.main(["--rows", "20", "--nsamples", "100"] if args.quick else [])
    print("\n== 4/5 Figures and table")
    make_figures.main([])
    print("\n== 5/5 Model card")
    make_model_card.main([])
    print(f"\nAll done in {(time.perf_counter() - start) / 60:.1f} min.")


if __name__ == "__main__":
    main()

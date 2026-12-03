"""Project-wide settings: paths, seeds, training sizes and model names.

Every script reads its settings from here, so one change applies everywhere.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
RESULTS_DIR = ROOT / "results"
PRED_DIR = RESULTS_DIR / "preds"
FIG_DIR = ROOT / "figures"

# Experimental invariants (kept identical for every model and run)
SEEDS = [0, 1, 2, 3, 4]
ACS_SIZES = [250, 500, 1000, 2000, 5000]
ACS_TEST_SIZE = 10_000        # one fixed, stratified test set for all ACS runs
GERMAN_TEST_FRACTION = 0.3    # repeated stratified 70/30 splits, one per seed
SPLIT_SEED = 2026             # seed for carving the fixed ACS test set
THRESHOLD = 0.5               # decision threshold for accuracy, F1 and fairness
CV_FOLDS = 3                  # cross-validation folds for tuning (training data only)

# SHAP settings (run at one training size and one seed)
SHAP_ACS_SIZE = 1000
SHAP_SEED = 0
SHAP_ROWS = 100               # test rows explained per model
SHAP_BACKGROUND = 25          # background rows sampled from the training set
SHAP_NSAMPLES = 300           # KernelSHAP coalitions per explained row

MODELS = ["logreg", "xgboost", "mlp", "tabpfn"]
MODEL_LABELS = {
    "logreg": "Logistic regression",
    "xgboost": "XGBoost",
    "mlp": "MLP",
    "tabpfn": "TabPFN v2",
}
# Colorblind-checked categorical palette (fixed order, one color per model);
# every figure also uses a marker shape and a legend, so color is never the only cue.
MODEL_COLORS = {
    "logreg": "#2a78d6",
    "xgboost": "#eb6834",
    "mlp": "#1baf7a",
    "tabpfn": "#eda100",
}
MODEL_MARKERS = {"logreg": "o", "xgboost": "s", "mlp": "^", "tabpfn": "D"}


def ensure_dirs() -> None:
    for d in (DATA_DIR, RAW_DIR, RESULTS_DIR, PRED_DIR, FIG_DIR):
        d.mkdir(parents=True, exist_ok=True)

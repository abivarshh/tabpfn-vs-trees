"""Accuracy and fairness metrics computed from saved test-set probabilities."""
import numpy as np
import pandas as pd
from fairlearn.metrics import (MetricFrame, demographic_parity_difference,
                               equal_opportunity_difference, selection_rate,
                               true_positive_rate)
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

from config import THRESHOLD


def performance(y_true, prob) -> dict:
    pred = (prob >= THRESHOLD).astype(int)
    return {"roc_auc": roc_auc_score(y_true, prob),
            "accuracy": accuracy_score(y_true, pred),
            "macro_f1": f1_score(y_true, pred, average="macro")}


def fairness_gaps(y_true, prob, sensitive) -> dict:
    """Largest minus smallest group value (0 = equal treatment)."""
    pred = (prob >= THRESHOLD).astype(int)
    return {
        # gap in how often each group is predicted positive
        "dp_gap": demographic_parity_difference(y_true, pred, sensitive_features=sensitive),
        # gap in true positive rate (Hardt et al., 2016)
        "eo_gap": equal_opportunity_difference(y_true, pred, sensitive_features=sensitive),
    }


def by_group(y_true, prob, sensitive) -> pd.DataFrame:
    pred = (prob >= THRESHOLD).astype(int)
    frame = MetricFrame(
        metrics={"selection_rate": selection_rate, "true_positive_rate": true_positive_rate,
                 "accuracy": accuracy_score},
        y_true=y_true, y_pred=pred, sensitive_features=sensitive)
    table = frame.by_group.copy()
    table["n"] = pd.Series(sensitive).value_counts().reindex(table.index).to_numpy()
    return table


def mean_std(series: pd.Series) -> str:
    return f"{series.mean():.3f} ± {series.std(ddof=1) if len(series) > 1 else 0:.3f}"


def majority_baseline(y_true) -> dict:
    """Scores of always predicting the most common class (for reference)."""
    pred = np.full(len(y_true), int(np.mean(y_true) >= 0.5))
    return {"roc_auc": 0.5, "accuracy": accuracy_score(y_true, pred),
            "macro_f1": f1_score(y_true, pred, average="macro")}

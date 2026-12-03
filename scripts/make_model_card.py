"""Model card (Mitchell et al., 2019) for the recommended model, filled from results.

The recommended model is the one with the highest mean ROC-AUC on ACS Income
at the reference size (1,000 training rows). Writes results/model_card.md.
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import config as C                                   # noqa: E402


def main(argv=None):
    core = pd.read_csv(C.RESULTS_DIR / "core.csv")
    fair = pd.read_csv(C.RESULTS_DIR / "fairness.csv")
    groups = pd.read_csv(C.RESULTS_DIR / "fairness_by_group.csv")

    acs = core[core.dataset == "acs"]
    ref = C.SHAP_ACS_SIZE if C.SHAP_ACS_SIZE in set(acs.n_train) else acs.n_train.max()
    at_ref = acs[acs.n_train == ref].groupby("model")["roc_auc"].mean()
    best = at_ref.idxmax()
    label = C.MODEL_LABELS[best]

    perf = acs[acs.model == best].groupby("n_train")[["roc_auc", "macro_f1", "accuracy"]]
    perf = perf.mean().round(3).reset_index()
    perf_md = "\n".join(f"| {r.n_train:,} | {r.roc_auc:.3f} | {r.macro_f1:.3f} | {r.accuracy:.3f} |"
                        for r in perf.itertuples())
    gaps = (fair[(fair.dataset == "acs") & (fair.model == best) & (fair.n_train == ref)]
            .groupby("attribute")[["eo_gap", "dp_gap"]].mean().round(3))
    gap_md = "\n".join(f"| {a} | {r.eo_gap:.3f} | {r.dp_gap:.3f} |" for a, r in gaps.iterrows())
    g = groups[(groups.dataset == "acs") & (groups.model == best)]
    group_md = "\n".join(
        f"| {r.attribute} | {r.group} | {int(r.n):,} | {r.selection_rate:.3f} | "
        f"{r.true_positive_rate:.3f} | {r.accuracy:.3f} |" for r in g.itertuples())

    card = f"""# Model card: {label} for income prediction on small census samples

## Model details
- **Model:** {label}, chosen because it had the highest mean ROC-AUC at {ref:,} training rows
  ({at_ref[best]:.3f}) among logistic regression, XGBoost, an MLP and TabPFN v2.
- **Developed by:** an IDAI 610 term project, Fall 2026, for research and teaching.
- **Inputs:** 10 ACS person features: age, hours worked per week, education, class of
  worker, marital status, relationship, occupation group, born in a US state, sex, race.
- **Output:** probability that annual income is above 50,000 USD; decision threshold {C.THRESHOLD}.

## Intended use
- **Intended:** studying how model choice affects accuracy, explanations and fairness
  when only small tabular samples are available.
- **Out of scope:** any real decision about an individual (hiring, lending, benefits).
  The label is a proxy built from survey data and is not a measure of merit or need.

## Factors
Performance and errors are reported for groups defined by **sex** (male, female) and
**race** (White, Black, Asian, Other), the protected attributes available in the data.

## Metrics
- ROC-AUC (ranking quality across all thresholds) and macro F1 (decisions at {C.THRESHOLD}).
- Equal-opportunity gap: largest minus smallest true positive rate across groups.
- Demographic-parity gap: largest minus smallest positive-prediction rate across groups.
- Mean over {acs.seed.nunique()} random training subsamples.

## Training and evaluation data
- **Source:** U.S. Census Bureau ACS 2018 1-Year PUMS, New York, via the folktables
  ACSIncome task (Ding et al., 2021). Public, de-identified data.
- **Training:** stratified random subsamples of 250 to 5,000 rows.
- **Evaluation:** one fixed, stratified held-out set of {C.ACS_TEST_SIZE:,} rows.

## Quantitative analyses
**Performance by training size**

| Training rows | ROC-AUC | Macro F1 | Accuracy |
| --- | --- | --- | --- |
{perf_md}

**Fairness gaps at {ref:,} training rows**

| Attribute | Equal-opportunity gap | Demographic-parity gap |
| --- | --- | --- |
{gap_md}

**Rates by group at {ref:,} training rows**

| Attribute | Group | Test rows | Positive-prediction rate | True positive rate | Accuracy |
| --- | --- | --- | --- | --- | --- |
{group_md}

## Ethical considerations
- Sex and race are used as input features (the standard ACSIncome setup), which can let
  the model reproduce historical income gaps between groups.
- Groups with few test rows have noisy rates; small differences should not be over-read.

## Caveats and recommendations
- Results come from one state and one year; they may not transfer elsewhere.
- Fairness gaps depend on the {C.THRESHOLD} threshold; a different threshold changes them.
- Re-evaluate on the target population before any use beyond research.
"""
    out = C.RESULTS_DIR / "model_card.md"
    out.write_text(card)
    print(f"Recommended model: {label}. Wrote {out}")


if __name__ == "__main__":
    main()

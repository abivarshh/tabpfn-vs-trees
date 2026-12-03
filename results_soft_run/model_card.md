# Model card: TabPFN v2 for income prediction on small census samples

## Model details
- **Model:** TabPFN v2, chosen because it had the highest mean ROC-AUC at 1,000 training rows
  (0.861) among logistic regression, XGBoost, an MLP and TabPFN v2.
- **Developed by:** an IDAI 610 term project, Fall 2026, for research and teaching.
- **Inputs:** 10 ACS person features: age, hours worked per week, education, class of
  worker, marital status, relationship, occupation group, born in a US state, sex, race.
- **Output:** probability that annual income is above 50,000 USD; decision threshold 0.5.

## Intended use
- **Intended:** studying how model choice affects accuracy, explanations and fairness
  when only small tabular samples are available.
- **Out of scope:** any real decision about an individual (hiring, lending, benefits).
  The label is a proxy built from survey data and is not a measure of merit or need.

## Factors
Performance and errors are reported for groups defined by **sex** (male, female) and
**race** (White, Black, Asian, Other), the protected attributes available in the data.

## Metrics
- ROC-AUC (ranking quality across all thresholds) and macro F1 (decisions at 0.5).
- Equal-opportunity gap: largest minus smallest true positive rate across groups.
- Demographic-parity gap: largest minus smallest positive-prediction rate across groups.
- Mean over 1 random training subsamples.

## Training and evaluation data
- **Source:** U.S. Census Bureau ACS 2018 1-Year PUMS, New York, via the folktables
  ACSIncome task (Ding et al., 2021). Public, de-identified data.
- **Training:** stratified random subsamples of 250 to 5,000 rows.
- **Evaluation:** one fixed, stratified held-out set of 10,000 rows.

## Quantitative analyses
**Performance by training size**

| Training rows | ROC-AUC | Macro F1 | Accuracy |
| --- | --- | --- | --- |
| 250 | 0.835 | 0.746 | 0.760 |
| 1,000 | 0.861 | 0.773 | 0.781 |

**Fairness gaps at 1,000 training rows**

| Attribute | Equal-opportunity gap | Demographic-parity gap |
| --- | --- | --- |
| race | 0.301 | 0.277 |
| sex | 0.113 | 0.167 |

**Rates by group at 1,000 training rows**

| Attribute | Group | Test rows | Positive-prediction rate | True positive rate | Accuracy |
| --- | --- | --- | --- | --- | --- |
| race | Asian | 934 | 0.464 | 0.813 | 0.801 |
| race | Black | 1,132 | 0.331 | 0.659 | 0.777 |
| race | Other | 771 | 0.187 | 0.511 | 0.818 |
| race | White | 7,163 | 0.429 | 0.729 | 0.775 |
| sex | Female | 4,904 | 0.317 | 0.655 | 0.792 |
| sex | Male | 5,096 | 0.484 | 0.768 | 0.771 |

## Ethical considerations
- Sex and race are used as input features (the standard ACSIncome setup), which can let
  the model reproduce historical income gaps between groups.
- Groups with few test rows have noisy rates; small differences should not be over-read.

## Caveats and recommendations
- Results come from one state and one year; they may not transfer elsewhere.
- Fairness gaps depend on the 0.5 threshold; a different threshold changes them.
- Re-evaluate on the target population before any use beyond research.

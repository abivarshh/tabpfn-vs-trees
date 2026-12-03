# tabpfn-vs-trees

Which model works best when you only have a small table of data about people?
I compare four models on U.S. Census income data and check their **accuracy**,
**explanations** and **fairness**.

IDAI 610 term project, Fall 2026. Abivarshini Baskaran.

## The models

| Model | What it is |
| --- | --- |
| Logistic regression | Simple baseline |
| XGBoost | Boosted decision trees |
| MLP | Small neural network |
| TabPFN v2 | Foundation model that predicts without training |

## The data

- **ACS Income:** 103,021 New York adults, 2018 (U.S. Census, via folktables).
  Goal: predict income above $50,000. Each model trains on 250 to 5,000 rows and is
  tested on the same 10,000 rows.
- **German Credit:** 1,000 loan applicants (UCI). Goal: predict good or bad credit.

Both datasets are public and de-identified. They are saved in `data/`.

## How to run

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/run_all.py            # full run, about 30-60 min on a GPU
python scripts/run_all.py --quick    # short test run, a few minutes
```

The first run needs internet to download the TabPFN model. Results go to `results/`
and figures to `figures/`. If a run stops, run the same command again to continue.

## What each script does

| Script | Output |
| --- | --- |
| `run_experiments.py` | Accuracy for every model, size and seed (`results/core.csv`) |
| `run_fairness.py` | Fairness gaps by sex and race (`results/fairness.csv`) |
| `run_shap.py` | Which features each model uses (`results/shap_importance.csv`) |
| `make_figures.py` | Poster figures and the results table |
| `make_model_card.py` | Model card for the best model (`results/model_card.md`) |
| `make_data_figures.py` | Data figures: dataset scale, decision maps, UMAP/t-SNE map (`figures/fig6`-`fig8`) |

## Rules every run follows

- The same test set for every model; it never overlaps the training data.
- Tuning uses training data only.
- Seeds 0 to 4, so results can be repeated exactly.
- Decision threshold 0.5.

All settings are in `src/config.py`.

## Tested on

Ubuntu 26, Python 3.14.4, PyTorch 2.15.0, NVIDIA RTX 5050 Laptop GPU (8 GB).
It also runs on CPU, more slowly.

## AI use

See `AI_STATEMENT.md`.
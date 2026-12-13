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
| MLP | Multi-layer perceptron - Small neural network |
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

## Running on narnia

Tested on narnia on Dec 13, 2026 (NVIDIA A16, driver CUDA 13.4). The quick run
reproduced the laptop results exactly.

```bash
# 1. Create a Python 3.14 environment (Miniconda)
conda create -n tabpfn python=3.14 -y
conda activate tabpfn

# 2. Unzip the submission and install the pinned packages (5-10 min)
mkdir -p ~/projects/tabpfn-vs-trees && cd ~/projects/tabpfn-vs-trees
unzip -q /path/to/tabpfn-vs-trees.zip
pip install -r requirements.txt

# 3. Check the GPU (replace 15 with your assigned GPU number)
CUDA_VISIBLE_DEVICES=15 python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"

# 4. Smoke test: downloads the TabPFN v2 weights (29 MB) on first use
CUDA_VISIBLE_DEVICES=15 python scripts/smoke_test.py

# 5. Quick run (about 6 min) or full run
CUDA_VISIBLE_DEVICES=15 python scripts/run_all.py --quick
CUDA_VISIBLE_DEVICES=15 python scripts/run_all.py
```

Expected smoke test: accuracy 0.965, ROC-AUC 0.994. Expected quick run (ACS, 1,000 rows):
ROC-AUC 0.849 (logistic regression), 0.841 (XGBoost), 0.854 (MLP), 0.861 (TabPFN v2).

Notes:

- Internet access is needed for `pip`, the ACS download (folktables) and the TabPFN
  weights (Hugging Face). The processed datasets are already in `data/`.
- No Prior Labs account is needed: the code uses TabPFN **v2** weights on purpose.
- A run writes into `results/` and `figures/`, replacing the committed full-run results.
  To keep them, run in a second copy of the folder.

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

- Ubuntu 26, Python 3.14.4, PyTorch 2.15.0, NVIDIA RTX 5050 Laptop GPU (8 GB).
- narnia (RIT GCCIS), Python 3.14.7, PyTorch 2.15.0, NVIDIA A16 (16 GB).

It also runs on CPU, more slowly.
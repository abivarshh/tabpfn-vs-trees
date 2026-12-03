"""Phase 0 smoke test: check that TabPFN v2 runs on this machine.

Generated with an AI assistant (Claude); disclosed in my
"Use of Auto-generative Content with Tools" statement.
"""
import time

import torch
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from tabpfn import TabPFNClassifier
from tabpfn.constants import ModelVersion

# Small, easy binary classification dataset (569 rows, 30 features)
X, y = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=0, stratify=y
)

# Use the GPU if PyTorch can see it, otherwise fall back to the CPU
device = "cuda" if torch.cuda.is_available() else "cpu"

# Load the v2 weights (the version described in Hollmann et al., Nature 2025),
# not the library's default TabPFN-3.5
model = TabPFNClassifier.create_default_for_version(ModelVersion.V2, device=device)

start = time.perf_counter()
model.fit(X_train, y_train)
fit_seconds = time.perf_counter() - start

start = time.perf_counter()
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]
predict_seconds = time.perf_counter() - start

print(f"Device:        {device}"
      + (f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else ""))
print(f"Train / test:  {len(y_train)} / {len(y_test)} rows")
print(f"Accuracy:      {accuracy_score(y_test, y_pred):.3f}")
print(f"ROC-AUC:       {roc_auc_score(y_test, y_prob):.3f}")
print(f"Fit time:      {fit_seconds:.2f} s")
print(f"Predict time:  {predict_seconds:.2f} s")

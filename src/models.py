"""The four models, each wrapped as a scikit-learn pipeline.

Every pipeline starts with the same preprocessing step (scale numeric
columns, one-hot encode categorical codes), fitted on training data only.
Tuning uses cross-validation on the training data only, so the test set
never influences any choice.
"""
import copy

import numpy as np
import torch
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from config import CV_FOLDS

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def make_preprocessor(numeric, categorical) -> ColumnTransformer:
    return ColumnTransformer([
        ("num", StandardScaler(), numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
    ])


# --------------------------------------------------------------------- MLP

class _Net(torch.nn.Module):
    def __init__(self, n_in: int, hidden=(128, 64), dropout=0.2):
        super().__init__()
        layers, prev = [], n_in
        for h in hidden:
            layers += [torch.nn.Linear(prev, h), torch.nn.ReLU(), torch.nn.Dropout(dropout)]
            prev = h
        layers.append(torch.nn.Linear(prev, 1))        # one logit; sigmoid gives P(y=1)
        self.layers = torch.nn.Sequential(*layers)

    def forward(self, x):
        return self.layers(x).squeeze(-1)


class TorchMLPClassifier(BaseEstimator, ClassifierMixin):
    """Two-hidden-layer MLP trained with Adam and early stopping.

    A small grid of (learning rate, weight decay) settings is tried; each is
    trained on 80% of the training data and the one with the lowest
    validation loss on the other 20% is kept.
    """

    def __init__(self, grid=((1e-3, 1e-4), (1e-3, 1e-3), (3e-3, 1e-4), (3e-3, 1e-3)),
                 batch_size=64, max_epochs=300, patience=20, random_state=0):
        self.grid = grid
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.random_state = random_state

    def _train_one(self, X_tr, y_tr, X_va, y_va, lr, wd):
        torch.manual_seed(self.random_state)
        net = _Net(X_tr.shape[1]).to(DEVICE)
        opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=wd)
        loss_fn = torch.nn.BCEWithLogitsLoss()
        gen = torch.Generator(device="cpu").manual_seed(self.random_state)
        best_loss, best_state, bad_epochs = np.inf, None, 0
        for _ in range(self.max_epochs):
            net.train()
            order = torch.randperm(len(X_tr), generator=gen)
            for start in range(0, len(order), self.batch_size):
                batch = order[start:start + self.batch_size]
                opt.zero_grad()
                loss = loss_fn(net(X_tr[batch]), y_tr[batch])
                loss.backward()                    # backpropagation: gradients of the loss
                opt.step()                         # Adam step downhill
            net.eval()
            with torch.no_grad():
                val_loss = loss_fn(net(X_va), y_va).item()
            if val_loss < best_loss - 1e-4:
                best_loss, best_state, bad_epochs = val_loss, copy.deepcopy(net.state_dict()), 0
            else:
                bad_epochs += 1
                if bad_epochs >= self.patience:   # early stopping
                    break
        net.load_state_dict(best_state)
        return net, best_loss

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.float32)
        self.classes_ = np.array([0, 1])
        X_tr, X_va, y_tr, y_va = train_test_split(X, y, test_size=0.2, stratify=y,
                                                  random_state=self.random_state)
        to_t = lambda a: torch.tensor(a, device=DEVICE)
        X_tr, X_va, y_tr, y_va = map(to_t, (X_tr, X_va, y_tr, y_va))
        best = None
        for lr, wd in self.grid:
            net, val_loss = self._train_one(X_tr, y_tr, X_va, y_va, lr, wd)
            if best is None or val_loss < best[1]:
                best = (net, val_loss, (lr, wd))
        self.net_, self.val_loss_, self.best_params_ = best
        return self

    def predict_proba(self, X):
        X = torch.tensor(np.asarray(X, dtype=np.float32), device=DEVICE)
        self.net_.eval()
        with torch.no_grad():
            p1 = torch.sigmoid(self.net_(X)).cpu().numpy()
        return np.column_stack([1 - p1, p1])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


# ------------------------------------------------------------------ TabPFN

def make_tabpfn(seed: int):
    from tabpfn import TabPFNClassifier
    from tabpfn.constants import ModelVersion

    # v2 weights = the model described in Hollmann et al. (Nature, 2025)
    return TabPFNClassifier.create_default_for_version(
        ModelVersion.V2, device=DEVICE, random_state=seed)


def warm_up_tabpfn() -> None:
    """Run TabPFN once on tiny data so later timings exclude one-time GPU setup."""
    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(64, 5)), np.tile([0, 1], 32)
    make_tabpfn(0).fit(X, y).predict_proba(X)


# ------------------------------------------------------------- the factory

def build_model(name: str, numeric, categorical, seed: int):
    """Return an unfitted estimator (a pipeline, or a tuning search over one)."""
    prep = make_preprocessor(numeric, categorical)
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=seed)

    if name == "logreg":
        # newton-cg: Newton's method with each step solved by conjugate gradient
        pipe = Pipeline([("prep", prep), ("model", LogisticRegression(
            solver="newton-cg", max_iter=2000))])
        return GridSearchCV(pipe, {"model__C": [0.01, 0.1, 1.0, 10.0]},
                            cv=cv, scoring="roc_auc")
    if name == "xgboost":
        pipe = Pipeline([("prep", prep), ("model", XGBClassifier(
            n_estimators=300, tree_method="hist", eval_metric="logloss",
            n_jobs=-1, random_state=seed))])
        grid = {"model__max_depth": [3, 5], "model__learning_rate": [0.05, 0.1],
                "model__reg_lambda": [1.0, 5.0]}
        return GridSearchCV(pipe, grid, cv=cv, scoring="roc_auc")
    if name == "mlp":
        return Pipeline([("prep", prep), ("model", TorchMLPClassifier(random_state=seed))])
    if name == "tabpfn":
        return Pipeline([("prep", prep), ("model", make_tabpfn(seed))])   # no tuning
    raise ValueError(f"unknown model: {name}")


def fitted_pipeline(model):
    """The fitted pipeline inside a tuning search (or the model itself)."""
    return model.best_estimator_ if hasattr(model, "best_estimator_") else model

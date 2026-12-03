"""Load, clean and split the two datasets.

All features are returned as numbers: numeric columns as they are, and
categorical columns as integer codes. The models one-hot encode the
categorical codes themselves (see models.py), which keeps the raw table
small (10 or 20 columns) so SHAP can explain the original features.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from config import ACS_TEST_SIZE, DATA_DIR, GERMAN_TEST_FRACTION, RAW_DIR, SPLIT_SEED


@dataclass
class Dataset:
    name: str
    X: pd.DataFrame          # model inputs (numeric + integer-coded categorical)
    y: np.ndarray            # binary label, 1 = positive class
    groups: pd.DataFrame     # protected attributes used only for fairness metrics
    numeric: list
    categorical: list
    category_names: dict     # column -> {code: readable label}, for documentation


# ---------------------------------------------------------------- ACS Income

ACS_CACHE = DATA_DIR / "acs_income_ny_2018.csv"

# 2018 Census occupation (OCCP) code ranges -> major occupation groups
OCC_EDGES = [0, 500, 1000, 1300, 1600, 2000, 2100, 2200, 2600, 3000, 3600, 3700,
             4000, 4200, 4300, 4700, 5000, 6000, 6200, 7000, 7700, 9000, 9800, 9900, 10000]
OCC_LABELS = ["Management", "Business/finance", "Computer/math", "Engineering",
              "Science", "Community service", "Legal", "Education", "Arts/media",
              "Healthcare practitioner", "Healthcare support", "Protective service",
              "Food service", "Cleaning/maintenance", "Personal care", "Sales",
              "Office/admin", "Farming/fishing", "Construction/extraction",
              "Installation/repair", "Production", "Transportation", "Military",
              "Unemployed"]


def _download_acs() -> pd.DataFrame:
    """Download New York 2018 ACS person records and apply the ACSIncome task."""
    from folktables import ACSDataSource, ACSIncome

    source = ACSDataSource(survey_year="2018", horizon="1-Year", survey="person",
                           root_dir=str(RAW_DIR))
    raw = source.get_data(states=["NY"], download=True)
    X, y, _ = ACSIncome.df_to_numpy(raw)
    df = pd.DataFrame(X, columns=ACSIncome.features)
    df["label"] = y.astype(int)
    df.to_csv(ACS_CACHE, index=False)
    return df


def load_acs() -> Dataset:
    df = pd.read_csv(ACS_CACHE) if ACS_CACHE.exists() else _download_acs()

    X = pd.DataFrame({
        "age": df["AGEP"],
        "hours_per_week": df["WKHP"],
        "education": df["SCHL"],                   # ordinal 1-24, kept numeric
        "class_of_worker": df["COW"].astype(int),
        "marital_status": df["MAR"].astype(int),
        "relationship": df["RELP"].astype(int),
        "occupation": pd.cut(df["OCCP"], bins=OCC_EDGES, labels=False,
                             right=False).fillna(len(OCC_LABELS)).astype(int),
        "born_in_us_state": (df["POBP"] <= 56).astype(int),
        "sex": df["SEX"].astype(int),
        "race": df["RAC1P"].astype(int),
    })
    numeric = ["age", "hours_per_week", "education"]
    categorical = [c for c in X.columns if c not in numeric]

    race = df["RAC1P"].map({1: "White", 2: "Black", 6: "Asian"}).fillna("Other")
    groups = pd.DataFrame({"sex": df["SEX"].map({1: "Male", 2: "Female"}),
                           "race": race})
    names = {"occupation": dict(enumerate(OCC_LABELS + ["Unknown"])),
             "born_in_us_state": {0: "No", 1: "Yes"},
             "sex": {1: "Male", 2: "Female"}}
    return Dataset("acs", X, df["label"].to_numpy(), groups, numeric, categorical, names)


# ------------------------------------------------------------- German Credit

GERMAN_CACHE = DATA_DIR / "german_credit.csv"
GERMAN_COLUMNS = ["checking_status", "duration_months", "credit_history", "purpose",
                  "credit_amount", "savings", "employment_since", "installment_rate",
                  "personal_status_sex", "other_debtors", "residence_since", "property",
                  "age", "other_installment_plans", "housing", "existing_credits", "job",
                  "people_liable", "telephone", "foreign_worker"]
GERMAN_NUMERIC = ["duration_months", "credit_amount", "installment_rate",
                  "residence_since", "age", "existing_credits", "people_liable"]


def _download_german() -> pd.DataFrame:
    from ucimlrepo import fetch_ucirepo

    data = fetch_ucirepo(id=144)
    df = data.data.features.copy()
    df.columns = GERMAN_COLUMNS              # UCI order: Attribute1 ... Attribute20
    df["label"] = (data.data.targets.iloc[:, 0] == 1).astype(int)   # 1 = good credit
    df.to_csv(GERMAN_CACHE, index=False)
    return df


def load_german() -> Dataset:
    df = pd.read_csv(GERMAN_CACHE) if GERMAN_CACHE.exists() else _download_german()

    X = df[GERMAN_COLUMNS].copy()
    categorical = [c for c in GERMAN_COLUMNS if c not in GERMAN_NUMERIC]
    names = {}
    for col in categorical:                  # UCI codes like "A11" -> 0, 1, 2 ...
        codes = pd.Categorical(X[col])
        names[col] = dict(enumerate(codes.categories))
        X[col] = codes.codes.astype(int)

    # A92 and A95 are the female categories of "personal status and sex"
    sex = df["personal_status_sex"].isin(["A92", "A95"]).map({True: "Female", False: "Male"})
    age_group = np.where(df["age"] < 25, "Under 25", "25 and over")
    groups = pd.DataFrame({"sex": sex, "age_group": age_group})
    return Dataset("german", X, df["label"].to_numpy(), groups,
                   GERMAN_NUMERIC, categorical, names)


def load(name: str) -> Dataset:
    return {"acs": load_acs, "german": load_german}[name]()


# ----------------------------------------------------------------- splitting

def acs_test_and_pool(y: np.ndarray):
    """One fixed, stratified test set; everything else is the training pool."""
    idx = np.arange(len(y))
    pool, test = train_test_split(idx, test_size=ACS_TEST_SIZE, stratify=y,
                                  random_state=SPLIT_SEED)
    return np.sort(test), np.sort(pool)


def acs_train_subsample(y: np.ndarray, pool: np.ndarray, n: int, seed: int) -> np.ndarray:
    """Stratified training subsample of size n drawn from the pool."""
    train, _ = train_test_split(pool, train_size=n, stratify=y[pool], random_state=seed)
    return np.sort(train)


def german_split(y: np.ndarray, seed: int):
    idx = np.arange(len(y))
    train, test = train_test_split(idx, test_size=GERMAN_TEST_FRACTION, stratify=y,
                                   random_state=seed)
    return np.sort(train), np.sort(test)


def iter_runs(ds: Dataset, sizes, seeds):
    """Yield (n_train, seed, train_idx, test_idx) for every run of a dataset."""
    if ds.name == "acs":
        test, pool = acs_test_and_pool(ds.y)
        assert len(np.intersect1d(test, pool)) == 0, "test rows leaked into the pool"
        for n in sizes:
            for seed in seeds:
                yield n, seed, acs_train_subsample(ds.y, pool, n, seed), test
    else:
        for seed in seeds:
            train, test = german_split(ds.y, seed)
            yield len(train), seed, train, test

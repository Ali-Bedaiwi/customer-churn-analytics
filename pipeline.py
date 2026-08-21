import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

def make_dataset(n=1500, seed=42):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "tenure_months": rng.integers(1, 73, n),
        "monthly_spend": rng.normal(70, 25, n).clip(10, 180),
        "support_tickets": rng.poisson(1.8, n),
        "contract": rng.choice(["monthly", "annual", "two_year"], n, p=[0.55, 0.3, 0.15]),
    })
    logit = (
        -1.3
        - 0.03 * df["tenure_months"]
        + 0.012 * df["monthly_spend"]
        + 0.28 * df["support_tickets"]
        + 1.0 * (df["contract"] == "monthly")
        - 0.7 * (df["contract"] == "two_year")
    )
    prob = 1 / (1 + np.exp(-logit))
    df["churn"] = rng.binomial(1, prob)
    return df

def build_pipeline():
    numeric = ["tenure_months", "monthly_spend", "support_tickets"]
    categorical = ["contract"]
    prep = ColumnTransformer([
        ("num", StandardScaler(), numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
    ])
    return Pipeline([
        ("prep", prep),
        ("model", LogisticRegression(max_iter=1000)),
    ])

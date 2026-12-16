"""Trains the example app's models and exports them to src/models/.

    pip install -e "../python"   # learnkit-export, from this repository
    python scripts/train_models.py

The data is synthetic and seeded, so the files come out the same every run.
Each file embeds 50 held-out rows with scikit-learn's outputs, which the app
checks with selfTest().
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from learnkit_export import export

OUT = Path(__file__).resolve().parent.parent / "src" / "models"
PLANS = ["free", "pro", "team", "enterprise"]
DEVICES = ["ios", "android", "web"]


def churn_data(n, rng):
    """Subscribers of a made-up app, and whether they churned."""
    plan = rng.choice(PLANS, n, p=[0.45, 0.3, 0.17, 0.08])
    device = rng.choice(DEVICES, n, p=[0.45, 0.4, 0.15])
    tenure = rng.gamma(2.0, 9.0, n).round()
    spend = np.select(
        [plan == "free", plan == "pro", plan == "team"],
        [rng.normal(0, 2, n).clip(0), rng.normal(14, 4, n), rng.normal(45, 12, n)],
        rng.normal(160, 40, n),
    ).round(2)
    tickets = rng.poisson(1.2, n)
    logit = (
        0.6
        - 0.07 * tenure
        + 0.45 * tickets
        + np.select([plan == "free", plan == "enterprise"], [0.9, -1.2], 0.0)
        + np.where(device == "web", 0.5, 0.0)
        + rng.normal(0, 0.6, n)
    )
    X = pd.DataFrame(
        {
            "plan": plan,
            "device": device,
            "tenure_months": tenure,
            "monthly_spend": spend,
            "support_tickets": tickets.astype(float),
        }
    )
    # Some spend is unknown (null in the app).
    X.loc[rng.random(n) < 0.08, "monthly_spend"] = np.nan
    y = np.where(rng.random(n) < 1 / (1 + np.exp(-logit)), "churn", "stay")
    return X, y


def preprocessor():
    return ColumnTransformer(
        [
            ("category", OneHotEncoder(handle_unknown="ignore"), ["plan", "device"]),
            (
                "number",
                make_pipeline(SimpleImputer(strategy="median"), StandardScaler()),
                ["tenure_months", "monthly_spend", "support_tickets"],
            ),
        ]
    )


def transactions(n, rng):
    """Card payments: amount, hour of day and distance from home, with a few
    odd ones mixed in."""
    X = pd.DataFrame(
        {
            "amount": rng.lognormal(3.3, 0.7, n).round(2),
            "hour": rng.normal(14, 4, n).clip(0, 23.9).round(1),
            "km_from_home": rng.exponential(6, n).round(1),
        }
    )
    odd = rng.random(n) < 0.02
    X.loc[odd, "amount"] = rng.lognormal(6.5, 0.5, odd.sum()).round(2)
    X.loc[odd, "hour"] = rng.uniform(1, 5, odd.sum()).round(1)
    X.loc[odd, "km_from_home"] = rng.uniform(200, 2000, odd.sum()).round(1)
    return X


def main():
    rng = np.random.default_rng(7)
    OUT.mkdir(parents=True, exist_ok=True)

    X, y = churn_data(6000, rng)
    X_train, y_train, X_test = X[:5000], y[:5000], X[5000:]
    churn = make_pipeline(
        preprocessor(),
        RandomForestClassifier(n_estimators=100, max_depth=8, min_samples_leaf=5, random_state=0),
    ).fit(X_train, y_train)
    export(churn, OUT / "churn.lk.json", sample=X_test[:50])
    export(preprocessor().fit(X_train), OUT / "churnFeatures.lk.json", sample=X_test[:50])

    T = transactions(5000, rng)
    fraud = IsolationForest(n_estimators=100, random_state=0).fit(T[:4500])
    export(fraud, OUT / "transactions.lk.json", sample=T[4500:4550])

    for f in sorted(OUT.glob("*.lk.json")):
        print(f"{f.name}: {f.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()

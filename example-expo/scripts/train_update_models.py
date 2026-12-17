"""Writes the model versions the Updates tab downloads, and their manifest.

    python scripts/train_update_models.py      # from example-expo/
    cd updates && python3 -m http.server 8090   # serve them to the phone

updates/ (not committed):

- churn-v1.lk.json: version 1, a small scaled logistic regression.
- churn-v2.lk.json: version 2, a random forest of a few megabytes, so that
  downloading, checking and swapping it take long enough to measure.
- churn-v2-tampered.lk.json: version 2 with one split threshold changed.
  The manifest gives the real version 2's SHA-256, so the app refuses it.
- churn-v3.lk.json: version 3, which needs a newer app: its first step is a
  QuantileTransformer, which this runtime doesn't run yet. inspectModelFile
  says so before the app tries to load it.
- manifest.json: each file's name, version, SHA-256 and size.

Every model embeds a parity sample, so the app's selfTest() check runs.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from learnkit_export import export, file_sha256

OUT = Path(__file__).resolve().parent.parent / "updates"
rng = np.random.default_rng(11)
FEATURES = [
    "tenure_months", "monthly_spend", "support_tickets", "logins_per_week", "days_since_login",
    "seats", "discount", "late_payments", "features_used", "nps",
]


def churn(n=30000):
    X = pd.DataFrame({
        "tenure_months": rng.integers(0, 72, n).astype(float),
        "monthly_spend": rng.gamma(3, 20, n),
        "support_tickets": rng.poisson(1.2, n).astype(float),
        "logins_per_week": rng.gamma(2, 3, n),
        "days_since_login": rng.exponential(6, n),
        "seats": rng.integers(1, 50, n).astype(float),
        "discount": rng.uniform(0, 0.4, n),
        "late_payments": rng.poisson(0.3, n).astype(float),
        "features_used": rng.integers(1, 20, n).astype(float),
        "nps": rng.integers(0, 11, n).astype(float),
    })
    score = (
        -0.04 * X.tenure_months + 0.3 * X.support_tickets - 0.15 * X.logins_per_week + 0.08 * X.days_since_login
        + 0.6 * X.late_payments - 0.1 * X.features_used - 0.2 * (X.nps - 5) + rng.normal(0, 1, n)
    )
    return X[FEATURES], np.where(score > 0, "churn", "stay")


def write(name, model, X, version, note):
    path = OUT / name
    export(model, path, sample=X.iloc[:40], metadata={"version": version, "note": note})
    return path


def main():
    OUT.mkdir(exist_ok=True)
    X, y = churn()
    v1 = write("churn-v1.lk.json", make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(X, y), X,
               1, "logistic regression")
    v2 = write("churn-v2.lk.json",
               RandomForestClassifier(n_estimators=120, max_depth=12, random_state=0).fit(X, y), X,
               2, "random forest")

    # Version 2 with one threshold changed: what a corrupted or swapped file looks like.
    doc = json.loads(v2.read_text())
    doc["steps"][0]["trees"][0]["threshold"][0] += 0.5
    tampered = OUT / "churn-v2-tampered.lk.json"
    tampered.write_text(json.dumps(doc, separators=(",", ":")))

    # Version 3 needs a step this runtime doesn't have yet.
    doc = json.loads(v1.read_text())
    doc["metadata"] = {"version": 3, "note": "needs QuantileTransformer"}
    doc["steps"].insert(0, {"type": "QuantileTransformer", "quantiles": [[0.0, 1.0]] * len(FEATURES)})
    v3 = OUT / "churn-v3.lk.json"
    v3.write_text(json.dumps(doc, separators=(",", ":")))

    def entry(label, path, version, sha256=None):
        return {"label": label, "file": path.name, "version": version,
                "sha256": sha256 or file_sha256(path), "bytes": path.stat().st_size}

    manifest = {"models": [
        entry("Version 1", v1, 1),
        entry("Version 2", v2, 2),
        entry("Version 2, tampered", tampered, 2, sha256=file_sha256(v2)),
        entry("Version 3 (needs a newer app)", v3, 3),
    ]}
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    for m in manifest["models"]:
        print(f"{m['file']}: {m['bytes'] / 1e6:.2f} MB, sha256 {m['sha256'][:12]}…")


if __name__ == "__main__":
    main()

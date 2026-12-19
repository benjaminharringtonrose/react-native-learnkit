"""Naive Bayes."""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.naive_bayes import BernoulliNB, CategoricalNB, ComplementNB, GaussianNB, MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import KBinsDiscretizer, OrdinalEncoder

from .data import cancer, churn, counts, iris


def add_fixtures(add):
    """Naive Bayes."""
    # Naive Bayes.
    add("gaussian_nb", GaussianNB(), iris())
    add("gaussian_nb_binary", GaussianNB(var_smoothing=1e-6), cancer())
    add("multinomial_nb", MultinomialNB(alpha=0.5), counts())
    add("bernoulli_nb", BernoulliNB(binarize=1.5), counts())
    add("complement_nb", ComplementNB(), counts())
    # CategoricalNB on category codes, alone and after encoders.
    rng = np.random.default_rng(14)
    codes = pd.DataFrame(rng.integers(0, 5, size=(300, 4)), columns=["a", "b", "c", "d"])
    labels = np.where(codes["a"] + codes["b"] > 4, "high", np.where(codes["c"] == 4, "odd", "low"))
    add("categorical_nb", CategoricalNB(alpha=0.5), (codes, labels))
    add("categorical_nb_min_categories", CategoricalNB(min_categories=[5, 7, 5, 6], fit_prior=False),
        (codes.clip(upper=3), labels), extra=lambda X: codes.iloc[:6])
    add("categorical_nb_churn",
        make_pipeline(
            ColumnTransformer(
                [
                    ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"), OrdinalEncoder()),
                     ["plan", "region", "device"]),
                    ("num", make_pipeline(SimpleImputer(), KBinsDiscretizer(n_bins=4, encode="ordinal")),
                     ["age", "spend", "visits"]),
                ]
            ),
            CategoricalNB(),
        ),
        churn())

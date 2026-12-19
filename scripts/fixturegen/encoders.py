"""Encoders, DictVectorizer, TargetEncoder and ColumnTransformer pipelines."""

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.compose import ColumnTransformer, make_column_transformer
from sklearn.feature_extraction import DictVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.naive_bayes import BernoulliNB
from sklearn.pipeline import make_pipeline, make_union
from sklearn.preprocessing import (
    MinMaxScaler, OneHotEncoder, OrdinalEncoder, RobustScaler, StandardScaler, TargetEncoder,
)

from .data import (
    churn, churn_clean, churn_columns, churn_regression, churn_three, diabetes, dicts, numpy_regression, unseen,
    tagged_dicts, unseen_dicts, unseen_tags,
)


def add_fixtures(add):
    """Encoders, DictVectorizer, TargetEncoder and ColumnTransformer pipelines."""
    # DictVectorizer: dict rows, keys a row may leave out.
    add("dict_vectorizer", DictVectorizer(sparse=False), dicts(),
        extra=lambda X: np.concatenate([unseen_dicts(X), np.array([{"age": None, "city": "rome"}, {"spend": -1e300}],
                                                                 dtype=object)]))
    # 0.22: a key holding lists of strings, each counted.
    add("dict_vectorizer_lists", DictVectorizer(sparse=False), tagged_dicts(), extra=unseen_tags)
    add("dict_vectorizer_lists_logistic", make_pipeline(DictVectorizer(), StandardScaler(with_mean=False),
                                                        LogisticRegression(max_iter=2000)), tagged_dicts(seed=25),
        extra=unseen_tags)
    add("dict_vectorizer_unsorted", DictVectorizer(separator=":", sort=False), dicts(seed=22), extra=unseen_dicts)
    add("dict_vectorizer_logistic", make_pipeline(DictVectorizer(), StandardScaler(with_mean=False),
                                                  LogisticRegression(max_iter=2000)), dicts(), extra=unseen_dicts)
    add("dict_vectorizer_forest", make_pipeline(DictVectorizer(), RandomForestClassifier(n_estimators=10, max_depth=5,
                                                                                         random_state=0)),
        dicts(seed=23), extra=unseen_dicts)
    # Branches that each read some of the columns: a column one leaves unused
    # takes the kind the other reads it as.
    add("feature_union_columns",
        make_pipeline(make_union(make_column_transformer((StandardScaler(), ["age", "spend"]),
                                                         (OneHotEncoder(handle_unknown="ignore"), ["plan", "device"])),
                                 make_column_transformer((MinMaxScaler(), ["age", "visits"]))),
                      LogisticRegression(max_iter=3000)), churn_clean())
    # ColumnTransformer with transformer_weights (schema_version 4).
    add("column_transformer_weights",
        make_pipeline(ColumnTransformer([("a", StandardScaler(), slice(0, 5)), ("b", "passthrough", slice(5, 8))],
                                        transformer_weights={"a": 3.0, "b": -0.25}), Ridge()), diabetes())
    # Encoders.
    def categories(X):
        return X[["plan", "region", "tier"]]

    def unseen_category_columns(X):
        return categories(unseen(X))

    add(
        "one_hot_encoder",
        OneHotEncoder(handle_unknown="ignore"),
        (categories(churn()[0]), None),
        extra=unseen_category_columns,
    )
    add(
        "one_hot_encoder_drop_first",
        OneHotEncoder(drop="first", handle_unknown="ignore"),
        (categories(churn()[0]), None),
        extra=unseen_category_columns,
    )
    add("one_hot_encoder_drop_if_binary", OneHotEncoder(drop="if_binary"), (churn()[0][["device", "tier"]], None))
    add(
        "one_hot_encoder_infrequent",
        OneHotEncoder(min_frequency=30, handle_unknown="infrequent_if_exist"),
        (categories(churn()[0]), None),
        extra=unseen_category_columns,
    )
    add("one_hot_encoder_strict", OneHotEncoder(), (categories(churn()[0]), None))
    add(
        "ordinal_encoder",
        OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1, encoded_missing_value=-2),
        (categories(churn()[0]), None),
        extra=unseen_category_columns,
    )
    add(
        "ordinal_encoder_infrequent",
        OrdinalEncoder(max_categories=3, handle_unknown="use_encoded_value", unknown_value=np.nan),
        (categories(churn()[0]), None),
        extra=unseen_category_columns,
    )
    add(
        "simple_imputer_strings",
        SimpleImputer(strategy="most_frequent"),
        (churn()[0][["plan", "region"]], None),
        extra=lambda X: unseen(churn()[0])[["plan", "region"]],
    )

    # ColumnTransformer pipelines.
    add("column_transformer_logistic", make_pipeline(churn_columns(), LogisticRegression(max_iter=1000)), churn(),
        extra=unseen)
    add(
        "column_transformer_multiclass",
        make_pipeline(churn_columns(MinMaxScaler()), LogisticRegression(max_iter=1000)),
        churn_three(),
        extra=unseen,
    )
    add(
        "column_transformer_ridge",
        make_pipeline(churn_columns(RobustScaler()), Ridge()),
        churn_regression(),
        extra=unseen,
    )
    add(
        "column_transformer_ordinal_forest",
        make_pipeline(
            ColumnTransformer(
                [("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), ["plan", "region", "device"])],
                remainder="passthrough",
            ),
            RandomForestClassifier(n_estimators=10, max_depth=6, random_state=0),
        ),
        churn(),
        extra=unseen,
    )
    add(
        "column_transformer_transform",
        ColumnTransformer(
            [
                ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["region"]),
                ("keep", "passthrough", ["age", "visits"]),
            ],
            remainder="drop",
        ),
        (churn()[0], None),
        extra=unseen,
    )
    # A numeric missing_values never matches a string column's values (the
    # runtime holds them as ids: 0, 1, ... and -1 for unseen strings).
    for mv in (-1, 1):
        add(
            f"imputer_numeric_missing_strings_{'m' if mv < 0 else ''}{abs(mv)}",
            make_pipeline(
                make_column_transformer(
                    (make_pipeline(SimpleImputer(missing_values=mv, strategy="most_frequent"),
                                   OneHotEncoder(handle_unknown="ignore")),
                     ["device", "tier"])
                ),
                LogisticRegression(max_iter=1000),
            ),
            churn(),
            extra=lambda X: X.iloc[:6].assign(device=["tablet", "ios", "watch", "web", "android", "tv"]),
        )
    add(
        "column_transformer_bernoulli_nb",
        make_pipeline(
            make_column_transformer(
                (make_pipeline(SimpleImputer(strategy="most_frequent"), OneHotEncoder(handle_unknown="ignore")),
                 ["plan", "region", "device", "tier"])
            ),
            BernoulliNB(),
        ),
        churn(),
        extra=unseen,
    )

    add(
        "column_transformer_numpy_drop",
        make_pipeline(
            ColumnTransformer([("scale", StandardScaler(), [0, 3]), ("keep", "passthrough", [4])]),
            Ridge(),
        ),
        numpy_regression(),
    )
    # TargetEncoder: binary, multiclass and continuous targets.
    cats = ["plan", "region", "device"]
    add(
        "target_encoder_binary",
        make_pipeline(
            ColumnTransformer([("te", TargetEncoder(random_state=0), cats), ("num", SimpleImputer(), ["age", "spend", "visits"])]),
            LogisticRegression(max_iter=1000),
        ),
        churn(),
        extra=unseen,
    )
    add(
        "target_encoder_multiclass",
        make_pipeline(
            ColumnTransformer([("te", TargetEncoder(random_state=0), cats), ("num", make_pipeline(SimpleImputer(), StandardScaler()), ["age", "spend"])]),
            LogisticRegression(max_iter=1000),
        ),
        churn_three(),
        extra=unseen,
    )
    add(
        "target_encoder_continuous",
        make_pipeline(
            ColumnTransformer([("te", TargetEncoder(target_type="continuous", random_state=0), cats + ["tier"])]),
            Ridge(),
        ),
        churn_regression(),
        extra=unseen,
    )

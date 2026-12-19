"""Decision trees, forests, gradient boosting, isolation forests and native categorical splits."""

import numpy as np
from sklearn.ensemble import (
    RandomTreesEmbedding, ExtraTreesClassifier, ExtraTreesRegressor, GradientBoostingClassifier,
    GradientBoostingRegressor, HistGradientBoostingClassifier, HistGradientBoostingRegressor, IsolationForest,
    RandomForestClassifier, RandomForestRegressor,
)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.naive_bayes import BernoulliNB, GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import ExtraTreeClassifier, ExtraTreeRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from .data import (
    cancer, churn_categorical, churn_regression, diabetes, diabetes_missing, has_param, iris, iris_named,
    unseen, with_missing, with_nan,
)


def add_fixtures(add):
    """Decision trees, forests, gradient boosting, isolation forests and native categorical splits."""
    # Decision trees, random forests and extra trees.
    add("decision_tree_classifier", DecisionTreeClassifier(max_depth=5, random_state=0), iris(), extra=with_nan)
    add("decision_tree_regressor", DecisionTreeRegressor(max_depth=6, random_state=0), diabetes(), extra=with_nan)
    add("decision_tree_missing", DecisionTreeClassifier(max_depth=6, random_state=0), with_missing())
    add(
        "random_forest_classifier",
        RandomForestClassifier(n_estimators=10, max_depth=6, random_state=0),
        cancer(),
        extra=with_nan,
    )
    add(
        "random_forest_string_labels",
        RandomForestClassifier(n_estimators=5, max_depth=4, random_state=0),
        iris_named(),
    )
    add(
        "random_forest_regressor",
        RandomForestRegressor(n_estimators=10, max_depth=6, random_state=0),
        diabetes(),
        extra=with_nan,
    )
    add(
        "random_forest_missing",
        RandomForestRegressor(n_estimators=5, max_depth=5, random_state=0),
        diabetes_missing(),
    )
    add("extra_trees_classifier", ExtraTreesClassifier(n_estimators=10, max_depth=6, random_state=0), iris())
    add("extra_trees_regressor", ExtraTreesRegressor(n_estimators=10, max_depth=6, random_state=0), diabetes())

    # Gradient boosting.
    add("gradient_boosting_binary", GradientBoostingClassifier(n_estimators=20, random_state=0), cancer())
    add("gradient_boosting_multiclass", GradientBoostingClassifier(n_estimators=20, random_state=0), iris_named())
    add(
        "gradient_boosting_exponential",
        GradientBoostingClassifier(loss="exponential", n_estimators=20, random_state=0),
        cancer(),
    )
    add("gradient_boosting_regressor", GradientBoostingRegressor(n_estimators=30, random_state=0), diabetes())
    add(
        "gradient_boosting_huber_zero_init",
        GradientBoostingRegressor(loss="huber", init="zero", n_estimators=30, subsample=0.8, random_state=0),
        diabetes(),
    )
    # 0.22: an estimator as init, through the loss's link.
    add("gradient_boosting_init_ridge",
        GradientBoostingRegressor(init=Ridge(alpha=0.5), n_estimators=20, random_state=0), diabetes())
    add("gradient_boosting_init_tree_absolute",
        GradientBoostingRegressor(loss="absolute_error", init=DecisionTreeRegressor(max_depth=3, random_state=0),
                                  n_estimators=20, random_state=0), diabetes())
    add("gradient_boosting_init_logistic",
        GradientBoostingClassifier(init=LogisticRegression(max_iter=2000), n_estimators=20, random_state=0),
        cancer())
    add("gradient_boosting_init_nb_exponential",
        GradientBoostingClassifier(loss="exponential", init=GaussianNB(), n_estimators=20, random_state=0), cancer())
    add("gradient_boosting_init_multiclass_forest",
        GradientBoostingClassifier(init=RandomForestClassifier(n_estimators=5, max_depth=3, random_state=0),
                                   n_estimators=15, random_state=0), iris_named())
    # 0.22: a Pipeline as init (its transformers on scikit-learn's float32 rows).
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import PolynomialFeatures
    add("gradient_boosting_init_pipeline_ridge",
        GradientBoostingRegressor(init=make_pipeline(StandardScaler(), Ridge(alpha=0.5)), n_estimators=20,
                                  random_state=0), diabetes())
    add("gradient_boosting_init_pipeline_logistic",
        GradientBoostingClassifier(init=make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
                                   n_estimators=20, random_state=0), cancer())
    add("gradient_boosting_init_pipeline_pca_multiclass",
        GradientBoostingClassifier(init=make_pipeline(StandardScaler(), PCA(n_components=2), LogisticRegression()),
                                   n_estimators=15, random_state=0), iris_named())
    add("gradient_boosting_init_pipeline_poly_huber",
        GradientBoostingRegressor(loss="huber", init=make_pipeline(PolynomialFeatures(2), StandardScaler(), Ridge()),
                                  n_estimators=20, random_state=0), diabetes())

    # Histogram gradient boosting.
    add("hist_gradient_boosting_binary", HistGradientBoostingClassifier(max_iter=20, random_state=0), with_missing())
    add(
        "hist_gradient_boosting_multiclass",
        HistGradientBoostingClassifier(max_iter=20, random_state=0),
        iris_named(),
        extra=with_nan,
    )
    add("hist_gradient_boosting_regressor", HistGradientBoostingRegressor(max_iter=30, random_state=0), diabetes_missing())
    add(
        "hist_gradient_boosting_poisson",
        HistGradientBoostingRegressor(loss="poisson", max_iter=30, random_state=0),
        diabetes(),
        extra=with_nan,
    )

    # IsolationForest.
    add("isolation_forest", IsolationForest(n_estimators=20, random_state=0), cancer(), extra=with_nan)
    add(
        "isolation_forest_subsampled",
        IsolationForest(n_estimators=20, max_features=0.5, contamination=0.1, random_state=0),
        diabetes(),
    )
    # Native categorical splits.
    add(
        "hist_gradient_boosting_categorical",
        HistGradientBoostingClassifier(max_iter=20, categorical_features="from_dtype", random_state=0),
        churn_categorical(),
        extra=lambda X: unseen(X).astype({"plan": object, "region": object}),
    )
    add(
        "hist_gradient_boosting_categorical_codes",
        HistGradientBoostingRegressor(max_iter=20, categorical_features=[3], random_state=0),
        (churn_regression()[0][["age", "spend", "visits", "tier"]].to_numpy(), churn_regression()[1].to_numpy()),
        extra=lambda X: np.array([[30.0, 10.0, 2.0, 4.0], [50.0, np.nan, 1.0, np.nan], [40.0, 5.0, 3.0, 9.0]]),
    )
    if has_param(DecisionTreeClassifier, "categorical_features"):
        add(
            "decision_tree_categorical",
            DecisionTreeClassifier(max_depth=6, categorical_features="from_dtype", random_state=0),
            churn_categorical(),
            extra=lambda X: unseen(X).astype({"plan": object, "region": object}),
        )
        add(
            "random_forest_categorical",
            RandomForestRegressor(n_estimators=5, max_depth=5, categorical_features=["plan", "region", "device"], random_state=0),
            (churn_categorical()[0], churn_regression()[1]),
        )
    # RandomTreesEmbedding: leaves one-hot encoded, alone (transform), dense
    # into a linear model, sparse into naive Bayes.
    add("random_trees_embedding", RandomTreesEmbedding(n_estimators=10, max_depth=3, random_state=0), iris())
    add("random_trees_embedding_scaled",
        make_pipeline(StandardScaler(), RandomTreesEmbedding(n_estimators=6, max_depth=5, random_state=2)), diabetes())
    add("random_trees_embedding_logistic",
        make_pipeline(RandomTreesEmbedding(n_estimators=20, sparse_output=False, random_state=0),
                      LogisticRegression(max_iter=2000)), cancer())
    add("random_trees_embedding_nb",
        make_pipeline(RandomTreesEmbedding(n_estimators=15, max_depth=4, random_state=1), BernoulliNB()), iris_named())
    # Single extremely randomized trees.
    add("extra_tree_classifier", ExtraTreeClassifier(max_depth=6, random_state=0), iris())
    add("extra_tree_regressor", ExtraTreeRegressor(max_depth=8, random_state=0), diabetes())

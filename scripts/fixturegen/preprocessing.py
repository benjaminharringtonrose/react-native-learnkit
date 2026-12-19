"""Scalers, imputers, quantile and spline transformers, FunctionTransformer, FeatureUnion,
binarizing, discretizing, polynomial and power transforms, feature selectors, and whole pipelines with
missing values."""

import warnings

import numpy as np
from scipy import special
from sklearn.ensemble import (
    ExtraTreesRegressor, GradientBoostingClassifier, HistGradientBoostingClassifier, IsolationForest,
    RandomForestClassifier,
)
from sklearn.compose import ColumnTransformer, make_column_transformer
from sklearn.decomposition import PCA
from sklearn.impute import IterativeImputer, KNNImputer, MissingIndicator, SimpleImputer
from sklearn.feature_selection import (
    RFE, RFECV, GenericUnivariateSelect, SelectFromModel, SelectKBest, SelectPercentile,
    SequentialFeatureSelector, VarianceThreshold,
)
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.naive_bayes import BernoulliNB
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import FeatureUnion, make_pipeline, make_union
from sklearn.preprocessing import (
    FunctionTransformer, QuantileTransformer, SplineTransformer, Binarizer, KBinsDiscretizer, Normalizer,
    MaxAbsScaler, MinMaxScaler, OneHotEncoder, OrdinalEncoder, PolynomialFeatures, PowerTransformer,
    RobustScaler, StandardScaler,
)
from sklearn.svm import LinearSVC

from .data import (
    cancer, churn, churn_strings, counts, diabetes, has_param, iris, repeated_values, with_empty_column, with_missing,
    with_sentinel,
)


def add_fixtures(add):
    """Scalers, imputers, quantile and spline transformers, FunctionTransformer, FeatureUnion,"""
    # Scalers alone (transform) and in front of an estimator.
    add("standard_scaler", StandardScaler(), diabetes())
    add("standard_scaler_no_mean", StandardScaler(with_mean=False), diabetes())
    add("min_max_scaler", MinMaxScaler(), iris())
    add(
        "min_max_scaler_clip",
        MinMaxScaler(feature_range=(-1, 1), clip=True),
        iris(),
        extra=lambda X: X.iloc[:5] * 3 - 2,
    )
    add("max_abs_scaler", MaxAbsScaler(), diabetes())
    if has_param(MaxAbsScaler, "clip"):
        add("max_abs_scaler_clip", MaxAbsScaler(clip=True), diabetes(), extra=lambda X: X.iloc[:5] * 4)
    add("robust_scaler", RobustScaler(quantile_range=(10, 90)), diabetes())
    add("robust_scaler_no_centering", RobustScaler(with_centering=False), diabetes())

    # SimpleImputer.
    add("simple_imputer_mean_indicator", SimpleImputer(strategy="mean", add_indicator=True), with_missing())
    add("simple_imputer_median", SimpleImputer(strategy="median"), with_missing())
    add("simple_imputer_most_frequent", SimpleImputer(strategy="most_frequent"), with_missing())
    add("simple_imputer_constant", SimpleImputer(strategy="constant", fill_value=-7.5), with_missing())

    # RFE and RFECV as the last step: their estimator_ on the columns kept.
    add("rfe_final", RFE(Ridge(), n_features_to_select=4), diabetes())
    add("rfecv_final_pipeline", make_pipeline(StandardScaler(), RFECV(LogisticRegression(max_iter=2000), cv=3)),
        cancer())

    # QuantileTransformer, both distributions; rows past the quantiles clip.
    def wide(X):
        return X * 3 - X.mean()
    add("quantile_uniform", QuantileTransformer(n_quantiles=100), diabetes(), extra=wide)
    add("quantile_normal", QuantileTransformer(output_distribution="normal"), cancer(), extra=wide)
    add("quantile_repeats", QuantileTransformer(n_quantiles=50), repeated_values(), extra=wide)
    add("quantile_missing", make_pipeline(QuantileTransformer(output_distribution="normal", n_quantiles=200),
                                          SimpleImputer(), LogisticRegression(max_iter=2000)), with_missing())
    add("quantile_logistic", make_pipeline(QuantileTransformer(), LogisticRegression(max_iter=2000)), cancer())

    # SplineTransformer: every extrapolation; rows past the knots.
    for ex in ("constant", "linear", "continue", "periodic"):
        add(f"spline_{ex}", SplineTransformer(n_knots=5, degree=3, extrapolation=ex), diabetes(), extra=wide)
    add("spline_error", SplineTransformer(), diabetes())
    add("spline_degree1_linear", SplineTransformer(n_knots=4, degree=1, extrapolation="linear", include_bias=False),
        diabetes(), extra=wide)
    add("spline_quantile_knots",
        make_pipeline(SplineTransformer(n_knots=6, degree=2, knots="quantile"), Ridge()), diabetes(), extra=wide)
    add("spline_periodic_degree0", SplineTransformer(n_knots=7, degree=0, extrapolation="periodic"), diabetes(),
        extra=wide)
    if has_param(SplineTransformer, "handle_missing"):
        add("spline_missing", make_pipeline(SplineTransformer(handle_missing="zeros"), LogisticRegression(max_iter=3000)),
            with_missing())

    # FunctionTransformer with numpy functions (each way, for inverse_transform).
    add("function_log1p", FunctionTransformer(np.log1p, inverse_func=np.expm1), cancer())
    add("function_sqrt_missing", FunctionTransformer(np.sqrt), with_missing())
    # 0.22: the rest of numpy's real unary functions, and scipy's expit and
    # logit, each on data in its domain.
    add("function_arcsin", make_pipeline(MinMaxScaler((-1, 1)), FunctionTransformer(np.arcsin, inverse_func=np.sin),
                                         FunctionTransformer(np.arccos)), diabetes())
    add("function_logit_expit", make_pipeline(MinMaxScaler((0.05, 0.95)),
                                              FunctionTransformer(special.logit, inverse_func=special.expit)), cancer())
    add("function_arccosh_arctanh", make_pipeline(
        make_column_transformer((make_pipeline(MinMaxScaler((1, 5)), FunctionTransformer(np.arccosh, np.cosh)),
                                 [0, 1]),
                                (make_pipeline(MinMaxScaler((-0.9, 0.9)), FunctionTransformer(np.arctanh, np.tanh)),
                                 [2, 3])), StandardScaler()), iris())
    add("function_reciprocal_degrees", make_pipeline(
        FunctionTransformer(np.reciprocal, inverse_func=np.reciprocal), FunctionTransformer(np.degrees, np.radians),
        FunctionTransformer(np.fabs, inverse_func=np.positive), FunctionTransformer(np.rad2deg, np.deg2rad)), iris())
    add("function_exact", make_pipeline(FunctionTransformer(np.rint), FunctionTransformer(np.square, inverse_func=np.sqrt)),
        diabetes())
    # No func, but an inverse: transform passes the values on, inverse_transform doesn't.
    add("function_inverse_only", make_pipeline(FunctionTransformer(None, inverse_func=np.exp), StandardScaler()),
        diabetes())
    add("function_log_logistic", make_pipeline(FunctionTransformer(np.log1p), StandardScaler(), LogisticRegression()),
        cancer())
    add("function_in_columns",
        make_pipeline(make_column_transformer((FunctionTransformer(np.tanh), slice(0, 4)), remainder="passthrough"),
                      Ridge()), diabetes())

    # FeatureUnion: every branch on every column, side by side, with weights.
    add("feature_union", make_union(StandardScaler(), MinMaxScaler()), diabetes())
    add("feature_union_weights",
        make_pipeline(FeatureUnion([("std", StandardScaler()), ("raw", "passthrough"), ("gone", "drop"),
                                    ("pca", PCA(n_components=3))],
                                   transformer_weights={"std": 2.5, "pca": 0.3}), Ridge()), diabetes())
    add("feature_union_missing",
        make_pipeline(make_union(SimpleImputer(), MissingIndicator()), LogisticRegression(max_iter=2000)),
        with_missing())
    add("feature_union_categories",
        make_pipeline(FeatureUnion([("onehot", OneHotEncoder(handle_unknown="ignore")),
                                    ("ordinal", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1,
                                                               encoded_missing_value=-2))],
                                   transformer_weights={"ordinal": 0.5}),
                      LogisticRegression(max_iter=2000)), churn_strings())
    # KNNImputer: the k nearest stored rows by nan_euclidean distance.
    add("knn_imputer", KNNImputer(), with_missing())
    add("knn_imputer_distance", KNNImputer(n_neighbors=3, weights="distance"), with_missing(seed=4))
    add("knn_imputer_indicator", make_pipeline(KNNImputer(n_neighbors=7, add_indicator=True), StandardScaler(),
                                               LogisticRegression(max_iter=2000)), with_missing(seed=5))
    add("knn_imputer_empty", KNNImputer(keep_empty_features=True), with_empty_column())
    add("knn_imputer_drops_empty", KNNImputer(n_neighbors=2), with_empty_column())
    add("knn_imputer_sentinel", KNNImputer(missing_values=-1.0, n_neighbors=4), with_sentinel())
    add("knn_imputer_sparse_rows", KNNImputer(n_neighbors=10), with_missing(rate=0.6))
    # More neighbours than stored rows: every donor, as scikit-learn takes.
    add("knn_imputer_every_donor", KNNImputer(n_neighbors=1000), with_missing(seed=6))

    # IterativeImputer: each feature's estimator in order, every round.
    add("iterative_imputer", IterativeImputer(max_iter=5, random_state=0), with_missing())
    # No rounds: the initial imputation alone.
    add("iterative_imputer_no_rounds", IterativeImputer(max_iter=0), with_missing(seed=7))
    add("iterative_imputer_options",
        IterativeImputer(max_iter=4, n_nearest_features=5, imputation_order="random", initial_strategy="median",
                         min_value=-1.0, max_value=40.0, add_indicator=True, random_state=2), with_missing(seed=7))
    add("iterative_imputer_forest",
        make_pipeline(IterativeImputer(estimator=ExtraTreesRegressor(n_estimators=4, max_depth=4, random_state=0),
                                       max_iter=2, random_state=0), LogisticRegression(max_iter=3000)),
        with_missing(seed=8))
    add("iterative_imputer_empty", IterativeImputer(max_iter=3, keep_empty_features=True, random_state=1),
        with_empty_column())
    add("iterative_imputer_drops_empty", IterativeImputer(max_iter=3, imputation_order="descending", random_state=1),
        with_empty_column())
    add("iterative_imputer_knn", IterativeImputer(estimator=KNeighborsRegressor(n_neighbors=4), max_iter=2,
                                                  skip_complete=True, random_state=0), with_missing(seed=9))

    # MissingIndicator alone: a 0/1 column per column it flags.
    add("missing_indicator", MissingIndicator(), with_missing())
    add("missing_indicator_all", MissingIndicator(features="all"), with_missing())
    add("missing_indicator_sentinel", MissingIndicator(missing_values=-1.0, error_on_new=False), with_sentinel())
    add("missing_indicator_columns",
        make_pipeline(make_column_transformer((SimpleImputer(), slice(0, 6)), (MissingIndicator(), slice(0, 6))),
                      LogisticRegression(max_iter=1000)), with_missing())
    # 0.22: on string columns, NaN or a string as the missing value.
    add("missing_indicator_strings", make_column_transformer(
        (MissingIndicator(features="all"), ["plan", "region", "device"]),
        (OneHotEncoder(handle_unknown="ignore"), ["plan", "region", "device"])), churn())
    add("missing_indicator_string_sentinel", make_column_transformer(
        (MissingIndicator(missing_values="web", features="all"), ["device"]),
        (MissingIndicator(missing_values="apac"), ["region"])), churn())
    add("simple_imputer_drops_empty", SimpleImputer(strategy="mean", add_indicator=True), with_empty_column())
    add("simple_imputer_keeps_empty", SimpleImputer(strategy="mean", keep_empty_features=True), with_empty_column())
    add("simple_imputer_sentinel", SimpleImputer(missing_values=-1.0, strategy="median"), with_sentinel())
    # Binarizer and Normalizer. Zero rows show the zero-norm rule.
    zeros = lambda X: X.iloc[:3] * 0
    add("binarizer", Binarizer(threshold=0.01), diabetes(), extra=zeros)
    add("binarizer_bernoulli_nb", make_pipeline(Binarizer(threshold=1.0), BernoulliNB()), counts())
    add("normalizer_l2", Normalizer(), cancer(), extra=zeros)
    add("normalizer_l1", Normalizer(norm="l1"), diabetes(), extra=zeros)
    add("normalizer_max", Normalizer(norm="max"), diabetes(), extra=zeros)
    add("normalizer_logistic", make_pipeline(Normalizer(), LogisticRegression(max_iter=1000)), iris())

    # KBinsDiscretizer. Extra rows fall outside the fitted range.
    beyond = lambda X: X.iloc[:4] * 5
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # quantile_method's default changed in 1.7
        add("kbins_ordinal_quantile", KBinsDiscretizer(n_bins=5, encode="ordinal", strategy="quantile"), diabetes(), extra=beyond)
        add("kbins_onehot_dense_uniform", KBinsDiscretizer(n_bins=4, encode="onehot-dense", strategy="uniform"), iris(), extra=beyond)
        add(
            "kbins_onehot_kmeans_logistic",
            make_pipeline(KBinsDiscretizer(n_bins=6, strategy="kmeans", random_state=0), LogisticRegression(max_iter=1000)),
            cancer(),
        )
        add(
            "kbins_float32",
            KBinsDiscretizer(n_bins=7, encode="ordinal", strategy="uniform", dtype=np.float32),
            diabetes(),
            extra=beyond,
        )

    # PolynomialFeatures.
    add("polynomial_degree_2", PolynomialFeatures(degree=2), diabetes())
    add(
        "polynomial_interactions_logistic",
        make_pipeline(PolynomialFeatures(degree=3, interaction_only=True, include_bias=False), StandardScaler(), LogisticRegression(max_iter=2000)),
        iris(),
    )
    add("polynomial_min_degree", PolynomialFeatures(degree=(2, 3)), iris())
    add("polynomial_min_degree_no_bias", make_pipeline(PolynomialFeatures(degree=(2, 3), include_bias=False), Ridge()), diabetes())

    # PowerTransformer (within the parity tolerance: libm differs).
    add("power_yeo_johnson", PowerTransformer(), with_missing())
    add("power_yeo_johnson_raw", PowerTransformer(standardize=False), diabetes(), extra=lambda X: X.iloc[:4] * -20)
    add("power_box_cox_logistic", make_pipeline(PowerTransformer(method="box-cox"), LogisticRegression(max_iter=1000)), iris())
    # On their own, for inverse_transform (scipy's inv_boxcox).
    add("power_box_cox", PowerTransformer(method="box-cox"), iris())
    add("power_box_cox_raw", PowerTransformer(method="box-cox", standardize=False), iris())
    # Feature selectors: the columns they keep. A leading selector's dropped
    # columns are left out of the file.
    add("variance_threshold", VarianceThreshold(threshold=0.5), with_missing())
    # Without missing values, so scikit-learn's inverse_transform (which
    # refuses NaN) runs: the dropped columns come back as zeros there.
    add("variance_threshold_scaler", make_pipeline(VarianceThreshold(threshold=0.5), StandardScaler()), cancer())
    add("select_k_best_logistic", make_pipeline(SelectKBest(k=6), StandardScaler(), LogisticRegression()), cancer())
    add(
        "select_from_model",
        make_pipeline(
            StandardScaler(),
            SelectFromModel(LinearSVC(penalty="l1", dual=False, C=0.05, random_state=0)),
            LogisticRegression(),
        ),
        cancer(),
    )
    add(
        "select_from_model_allows_nan",
        make_pipeline(
            SelectFromModel(RandomForestClassifier(n_estimators=10, random_state=0), max_features=3, threshold=-np.inf),
            HistGradientBoostingClassifier(max_iter=10, random_state=0),
        ),
        with_missing(),
    )
    add("rfe", make_pipeline(StandardScaler(), RFE(LinearSVC(random_state=0), n_features_to_select=5), Ridge()), diabetes())
    add(
        "sequential_feature_selector",
        make_pipeline(SequentialFeatureSelector(LinearRegression(), n_features_to_select=3, cv=2), LinearRegression()),
        diabetes(),
    )
    add(
        "select_percentile_in_column_transformer",
        make_pipeline(
            ColumnTransformer(
                [
                    ("num", make_pipeline(StandardScaler(), SelectPercentile(percentile=50)), [0, 1, 2, 3, 4, 5]),
                    ("rest", GenericUnivariateSelect(mode="k_best", param=2), [6, 7, 8, 9]),
                ]
            ),
            Ridge(),
        ),
        diabetes(),
    )
    # Whole pipelines with missing values.
    add(
        "pipeline_impute_scale_logistic",
        make_pipeline(SimpleImputer(add_indicator=True), StandardScaler(), LogisticRegression(max_iter=1000)),
        with_missing(),
    )
    add(
        "pipeline_impute_gradient_boosting",
        make_pipeline(SimpleImputer(strategy="median"), GradientBoostingClassifier(n_estimators=10, random_state=0)),
        with_missing(),
    )
    add(
        "pipeline_scale_isolation_forest",
        make_pipeline(StandardScaler(), IsolationForest(n_estimators=10, random_state=0)),
        diabetes(),
    )
    add(
        "pipeline_nested",
        make_pipeline(make_pipeline(SimpleImputer(strategy="median"), RobustScaler()), Ridge()),
        (with_missing()[0], with_missing()[1].astype(float)),
    )

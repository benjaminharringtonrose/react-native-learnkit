"""XGBoost and LightGBM, from the libraries' own models."""

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
try:
    import xgboost
except Exception:  # ImportError, or XGBoostError without OpenMP
    xgboost = None
try:
    import lightgbm
except Exception:  # ImportError, or OSError without OpenMP
    lightgbm = None

from .data import (
    cancer, churn, churn_columns, churn_regression, diabetes, iris, missing_categories, multilabel,
    pandas_categories, query_sizes, ranking, survival, two_targets, unseen, unseen_categories, with_missing, with_nan,
    missing_as,
)


def add_fixtures(add):
    """XGBoost and LightGBM, from the libraries' own models."""
    # XGBoost and LightGBM, from the library's own model: exact, XGBoost in
    # float32 as it computes.
    def after_numbers(estimator, remainder):
        """0.22: pandas categories after other steps. A pandas-output
        ColumnTransformer scales the numbers and passes the category columns
        through (by name, or as its remainder), keeping their dtype; the
        booster's category coding goes right before it."""
        numbers = make_pipeline(SimpleImputer(), StandardScaler())
        branches = [("num", numbers, ["age", "spend", "visits"])]
        if not remainder:
            branches.append(("cat", "passthrough", ["plan", "region", "device", "tier"]))
        columns = ColumnTransformer(branches, remainder="passthrough" if remainder else "drop")
        return make_pipeline(columns.set_output(transform="pandas"), estimator)

    def ordinal_churn(estimator):
        return make_pipeline(
            ColumnTransformer(
                [("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
                  ["plan", "region", "device", "tier"])],
                remainder="passthrough",
            ),
            estimator,
        )

    if xgboost is not None:
        xgb = dict(n_estimators=40, max_depth=4, random_state=0)
        add("xgb_classifier_binary", xgboost.XGBClassifier(**xgb), cancer(), extra=with_nan, native="json")
        add("xgb_classifier_multiclass", xgboost.XGBClassifier(**xgb), iris(), native="ubj")
        add("xgb_classifier_missing", xgboost.XGBClassifier(**xgb), with_missing())
        # 0.22: missing= other than NaN (NaN is missing as well), and missing=0.
        add("xgb_classifier_missing_sentinel", xgboost.XGBClassifier(missing=-999.0, **xgb), missing_as(-999.0),
            extra=with_nan)
        add("xgb_regressor_missing_zero", xgboost.XGBRegressor(missing=0.0, **xgb),
            missing_as(0.0), extra=with_nan)
        add("xgb_regressor", xgboost.XGBRegressor(**xgb), diabetes(), extra=with_nan, native="ubj")
        # 0.22: the other objectives through the wrapper, and gblinear.
        add("xgb_classifier_logitraw", xgboost.XGBClassifier(objective="binary:logitraw", **xgb), cancer(),
            extra=with_nan)
        add("xgb_classifier_hinge", xgboost.XGBClassifier(objective="binary:hinge", **xgb), cancer())
        add("xgb_classifier_softmax", xgboost.XGBClassifier(objective="multi:softmax", **xgb), iris(), extra=with_nan)
        add("xgb_regressor_quantiles",
            xgboost.XGBRegressor(objective="reg:quantileerror", quantile_alpha=[0.1, 0.5, 0.9], **xgb), diabetes(),
            extra=with_nan)
        add("xgb_regressor_cox", xgboost.XGBRegressor(objective="survival:cox", **xgb), survival(), extra=with_nan)
        # One thread: the default shotgun updater is parallel, so not repeatable with more.
        linear = dict(booster="gblinear", n_estimators=40, random_state=0, n_jobs=1)
        add("xgb_gblinear", xgboost.XGBRegressor(**linear), diabetes(), extra=with_nan, native="json")
        add("xgb_gblinear_coord_descent",
            xgboost.XGBRegressor(updater="coord_descent", feature_selector="greedy", top_k=4, **linear), diabetes())
        add("xgb_gblinear_binary", make_pipeline(StandardScaler(), xgboost.XGBClassifier(**linear)), cancer(),
            extra=with_nan)
        add("xgb_gblinear_multiclass", xgboost.XGBClassifier(**linear), iris(), extra=with_nan, native="ubj")
        add("xgb_gblinear_poisson", xgboost.XGBRegressor(objective="count:poisson", **linear), diabetes())
        # Rankers (0.22): predict is the objective's raw score.
        graded, query = ranking()
        add("xgb_ranker_ndcg", xgboost.XGBRanker(**xgb), graded, extra=with_nan, fit={"qid": query})
        add("xgb_ranker_pairwise", xgboost.XGBRanker(objective="rank:pairwise", **xgb), graded, fit={"qid": query})
        add("xgb_ranker_map", xgboost.XGBRanker(objective="rank:map", **xgb), ranking(binary=True)[0],
            fit={"qid": query})
        add("xgb_regressor_poisson", xgboost.XGBRegressor(objective="count:poisson", **xgb), diabetes())
        add("xgb_regressor_gamma", xgboost.XGBRegressor(objective="reg:gamma", **xgb), diabetes())
        add("xgb_regressor_logistic", xgboost.XGBRegressor(objective="reg:logistic", **xgb),
            (cancer()[0], cancer()[1] * 0.8 + 0.1))
        add("xgb_classifier_dart", xgboost.XGBClassifier(booster="dart", rate_drop=0.2, **xgb), cancer(),
            native="json")
        add("xgb_random_forest_classifier", xgboost.XGBRFClassifier(n_estimators=10, max_depth=4, random_state=0),
            iris())
        add("xgb_random_forest_regressor", xgboost.XGBRFRegressor(n_estimators=10, max_depth=4, random_state=0),
            diabetes())
        # XGBClassifier takes the labels 0 to k - 1 only.
        add("xgb_column_transformer", make_pipeline(churn_columns(), xgboost.XGBClassifier(**xgb)),
            (churn()[0], (churn()[1] == "churn").astype(int)), extra=unseen)
        add("xgb_ordinal_churn", ordinal_churn(xgboost.XGBRegressor(**xgb)), churn_regression(), extra=unseen)
        # 0.20: pandas categories (partition splits, and one-hot splits for
        # few categories), several targets (a tree per target, and
        # multi-output trees), multilabel.
        add("xgb_pandas_categories", xgboost.XGBClassifier(enable_categorical=True, max_cat_to_onehot=1, **xgb),
            pandas_categories((churn()[0], (churn()[1] == "churn").astype(int))), extra=missing_categories)
        add("xgb_pandas_categories_onehot", xgboost.XGBRegressor(enable_categorical=True, **xgb),
            pandas_categories(churn_regression()), extra=missing_categories)
        add("xgb_pandas_categories_after_columns",
            after_numbers(xgboost.XGBClassifier(enable_categorical=True, max_cat_to_onehot=1, **xgb), remainder=False),
            pandas_categories((churn()[0], (churn()[1] == "churn").astype(int))), extra=missing_categories)
        add("xgb_pandas_categories_after_remainder",
            after_numbers(xgboost.XGBRegressor(enable_categorical=True, **xgb), remainder=True),
            pandas_categories(churn_regression()), extra=missing_categories)
        add("xgb_two_targets", xgboost.XGBRegressor(**xgb), two_targets(), extra=with_nan)
        add("xgb_multi_output_tree", xgboost.XGBRegressor(multi_strategy="multi_output_tree", tree_method="hist",
                                                           **xgb), two_targets(), extra=with_nan, native="json")
        add("xgb_multilabel", xgboost.XGBClassifier(**xgb), multilabel())
        add("xgb_multilabel_multi_output_tree",
            xgboost.XGBClassifier(multi_strategy="multi_output_tree", tree_method="hist", **xgb), multilabel())
    if lightgbm is not None:
        lgb = dict(n_estimators=40, num_leaves=15, random_state=0, verbose=-1)
        add("lgbm_classifier_binary", lightgbm.LGBMClassifier(**lgb), cancer(), extra=with_nan, native="txt")
        add("lgbm_classifier_multiclass", lightgbm.LGBMClassifier(**lgb), iris(), native="txt")
        add("lgbm_classifier_multiclassova", lightgbm.LGBMClassifier(objective="multiclassova", **lgb), iris())
        add("lgbm_classifier_missing", lightgbm.LGBMClassifier(**lgb), with_missing())
        add("lgbm_classifier_zero_as_missing", lightgbm.LGBMClassifier(zero_as_missing=True, **lgb), with_missing(),
            extra=lambda X: X.iloc[:5].fillna(0.0) * 0)
        add("lgbm_classifier_no_missing", lightgbm.LGBMClassifier(use_missing=False, **lgb), cancer(), extra=with_nan)
        add("lgbm_regressor", lightgbm.LGBMRegressor(**lgb), diabetes(), extra=with_nan, native="txt")
        graded, query = ranking()
        add("lgbm_ranker_lambdarank", lightgbm.LGBMRanker(**lgb), graded, extra=with_nan,
            fit={"group": query_sizes(query)})
        add("lgbm_ranker_xendcg", lightgbm.LGBMRanker(objective="rank_xendcg", **lgb), graded,
            fit={"group": query_sizes(query)})
        add("lgbm_regressor_poisson", lightgbm.LGBMRegressor(objective="poisson", **lgb), diabetes())
        add("lgbm_regressor_sqrt", lightgbm.LGBMRegressor(reg_sqrt=True, **lgb), diabetes())
        add("lgbm_regressor_dart", lightgbm.LGBMRegressor(boosting_type="dart", **lgb), diabetes())
        add("lgbm_regressor_goss", lightgbm.LGBMRegressor(data_sample_strategy="goss", **lgb), diabetes())
        add("lgbm_random_forest",
            lightgbm.LGBMRegressor(boosting_type="rf", bagging_freq=1, bagging_fraction=0.7, **lgb), diabetes(),
            native="txt")
        add("lgbm_categorical", ordinal_churn(lightgbm.LGBMClassifier(categorical_feature=[0, 1, 2, 3], **lgb)), churn(),
            extra=unseen)
        add("lgbm_column_transformer", make_pipeline(churn_columns(), lightgbm.LGBMRegressor(**lgb)),
            churn_regression(), extra=unseen)
        # 0.20: pandas categories (an unseen one is missing, as LightGBM
        # reads it), linear trees (a leaf's plain value for a row with NaN in
        # its features).
        add("lgbm_pandas_categories", lightgbm.LGBMClassifier(min_data_per_group=10, cat_smooth=1, **lgb),
            pandas_categories(churn()), extra=unseen_categories)
        add("lgbm_pandas_categories_regressor", lightgbm.LGBMRegressor(min_data_per_group=10, cat_smooth=1, **lgb),
            pandas_categories(churn_regression()), extra=unseen_categories)
        add("lgbm_pandas_categories_after_columns",
            after_numbers(lightgbm.LGBMClassifier(min_data_per_group=10, cat_smooth=1, **lgb), remainder=False),
            pandas_categories(churn()), extra=unseen_categories)
        add("lgbm_pandas_categories_after_remainder",
            after_numbers(lightgbm.LGBMRegressor(min_data_per_group=10, cat_smooth=1, **lgb), remainder=True),
            pandas_categories(churn_regression()), extra=unseen_categories)
        add("lgbm_linear_tree", lightgbm.LGBMRegressor(linear_tree=True, **lgb), diabetes(), extra=with_nan,
            native="txt")
        add("lgbm_linear_tree_missing", lightgbm.LGBMClassifier(linear_tree=True, **lgb), with_missing())

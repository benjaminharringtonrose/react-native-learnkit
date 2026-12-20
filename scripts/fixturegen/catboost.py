"""CatBoost, from its own JSON model."""

import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
try:
    import catboost
except Exception:
    catboost = None

from .data import (
    cancer, cancer_named, catboost_churn, catboost_unseen, churn, churn_regression, churn_three, diabetes,
    diabetes_missing, iris, iris_named, multilabel, ranking, shop_sales, shop_unseen, survival, two_targets,
    with_missing, with_nan,
)


def add_fixtures(add):
    """CatBoost, from its own JSON model."""
    # CatBoost, from the library's own JSON model: float features (NaN by
    # nan_mode), non-symmetric trees, each loss's outputs; categorical
    # features as one-hot tests and as CTRs of every type the CPU trains,
    # with unseen categories; behind other steps.
    if catboost is not None:
        cb = dict(iterations=40, depth=4, random_seed=0, verbose=0, thread_count=1, allow_writing_files=False)
        cats = ["plan", "region", "device", "tier"]
        churned = catboost_churn((churn()[0], (churn()[1] == "churn").astype(int)))
        add("catboost_regressor", catboost.CatBoostRegressor(**cb), diabetes(), extra=with_nan, native="json")
        add("catboost_regressor_missing", catboost.CatBoostRegressor(**cb), diabetes_missing())
        add("catboost_regressor_nan_max", catboost.CatBoostRegressor(nan_mode="Max", **cb), diabetes_missing())
        add("catboost_regressor_depthwise", catboost.CatBoostRegressor(grow_policy="Depthwise", **cb),
            diabetes_missing())
        add("catboost_regressor_lossguide", catboost.CatBoostRegressor(grow_policy="Lossguide", num_leaves=12, **cb),
            diabetes(), extra=with_nan)
        add("catboost_regressor_poisson", catboost.CatBoostRegressor(loss_function="Poisson", **cb), diabetes())
        add("catboost_regressor_quantile", catboost.CatBoostRegressor(loss_function="Quantile:alpha=0.8", **cb),
            diabetes())
        add("catboost_two_targets", catboost.CatBoostRegressor(loss_function="MultiRMSE", **cb), two_targets(),
            extra=with_nan)
        # CatBoostRanker (0.22): predict is the raw score for every loss.
        graded, query = ranking()
        add("catboost_ranker_yetirank", catboost.CatBoostRanker(**cb), graded, extra=with_nan,
            fit={"group_id": query}, native="json")
        for loss in ("PairLogit", "QueryRMSE", "LambdaMart", "StochasticRank:metric=NDCG"):
            add(f"catboost_ranker_{loss.split(':')[0].lower()}", catboost.CatBoostRanker(loss_function=loss, **cb),
                graded, fit={"group_id": query})
        add("catboost_ranker_querysoftmax", catboost.CatBoostRanker(loss_function="QuerySoftMax", **cb),
            ranking(binary=True)[0], fit={"group_id": query})
        shops, sales = shop_sales()
        add("catboost_ranker_categories", catboost.CatBoostRanker(cat_features=["shop", "item", "day"], **cb),
            (shops, np.searchsorted(np.quantile(sales, [0.25, 0.5, 0.75]), sales)), extra=shop_unseen,
            fit={"group_id": np.arange(len(sales)) // 10})
        add("catboost_classifier_binary", catboost.CatBoostClassifier(**cb), cancer_named(), extra=with_nan,
            native="json")
        # 0.22: a probability threshold (predict: raw score above its logit),
        # also through CatBoost's own JSON; and RMSEWithUncertainty. A slow
        # learning rate keeps rows between 0.5 and the threshold.
        slow = dict(cb, learning_rate=0.05)
        add("catboost_classifier_threshold", catboost.CatBoostClassifier(**slow), cancer_named(), extra=with_nan,
            native="json", after=lambda m: m.set_probability_threshold(0.93))
        add("catboost_classifier_threshold_low", catboost.CatBoostClassifier(**slow), with_missing(),
            after=lambda m: m.set_probability_threshold(0.06))
        add("catboost_regressor_uncertainty", catboost.CatBoostRegressor(loss_function="RMSEWithUncertainty", **cb),
            diabetes(), extra=with_nan, native="json")
        # 0.22: the other losses. Focal as Logloss; multilabel (a 0/1
        # column per label); the regressors whose predict is the raw score.
        add("catboost_classifier_focal",
            catboost.CatBoostClassifier(loss_function="Focal:focal_alpha=0.3;focal_gamma=2", **cb), cancer(),
            extra=with_nan)
        add("catboost_multilabel", catboost.CatBoostClassifier(loss_function="MultiLogloss", **cb), multilabel())
        add("catboost_multilabel_cross_entropy",
            catboost.CatBoostClassifier(loss_function="MultiCrossEntropy", **cb), multilabel(seed=4, labels=3))
        add("catboost_regressor_cox", catboost.CatBoostRegressor(loss_function="Cox", **cb), survival(),
            extra=with_nan)
        X, y = diabetes()
        censored = np.arange(len(y)) % 4 == 0
        add("catboost_regressor_survival_aft", catboost.CatBoostRegressor(loss_function="SurvivalAft", **cb),
            (X, np.column_stack([y, np.where(censored, -1, y)])))
        try:  # CatBoost 1.2.8 and earlier have no RMSPE
            catboost.CatBoostRegressor(loss_function="RMSPE", iterations=1, verbose=0, allow_writing_files=False).fit([[0.0], [1.0]], [1.0, 2.0])
        except catboost.CatBoostError:
            pass
        else:
            add("catboost_regressor_rmspe", catboost.CatBoostRegressor(loss_function="RMSPE", **cb), diabetes())
        X2, Y2 = two_targets()
        Y2 = Y2.copy()
        Y2[::5, 1] = np.nan
        add("catboost_two_targets_missing",
            catboost.CatBoostRegressor(loss_function="MultiRMSEWithMissingValues", **cb), (X2, Y2))
        add("catboost_classifier_missing", catboost.CatBoostClassifier(**cb), with_missing())
        add("catboost_classifier_multiclass", catboost.CatBoostClassifier(**cb), iris_named(), native="json")
        add("catboost_classifier_one_vs_all", catboost.CatBoostClassifier(loss_function="MultiClassOneVsAll", **cb),
            iris())
        add("catboost_classifier_lossguide", catboost.CatBoostClassifier(grow_policy="Lossguide", **cb), iris())
        add("catboost_categories", catboost.CatBoostClassifier(cat_features=cats, **cb), churned,
            extra=catboost_unseen, native="json")
        add("catboost_categories_one_hot", catboost.CatBoostClassifier(cat_features=cats, one_hot_max_size=8, **cb),
            churned, extra=catboost_unseen)
        add("catboost_categories_regressor", catboost.CatBoostRegressor(cat_features=cats, **cb),
            catboost_churn(churn_regression()), extra=catboost_unseen)
        add("catboost_categories_multiclass", catboost.CatBoostClassifier(cat_features=cats, **cb),
            catboost_churn(churn_three()), extra=catboost_unseen)
        add("catboost_categories_depthwise",
            catboost.CatBoostClassifier(cat_features=cats, grow_policy="Depthwise", **cb), churned,
            extra=catboost_unseen)
        add("catboost_ctr_buckets",
            catboost.CatBoostRegressor(cat_features=cats, simple_ctr=["Buckets:TargetBorderCount=3"],
                                       combinations_ctr=["Buckets:TargetBorderCount=3"], **cb),
            catboost_churn(churn_regression()), extra=catboost_unseen)
        add("catboost_ctr_borders",
            catboost.CatBoostRegressor(cat_features=cats, simple_ctr=["Borders:TargetBorderCount=3"],
                                       combinations_ctr=["Borders:TargetBorderCount=3"], **cb),
            catboost_churn(churn_regression()), extra=catboost_unseen)
        add("catboost_ctr_mean",
            catboost.CatBoostClassifier(cat_features=cats, simple_ctr=["BinarizedTargetMeanValue"],
                                        combinations_ctr=["BinarizedTargetMeanValue"], **cb),
            churned, extra=catboost_unseen)
        add("catboost_ctr_counter",
            catboost.CatBoostClassifier(cat_features=cats, simple_ctr=["Counter"], combinations_ctr=["Counter"],
                                        **cb),
            churned, extra=catboost_unseen)
        # Feature combinations: CTRs keyed by several categories, by tests on
        # float features, and by one-hot values.
        deep = {**cb, "depth": 6, "cat_features": ["shop", "item", "day"], "max_ctr_complexity": 4}
        add("catboost_ctr_combinations", catboost.CatBoostRegressor(**deep), shop_sales(), extra=shop_unseen)
        add("catboost_ctr_combinations_one_hot", catboost.CatBoostRegressor(one_hot_max_size=6, **deep),
            shop_sales(), extra=shop_unseen)
        add("catboost_ctr_combinations_classifier", catboost.CatBoostClassifier(one_hot_max_size=3, **deep),
            (shop_sales()[0], (shop_sales()[1] > 0).astype(int)), extra=shop_unseen)
        add("catboost_scaled", make_pipeline(StandardScaler(), catboost.CatBoostRegressor(**cb)), diabetes())

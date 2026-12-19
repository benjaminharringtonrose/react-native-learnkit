"""Linear models, GLMs, dummy models and isotonic regression."""

import warnings

import pandas as pd
import sklearn.linear_model as linear_model
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.linear_model import (
    ARDRegression, BayesianRidge, ElasticNet, ElasticNetCV, GammaRegressor, HuberRegressor, Lars, LarsCV, Lasso,
    LassoCV, LassoLars, LassoLarsCV, LassoLarsIC, LinearRegression, LogisticRegression, LogisticRegressionCV,
    MultiTaskElasticNet, MultiTaskElasticNetCV, MultiTaskLasso, MultiTaskLassoCV, OrthogonalMatchingPursuit,
    OrthogonalMatchingPursuitCV, Perceptron, PoissonRegressor, QuantileRegressor, RANSACRegressor, Ridge,
    RidgeClassifier, RidgeClassifierCV, RidgeCV, SGDClassifier, SGDRegressor, TheilSenRegressor,
    TweedieRegressor,
)
from sklearn.isotonic import IsotonicRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MaxAbsScaler, MinMaxScaler, RobustScaler, StandardScaler
from sklearn.svm import LinearSVC, LinearSVR

from .data import (
    cancer, diabetes, has_param, iris, iris_named, numpy_regression, two_labels, two_labels_sparse, two_targets,
    with_missing,
)


def add_fixtures(add):
    """Linear models, GLMs, dummy models and isotonic regression."""
    # Linear regressors.
    add("linear_regression", LinearRegression(), diabetes())
    add("linear_regression_no_intercept", LinearRegression(fit_intercept=False), numpy_regression())
    add("ridge", make_pipeline(StandardScaler(), Ridge(alpha=2.0)), diabetes())
    add("lasso", make_pipeline(RobustScaler(), Lasso(alpha=0.1)), diabetes())
    add("elastic_net", make_pipeline(MinMaxScaler(), ElasticNet(alpha=0.01, l1_ratio=0.3)), diabetes())
    add("sgd_regressor", make_pipeline(StandardScaler(), SGDRegressor(random_state=0)), diabetes())

    # The rest of the linear family (0.12): other solvers and the CV forms,
    # all predicting X @ coef_ + intercept_.
    add("ridge_cv", make_pipeline(StandardScaler(), RidgeCV(alphas=(0.1, 1.0, 10.0))), diabetes())
    add("lasso_cv", make_pipeline(StandardScaler(), LassoCV(cv=3, random_state=0)), diabetes())
    add("elastic_net_cv", make_pipeline(StandardScaler(), ElasticNetCV(l1_ratio=(0.2, 0.8), cv=3)), diabetes())
    add("lars", make_pipeline(StandardScaler(), Lars(n_nonzero_coefs=6)), diabetes())
    add("lars_cv", LarsCV(cv=3), diabetes())
    add("lasso_lars", make_pipeline(StandardScaler(), LassoLars(alpha=0.05)), diabetes())
    add("lasso_lars_cv", make_pipeline(StandardScaler(), LassoLarsCV(cv=3)), diabetes())
    add("lasso_lars_ic", make_pipeline(StandardScaler(), LassoLarsIC(criterion="bic")), diabetes())
    add("omp", make_pipeline(StandardScaler(), OrthogonalMatchingPursuit(n_nonzero_coefs=4)), diabetes())
    add("omp_cv", OrthogonalMatchingPursuitCV(cv=3), diabetes())
    add("huber", make_pipeline(StandardScaler(), HuberRegressor(max_iter=500)), diabetes())
    add("quantile_regressor", make_pipeline(StandardScaler(), QuantileRegressor(quantile=0.8, alpha=0.01)), diabetes())
    add("theil_sen", make_pipeline(StandardScaler(), TheilSenRegressor(random_state=0)), diabetes())
    add("ard_regression", ARDRegression(), diabetes())
    add("bayesian_ridge", make_pipeline(StandardScaler(), BayesianRidge()), diabetes())
    add("linear_svr", make_pipeline(StandardScaler(), LinearSVR(random_state=0, max_iter=5000)), diabetes())
    add("ransac", RANSACRegressor(random_state=0), diabetes())
    add("ransac_pipeline", RANSACRegressor(make_pipeline(StandardScaler(), Ridge()), min_samples=50, random_state=0),
        diabetes())
    add("multi_task_lasso", make_pipeline(StandardScaler(), MultiTaskLasso(alpha=0.5)), two_targets())
    add("multi_task_elastic_net", make_pipeline(StandardScaler(), MultiTaskElasticNet(alpha=0.5)), two_targets())
    add("multi_task_lasso_cv", make_pipeline(StandardScaler(), MultiTaskLassoCV(cv=3)), two_targets())
    add("multi_task_elastic_net_cv", make_pipeline(StandardScaler(), MultiTaskElasticNetCV(cv=3)), two_targets())
    if hasattr(linear_model, "PassiveAggressiveRegressor"):  # removed in scikit-learn 1.10
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            add("passive_aggressive_regressor",
                make_pipeline(StandardScaler(), linear_model.PassiveAggressiveRegressor(random_state=0)), diabetes())

    # The GLMs: predict is exp of the linear predictor (a log link), or the
    # predictor itself (Tweedie with power <= 0).
    add("poisson", make_pipeline(StandardScaler(), PoissonRegressor(alpha=0.1)), diabetes())
    add("gamma", make_pipeline(StandardScaler(), GammaRegressor(alpha=0.1)), diabetes())
    add("tweedie", make_pipeline(StandardScaler(), TweedieRegressor(power=1.5, alpha=0.1)), diabetes())
    add("tweedie_identity", make_pipeline(StandardScaler(), TweedieRegressor(power=0)), diabetes())
    add("tweedie_log_normal", make_pipeline(StandardScaler(), TweedieRegressor(power=0, link="log")), diabetes())

    # The Dummy models' fixed strategies. They read no column, so missing
    # values pass.
    add("dummy_regressor", DummyRegressor(), diabetes())
    add("dummy_regressor_quantile", DummyRegressor(strategy="quantile", quantile=0.9), with_missing())
    add("dummy_regressor_two_targets", DummyRegressor(strategy="median"), two_targets())

    # Logistic regression.
    add("logistic_binary", make_pipeline(StandardScaler(), LogisticRegression()), cancer())
    add("logistic_multinomial", LogisticRegression(max_iter=1000), iris())
    # 0.22: fitted and scored on float32 data (scikit-learn computes in float32;
    # the sample is held to float32's precision).
    add("logistic_float32", LogisticRegression(max_iter=1000), iris(), float32=True)
    add("ridge_float32_scaled", make_pipeline(StandardScaler(), Ridge(alpha=2.0)), diabetes(), float32=True)
    add("linear_regression_float32", LinearRegression(), diabetes(), float32=True)
    add("logistic_string_labels", make_pipeline(MaxAbsScaler(), LogisticRegression()), iris_named())
    add("logistic_liblinear", make_pipeline(StandardScaler(), LogisticRegression(solver="liblinear", random_state=0)), cancer())
    if has_param(LogisticRegression, "multi_class"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            add("logistic_ovr", LogisticRegression(multi_class="ovr", max_iter=1000), iris())
            add(
                "logistic_multinomial_binary",
                make_pipeline(StandardScaler(), LogisticRegression(multi_class="multinomial")),
                cancer(),
            )

    # SGD classifiers and LinearSVC.
    add("sgd_log_loss", make_pipeline(StandardScaler(), SGDClassifier(loss="log_loss", random_state=0)), iris())
    add(
        "sgd_modified_huber_binary",
        make_pipeline(StandardScaler(), SGDClassifier(loss="modified_huber", random_state=0)),
        cancer(),
    )
    add(
        "sgd_modified_huber_multiclass",
        make_pipeline(StandardScaler(), SGDClassifier(loss="modified_huber", random_state=0)),
        iris(),
    )
    add("sgd_hinge", make_pipeline(StandardScaler(), SGDClassifier(random_state=0)), iris_named())
    add("linear_svc_binary", make_pipeline(StandardScaler(), LinearSVC(random_state=0)), cancer())
    add("linear_svc_multiclass", make_pipeline(StandardScaler(), LinearSVC(random_state=0)), iris())
    add(
        "linear_svc_crammer_singer",
        make_pipeline(StandardScaler(), LinearSVC(multi_class="crammer_singer", random_state=0)),
        iris(),
    )

    # The rest of the linear classifiers (0.12).
    add("logistic_cv", make_pipeline(StandardScaler(), LogisticRegressionCV(cv=3, max_iter=1000)), iris())
    add("logistic_cv_binary", make_pipeline(StandardScaler(), LogisticRegressionCV(cv=3, Cs=4)), cancer())
    add("ridge_classifier", make_pipeline(StandardScaler(), RidgeClassifier()), iris_named())
    add("ridge_classifier_binary", make_pipeline(StandardScaler(), RidgeClassifier(alpha=3.0)), cancer())
    add("ridge_classifier_cv", make_pipeline(StandardScaler(), RidgeClassifierCV(alphas=(0.1, 1.0, 10.0))), iris())
    add("perceptron", make_pipeline(StandardScaler(), Perceptron(random_state=0)), iris())
    if hasattr(linear_model, "PassiveAggressiveClassifier"):  # removed in scikit-learn 1.10
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            add("passive_aggressive_classifier",
                make_pipeline(StandardScaler(), linear_model.PassiveAggressiveClassifier(random_state=0)), cancer())
    add("dummy_classifier", DummyClassifier(), iris_named())
    add("dummy_classifier_prior", DummyClassifier(strategy="prior"), with_missing())
    # Several outputs (0.22): a copy per output; fitted on a sparse y, the
    # same values.
    add("dummy_classifier_two_outputs", DummyClassifier(), two_labels(numbers=True))
    add("dummy_classifier_two_outputs_prior", DummyClassifier(strategy="prior"), two_labels())
    add("dummy_classifier_sparse_output", DummyClassifier(strategy="constant", constant=[1, 2]), two_labels_sparse())
    add("dummy_classifier_constant", DummyClassifier(strategy="constant", constant="virginica"), iris_named())
    # IsotonicRegression on one column. Extra rows fall outside the fitted
    # range (clipped, or NaN).
    X, y = diabetes()
    bmi = X[["bmi"]]
    outside = pd.DataFrame({"bmi": [-0.2, 0.3, float(bmi["bmi"].min()), float(bmi["bmi"].max())]})
    add("isotonic_regression", IsotonicRegression(), (bmi, y), extra=lambda X: outside)
    add("isotonic_nan_decreasing", IsotonicRegression(out_of_bounds="nan", increasing=False, y_min=60), (bmi, y),
        extra=lambda X: outside)
    add("isotonic_raise_auto", IsotonicRegression(out_of_bounds="raise", increasing="auto"), (X[["s5"]], y))

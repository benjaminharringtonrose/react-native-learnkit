"""Ensembles, one-vs-rest, calibration, searches and wrappers, AdaBoost, bagging, multi-output, chains,
multilabel and target encoders."""

import inspect

import numpy as np
from sklearn.ensemble import (
    AdaBoostClassifier, AdaBoostRegressor, BaggingClassifier, BaggingRegressor, ExtraTreesClassifier,
    GradientBoostingClassifier, GradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor,
    StackingClassifier, StackingRegressor, VotingClassifier, VotingRegressor,
)
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import (
    LinearRegression, LogisticRegression, Ridge, RidgeClassifier, RidgeClassifierCV,
)
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, RadiusNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import (
    LabelBinarizer, LabelEncoder, MultiLabelBinarizer, MinMaxScaler, RobustScaler, StandardScaler,
)
from sklearn.multiclass import OutputCodeClassifier, OneVsOneClassifier, OneVsRestClassifier
from sklearn.metrics import f1_score, make_scorer
from sklearn.model_selection import GridSearchCV, HalvingRandomSearchCV, RandomizedSearchCV
from sklearn.semi_supervised import SelfTrainingClassifier
try:
    from sklearn.model_selection import FixedThresholdClassifier, TunedThresholdClassifierCV
except ImportError:
    FixedThresholdClassifier = TunedThresholdClassifierCV = None
from sklearn.multioutput import ClassifierChain, MultiOutputClassifier, MultiOutputRegressor, RegressorChain
from sklearn.svm import SVC, LinearSVC
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from .data import (
    cancer, cancer_named, churn, churn_columns, churn_regression, churn_three, churn_two_labels, diabetes,
    grid_classes, iris, iris_named, multilabel, multilabel_constant, partly_labelled, tagged, two_labels, two_targets,
    unseen,
    with_nan,
)


def add_fixtures(add):
    """Ensembles, one-vs-rest, calibration, searches and wrappers, AdaBoost, bagging, multi-output, chains,"""
    # Ensembles: members are whole pipelines.
    def scaled_logistic():
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))

    add(
        "voting_soft",
        VotingClassifier(
            [("lr", scaled_logistic()), ("rf", RandomForestClassifier(n_estimators=10, max_depth=4, random_state=0)),
             ("nb", GaussianNB())],
            voting="soft",
        ),
        iris(),
    )
    add(
        "voting_hard_weights",
        VotingClassifier(
            [("lr", scaled_logistic()), ("tree", DecisionTreeClassifier(max_depth=3, random_state=0)),
             ("nb", GaussianNB())],
            voting="hard",
            weights=[2, 1, 1],
        ),
        cancer(),
    )
    add(
        "voting_soft_weights_drop",
        VotingClassifier(
            [("lr", scaled_logistic()), ("off", "drop"),
             ("gb", GradientBoostingClassifier(n_estimators=20, max_depth=2, random_state=0))],
            voting="soft",
            weights=[0.3, 5.0, 0.7],
        ),
        iris(),
    )
    add(
        "voting_strings",
        VotingClassifier(
            [("lr", make_pipeline(churn_columns(), LogisticRegression(max_iter=1000))),
             ("rf", make_pipeline(churn_columns(), RandomForestClassifier(n_estimators=10, max_depth=5, random_state=0)))],
            voting="soft",
        ),
        churn(),
        extra=unseen,
    )
    add(
        "voting_regressor",
        VotingRegressor(
            [("ridge", make_pipeline(StandardScaler(), Ridge(alpha=1.0))),
             ("rf", RandomForestRegressor(n_estimators=10, max_depth=4, random_state=0)),
             ("gb", GradientBoostingRegressor(n_estimators=20, max_depth=2, random_state=0))],
            weights=[1, 2, 0.5],
        ),
        diabetes(),
    )
    add(
        "stacking_classifier",
        StackingClassifier(
            [("rf", RandomForestClassifier(n_estimators=10, max_depth=4, random_state=0)),
             ("svc", make_pipeline(StandardScaler(), LinearSVC(random_state=0)))],
            final_estimator=LogisticRegression(max_iter=1000),
        ),
        iris(),
    )
    add(
        "stacking_binary_passthrough",
        StackingClassifier(
            [("nb", GaussianNB()), ("tree", DecisionTreeClassifier(max_depth=3, random_state=0))],
            final_estimator=scaled_logistic(),
            passthrough=True,
        ),
        cancer(),
    )
    add(
        "stacking_predict_method",
        StackingClassifier(
            [("tree", DecisionTreeClassifier(max_depth=2, random_state=0)), ("nb", GaussianNB())],
            final_estimator=RandomForestClassifier(n_estimators=10, max_depth=3, random_state=0),
            stack_method="predict",
        ),
        iris(),
    )
    add(
        "stacking_regressor",
        StackingRegressor(
            [("ridge", make_pipeline(StandardScaler(), Ridge())),
             ("rf", RandomForestRegressor(n_estimators=10, max_depth=4, random_state=0))],
            final_estimator=Ridge(alpha=0.5),
        ),
        diabetes(),
    )
    add(
        "voting_of_stacking",
        VotingRegressor(
            [("stack", StackingRegressor([("lr", LinearRegression()), ("tree", DecisionTreeRegressor(max_depth=3, random_state=0))],
                                         final_estimator=LinearRegression())),
             ("ridge", Ridge())],
        ),
        diabetes(),
    )

    # One-vs-rest and calibration.
    add("ovr_logistic", OneVsRestClassifier(scaled_logistic()), iris())
    add("ovr_forest", OneVsRestClassifier(RandomForestClassifier(n_estimators=10, max_depth=3, random_state=0)), iris())
    add("ovr_binary_svc", OneVsRestClassifier(make_pipeline(StandardScaler(), LinearSVC(random_state=0))), cancer())
    add("ovo_logistic", OneVsOneClassifier(scaled_logistic()), iris())
    add("ovo_svc", OneVsOneClassifier(make_pipeline(StandardScaler(), LinearSVC(random_state=0))), iris())
    add("ovo_forest", OneVsOneClassifier(RandomForestClassifier(n_estimators=10, max_depth=3, random_state=0)), iris())
    add("ovo_binary", OneVsOneClassifier(scaled_logistic()), cancer())
    add("ovo_binary_nb", OneVsOneClassifier(GaussianNB()), cancer())
    add("calibrated_sigmoid_logistic", CalibratedClassifierCV(scaled_logistic(), method="sigmoid", cv=3), cancer())
    add("calibrated_isotonic_forest",
        CalibratedClassifierCV(RandomForestClassifier(n_estimators=10, max_depth=4, random_state=0), method="isotonic",
                               cv=3),
        iris())
    add("calibrated_sigmoid_svc_single",
        CalibratedClassifierCV(make_pipeline(StandardScaler(), LinearSVC(random_state=0)), method="sigmoid",
                               ensemble=False, cv=3),
        iris())
    add("calibrated_isotonic_nb", CalibratedClassifierCV(GaussianNB(), method="isotonic", cv=4), cancer())
    add("calibrated_strings",
        CalibratedClassifierCV(make_pipeline(churn_columns(), LogisticRegression(max_iter=1000)), cv=3),
        churn(), extra=unseen)
    try:
        from sklearn.frozen import FrozenEstimator

        Xc, yc = cancer()
        add("calibrated_frozen", CalibratedClassifierCV(FrozenEstimator(GaussianNB().fit(Xc, yc)), method="sigmoid"),
            cancer())
    except ImportError:  # scikit-learn < 1.6
        pass
    if "temperature" in str(inspect.signature(CalibratedClassifierCV).parameters["method"].default) or \
            "temperature" in (CalibratedClassifierCV.__doc__ or ""):  # scikit-learn 1.8
        add("calibrated_temperature_logistic", CalibratedClassifierCV(scaled_logistic(), method="temperature", cv=3),
            iris())
        add("calibrated_temperature_svc_binary",
            CalibratedClassifierCV(make_pipeline(StandardScaler(), LinearSVC(random_state=0)), method="temperature",
                                   cv=3), cancer())
        add("calibrated_temperature_forest",
            CalibratedClassifierCV(RandomForestClassifier(n_estimators=10, max_depth=4, random_state=0),
                                   method="temperature", cv=3), cancer())
        add("calibrated_temperature_nb_strings",
            CalibratedClassifierCV(GaussianNB(), method="temperature", cv=3, ensemble=False), iris_named())

    # What training code hands you (0.13): searches, frozen and self-trained
    # models are written as the model they wrap.
    add("grid_search", GridSearchCV(scaled_logistic(), {"logisticregression__C": [0.1, 1.0]}, cv=3), iris())
    add("randomized_search",
        RandomizedSearchCV(RandomForestRegressor(n_estimators=5, random_state=0), {"max_depth": [3, 5, 8]}, n_iter=2,
                           cv=3, random_state=0), diabetes())
    add("halving_search",
        HalvingRandomSearchCV(make_pipeline(StandardScaler(), SVC()), {"svc__C": [0.5, 1.0, 2.0, 4.0]}, cv=3,
                              random_state=0), cancer())
    add("search_in_pipeline",
        make_pipeline(StandardScaler(), GridSearchCV(Ridge(), {"alpha": [0.1, 1.0, 10.0]}, cv=3)), diabetes())
    add("self_training", SelfTrainingClassifier(make_pipeline(StandardScaler(), SVC(probability=True, random_state=0))),
        partly_labelled())
    try:
        from sklearn.frozen import FrozenEstimator

        Xc, _ = cancer()
        add("frozen_scaler", make_pipeline(FrozenEstimator(StandardScaler().fit(Xc)), LogisticRegression()), cancer())
    except ImportError:  # scikit-learn < 1.6
        pass

    # Threshold classifiers: the positive class's score against a threshold.
    if FixedThresholdClassifier is not None:
        add("fixed_threshold", FixedThresholdClassifier(scaled_logistic(), threshold=0.3), cancer())
        add("fixed_threshold_decision",
            FixedThresholdClassifier(make_pipeline(StandardScaler(), LinearSVC(random_state=0)), threshold=0.5,
                                     pos_label=0, response_method="decision_function"), cancer())
        add("fixed_threshold_strings",
            FixedThresholdClassifier(GaussianNB(), threshold=0.9, pos_label="malignant"), cancer_named())
        add("tuned_threshold", TunedThresholdClassifierCV(scaled_logistic(), cv=3, random_state=0), cancer())
        add("fixed_threshold_churn",
            FixedThresholdClassifier(make_pipeline(churn_columns(), LogisticRegression(max_iter=1000)), threshold=0.3),
            churn(), extra=unseen)
        add("tuned_threshold_churn",
            TunedThresholdClassifierCV(make_pipeline(churn_columns(), LogisticRegression(max_iter=1000)), cv=3),
            churn())
        add("tuned_threshold_f1_strings",
            TunedThresholdClassifierCV(GaussianNB(), scoring=make_scorer(f1_score, pos_label="malignant"), cv=3),
            cancer_named())

    # AdaBoost (SAMME; staged methods) and bagging (members on column subsets).
    add("adaboost_classifier", AdaBoostClassifier(n_estimators=30, random_state=0), iris())
    add("adaboost_binary", AdaBoostClassifier(n_estimators=60, learning_rate=0.5, random_state=0), cancer())
    add("adaboost_logistic_strings",
        make_pipeline(StandardScaler(), AdaBoostClassifier(LogisticRegression(max_iter=1000), n_estimators=8,
                                                           random_state=0)), iris_named())
    add("adaboost_regressor", AdaBoostRegressor(n_estimators=25, random_state=0), diabetes())
    add("adaboost_regressor_square",
        AdaBoostRegressor(DecisionTreeRegressor(max_depth=4), n_estimators=15, loss="square", random_state=0),
        diabetes())
    add("bagging_classifier", BaggingClassifier(n_estimators=12, max_features=0.6, random_state=0), iris(),
        extra=with_nan)
    add("bagging_svc_votes",
        BaggingClassifier(make_pipeline(StandardScaler(), SVC()), n_estimators=6, max_samples=0.3, random_state=0),
        cancer())
    # Members that can't take sample_weight (a pipeline, k-neighbours) are
    # fitted on their draw alone, so some miss a class.
    add("bagging_nb_missing_classes",
        BaggingClassifier(make_pipeline(StandardScaler(), GaussianNB()), n_estimators=8, max_samples=6,
                          bootstrap_features=True, random_state=0),
        iris_named())
    add("bagging_knn_missing_classes",
        BaggingClassifier(KNeighborsClassifier(n_neighbors=1), n_estimators=8, max_samples=6, random_state=0), iris())
    add("bagging_logistic_decision",
        BaggingClassifier(make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)), n_estimators=5,
                          max_features=0.5, random_state=0), cancer())
    add("bagging_regressor", BaggingRegressor(Ridge(), n_estimators=7, max_features=5, random_state=0), diabetes())
    # Several targets (0.22): each member predicts them all.
    add("bagging_regressor_two_targets", BaggingRegressor(n_estimators=5, random_state=0), two_targets())
    add("bagging_regressor_two_targets_ridge",
        BaggingRegressor(Ridge(), n_estimators=6, max_features=6, random_state=0), two_targets())
    add("bagging_regressor_two_targets_mlp",
        make_pipeline(StandardScaler(), BaggingRegressor(MLPRegressor(hidden_layer_sizes=(8,), max_iter=200,
                                                                     random_state=0), n_estimators=3, random_state=0)),
        two_targets())
    add("bagging_regressor_trees",
        BaggingRegressor(n_estimators=6, bootstrap_features=True, random_state=0), diabetes(), extra=with_nan)
    # TransformedTargetRegressor: the regressor, then the target's inverse.
    add("target_log1p", TransformedTargetRegressor(make_pipeline(StandardScaler(), Ridge()), func=np.log1p,
                                                   inverse_func=np.expm1), diabetes())
    add("target_log_forest", TransformedTargetRegressor(RandomForestRegressor(n_estimators=10, max_depth=4, random_state=0),
                                                        func=np.log, inverse_func=np.exp), diabetes())
    add("target_standard_scaler", TransformedTargetRegressor(LinearRegression(), transformer=StandardScaler()), diabetes())
    add("target_standard_scaler_no_mean",
        TransformedTargetRegressor(LinearRegression(), transformer=StandardScaler(with_mean=False)), diabetes())
    add("target_minmax", TransformedTargetRegressor(GradientBoostingRegressor(n_estimators=20, max_depth=2, random_state=0),
                                                    transformer=MinMaxScaler()), diabetes())
    add("target_identity", TransformedTargetRegressor(Ridge()), diabetes())
    add("target_strings", TransformedTargetRegressor(make_pipeline(churn_columns(), Ridge()), transformer=RobustScaler()),
        churn_regression(), extra=unseen)
    # 0.22: several target columns, each scaled with its own values, or a
    # function on each.
    add("target_two_standard_scaler", TransformedTargetRegressor(make_pipeline(StandardScaler(), Ridge()),
                                                                 transformer=StandardScaler()), two_targets())
    add("target_two_robust_forest",
        TransformedTargetRegressor(RandomForestRegressor(n_estimators=8, max_depth=4, random_state=0),
                                   transformer=RobustScaler()), two_targets())
    add("target_two_minmax_chain", TransformedTargetRegressor(
        RegressorChain(LinearRegression()), transformer=MinMaxScaler()), two_targets())
    X2, Y2 = two_targets()
    add("target_two_log", TransformedTargetRegressor(LinearRegression(), func=np.log, inverse_func=np.exp),
        (X2, np.abs(Y2) + 1))
    # 0.22: any transformer the runtime can invert, run as steps.
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import FunctionTransformer, PowerTransformer, QuantileTransformer
    add("target_power", TransformedTargetRegressor(make_pipeline(StandardScaler(), Ridge()),
                                                   transformer=PowerTransformer()), diabetes())
    add("target_box_cox_forest", TransformedTargetRegressor(
        RandomForestRegressor(n_estimators=8, max_depth=4, random_state=0),
        transformer=PowerTransformer(method="box-cox")), diabetes())
    add("target_quantile_normal", TransformedTargetRegressor(
        make_pipeline(StandardScaler(), Ridge()),
        transformer=QuantileTransformer(n_quantiles=100, output_distribution="normal")), diabetes())
    add("target_pipeline", TransformedTargetRegressor(
        LinearRegression(), transformer=make_pipeline(FunctionTransformer(np.log1p, np.expm1), StandardScaler()),
        check_inverse=False), diabetes())
    add("target_two_pca", TransformedTargetRegressor(LinearRegression(), transformer=PCA(n_components=1)),
        two_targets())
    add("target_two_quantile", TransformedTargetRegressor(
        RandomForestRegressor(n_estimators=8, max_depth=4, random_state=0),
        transformer=QuantileTransformer(n_quantiles=50)), two_targets())

    # Multi-output regression: one value per target.
    add("multi_output_ridge", make_pipeline(StandardScaler(), Ridge()), two_targets())
    add("multi_output_forest", RandomForestRegressor(n_estimators=8, max_depth=4, random_state=0), two_targets())
    add("multi_output_tree", DecisionTreeRegressor(max_depth=5, random_state=0), two_targets())
    add("multi_output_regressor_gb",
        MultiOutputRegressor(GradientBoostingRegressor(n_estimators=20, max_depth=2, random_state=0)), two_targets())

    # Multi-output classification: a label per output, each with its own
    # classes; predict_proba each output's probabilities side by side.
    add("multi_output_classifier_logistic", MultiOutputClassifier(make_pipeline(StandardScaler(), LogisticRegression())),
        two_labels())
    add("multi_output_classifier_svc", MultiOutputClassifier(SVC()), two_labels())
    add("multi_output_classifier_churn",
        MultiOutputClassifier(make_pipeline(churn_columns(), LogisticRegression(max_iter=1000))), churn_two_labels(),
        extra=unseen)
    add("multi_output_classifier_tree", DecisionTreeClassifier(max_depth=4, random_state=0), two_labels())
    add("multi_output_classifier_tree_numbers", DecisionTreeClassifier(max_depth=4, random_state=0),
        two_labels(numbers=True))
    add("multi_output_classifier_forest", RandomForestClassifier(n_estimators=8, max_depth=4, random_state=0),
        two_labels())
    add("multi_output_classifier_extra_trees", ExtraTreesClassifier(n_estimators=8, random_state=0), two_labels())
    add("multi_output_classifier_knn", make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=7)),
        two_labels())
    add("multi_output_classifier_radius", RadiusNeighborsClassifier(radius=1.0, outlier_label="most_frequent"),
        two_labels())

    # A RadiusNeighborsClassifier whose outlier_label isn't a class, as a
    # member (0.22): an owner reading its predict_proba gets zeros for a row
    # with no neighbours (the far rows), and a MultiOutputClassifier its label.
    def far(X):
        return X.iloc[:3] * 0 + 50.0

    def radius(**kw):
        return RadiusNeighborsClassifier(radius=1.0, outlier_label=-1, **kw)

    add("bagging_radius_outlier", make_pipeline(StandardScaler(), BaggingClassifier(radius(), n_estimators=4,
                                                                                    random_state=0)), iris(), extra=far)
    add("voting_soft_radius_outlier",
        make_pipeline(StandardScaler(), VotingClassifier(
            [("radius", radius()), ("logistic", LogisticRegression(max_iter=1000))], voting="soft")),
        iris(), extra=far)
    add("ovr_radius_outlier", make_pipeline(StandardScaler(), OneVsRestClassifier(radius())), iris(), extra=far)
    add("stacking_radius_outlier",
        make_pipeline(StandardScaler(), StackingClassifier(
            [("radius", radius()), ("logistic", LogisticRegression(max_iter=1000))],
            final_estimator=LogisticRegression(max_iter=1000), cv=3)),
        iris(), extra=far)
    add("stacking_predict_radius_outlier",
        make_pipeline(StandardScaler(), StackingClassifier(
            [("radius", radius()), ("logistic", LogisticRegression(max_iter=1000))],
            final_estimator=LogisticRegression(max_iter=1000), stack_method="predict", cv=3)),
        iris(), extra=far)
    add("multi_output_classifier_radius_outlier",
        make_pipeline(StandardScaler(), MultiOutputClassifier(radius())), two_labels(numbers=True), extra=far)

    # Chains: each estimator also reads the earlier ones' values.
    add("classifier_chain_logistic", ClassifierChain(LogisticRegression(max_iter=1000), order="random", random_state=0),
        multilabel())
    add("classifier_chain_proba",
        ClassifierChain(make_pipeline(StandardScaler(), LogisticRegression()), chain_method="predict_proba"),
        multilabel())
    add("classifier_chain_log_proba", ClassifierChain(GaussianNB(), chain_method="predict_log_proba", order=[3, 1, 0, 2]),
        multilabel())
    # A single target column, as a column (scikit-learn's predict gives (n, 1)).
    def one_column():
        X, Y = multilabel()
        return X, Y[:, :1]
    add("multi_output_classifier_one", MultiOutputClassifier(LogisticRegression(max_iter=1000)), one_column())
    add("classifier_chain_one", ClassifierChain(GaussianNB()), one_column())
    # predict_log_proba as np.log(predict_proba) (LogisticRegression, SVC).
    add("classifier_chain_log_proba_logistic",
        ClassifierChain(LogisticRegression(max_iter=1000), chain_method="predict_log_proba"), multilabel())
    add("classifier_chain_log_proba_svc",
        ClassifierChain(SVC(probability=True, random_state=0), chain_method="predict_log_proba", order=[2, 0, 3, 1]),
        multilabel())
    add("classifier_chain_decision", ClassifierChain(LinearSVC(), chain_method="decision_function"), multilabel())
    add("classifier_chain_tree", ClassifierChain(DecisionTreeClassifier(max_depth=4, random_state=0)), multilabel())
    add("classifier_chain_scaled", make_pipeline(StandardScaler(), ClassifierChain(SVC(probability=True, random_state=0))),
        multilabel(n=120))
    # Multilabel: a 0/1 indicator per label.
    add("ovr_multilabel_logistic", OneVsRestClassifier(make_pipeline(StandardScaler(), LogisticRegression())),
        multilabel())
    add("ovr_multilabel_svc", OneVsRestClassifier(LinearSVC()), multilabel())
    add("ovr_multilabel_nb", OneVsRestClassifier(GaussianNB()), multilabel())
    # A label constant in training (0.22): its member is a _ConstantPredictor.
    add("ovr_multilabel_constant", OneVsRestClassifier(make_pipeline(StandardScaler(), LogisticRegression())),
        multilabel_constant())
    add("ovr_multilabel_constant_nb", OneVsRestClassifier(GaussianNB()), multilabel_constant())
    add("ridge_multilabel", make_pipeline(StandardScaler(), RidgeClassifier()), multilabel())
    add("ridge_cv_multilabel_two", RidgeClassifierCV(), multilabel(labels=2))
    add("mlp_multilabel", make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(12,), max_iter=400,
                                                                        random_state=0)), multilabel())
    # Output codes: the class whose code is nearest the members' scores.
    add("output_code_logistic", OutputCodeClassifier(LogisticRegression(max_iter=1000), code_size=2, random_state=3),
        iris())
    add("output_code_proba", OutputCodeClassifier(GaussianNB(), code_size=3, random_state=1), grid_classes())
    # Code-book column 3 is 1 for every class (0.22): a _ConstantPredictor.
    add("output_code_constant", OutputCodeClassifier(LogisticRegression(max_iter=1000), code_size=1.5, random_state=0),
        iris())
    add("output_code_strings",
        make_pipeline(churn_columns(), OutputCodeClassifier(LinearSVC(), code_size=4, random_state=9)), churn_three(),
        extra=unseen)
    # Target encoders: the model is fitted on encoded labels, and the file
    # names the original ones.
    add("label_encoder_logistic", make_pipeline(StandardScaler(), LogisticRegression()), iris_named(),
        target=LabelEncoder())
    add("label_binarizer_binary", make_pipeline(StandardScaler(), LogisticRegression()), cancer_named(),
        target=LabelBinarizer())
    add("label_binarizer_mlp", make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(8,), max_iter=500,
                                                                             random_state=0)), iris_named(),
        target=LabelBinarizer())
    add("multilabel_binarizer_ovr", OneVsRestClassifier(LogisticRegression(max_iter=1000)), tagged(),
        target=MultiLabelBinarizer())
    add("label_encoders_per_output", MultiOutputClassifier(DecisionTreeClassifier(max_depth=3, random_state=0)),
        two_labels(), target=[LabelEncoder(), LabelEncoder()])
    add("regressor_chain_ridge", RegressorChain(Ridge(), order=[1, 0]), two_targets())
    add("regressor_chain_forest", RegressorChain(RandomForestRegressor(n_estimators=8, max_depth=4, random_state=0)),
        two_targets())

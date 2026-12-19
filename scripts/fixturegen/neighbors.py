"""Nearest neighbours, NearestCentroid and LocalOutlierFactor."""

import numpy as np

from sklearn.ensemble import VotingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import (
    NearestCentroid, KNeighborsClassifier, KNeighborsRegressor, LocalOutlierFactor, NearestNeighbors,
    RadiusNeighborsClassifier, RadiusNeighborsRegressor,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.multiclass import OneVsRestClassifier

from .data import (
    binary_features, cancer, cancer_named, diabetes, precomputed, with_missing, grid_classes, halves, held_out, iris, messages, places, sparse_classes,
    sparse_counts, stack, two_labels, two_targets, unseen_text,
)


def add_fixtures(add):
    """Nearest neighbours, NearestCentroid and LocalOutlierFactor."""
    # NearestCentroid: uniform priors (predict by the plain distance),
    # empirical ones (by the scores), the Manhattan metric (predict only).
    add("nearest_centroid", NearestCentroid(), iris())
    add("nearest_centroid_priors", NearestCentroid(priors="empirical"), cancer())
    add("nearest_centroid_manhattan_shrink", NearestCentroid(metric="manhattan", shrink_threshold=0.3), iris())
    add("nearest_centroid_scaled_strings",
        make_pipeline(StandardScaler(), NearestCentroid(shrink_threshold=0.2, priors=[0.3, 0.7])), cancer_named())
    # Nearest neighbours: brute force over the stored points. Sample rows
    # include held-out rows (halves()); rows sklearn's rounding can't settle
    # (a tie at the k-th neighbour or on the radius) aren't compared.
    def neighbours(name, model, data, far=None, packed=False, float32=False):
        train, held = halves(data)
        extra = held if far is None else (lambda X: stack(held(X), X.iloc[:3] * 0 + far))
        add(name, model, train, extra=extra, packed=packed, float32=float32)

    neighbours("knn_classifier", KNeighborsClassifier(), iris())
    neighbours("knn_classifier_distance_manhattan",
               make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=7, weights="distance", metric="manhattan")),
               cancer())
    neighbours("knn_classifier_cosine", KNeighborsClassifier(n_neighbors=6, metric="cosine", weights="distance"), cancer())
    neighbours("knn_classifier_minkowski_p3", KNeighborsClassifier(n_neighbors=4, p=3, weights="distance"), iris())
    neighbours("knn_classifier_chebyshev", KNeighborsClassifier(n_neighbors=8, metric="chebyshev"), iris())
    # 0.22: haversine (latitude and longitude), seuclidean (V) and
    # mahalanobis (V or VI) through metric_params.
    neighbours("knn_classifier_haversine", KNeighborsClassifier(n_neighbors=5, metric="haversine"), places())
    neighbours("radius_regressor_haversine", RadiusNeighborsRegressor(radius=0.1, metric="haversine",
                                                                      weights="distance"), (places()[0], places()[0]["lat"]))
    Xd = diabetes()[0].to_numpy()
    neighbours("knn_regressor_seuclidean", KNeighborsRegressor(
        n_neighbors=6, metric="seuclidean", metric_params={"V": Xd.var(axis=0)}), diabetes())
    neighbours("knn_classifier_mahalanobis", KNeighborsClassifier(
        n_neighbors=5, metric="mahalanobis", metric_params={"V": np.cov(iris()[0].to_numpy().T)}), iris())
    neighbours("nearest_neighbors_mahalanobis_vi", NearestNeighbors(
        n_neighbors=4, radius=1.5, metric="mahalanobis",
        metric_params={"VI": np.linalg.inv(np.cov(Xd.T))}), diabetes())
    neighbours("local_outlier_factor_seuclidean", LocalOutlierFactor(
        n_neighbors=12, metric="seuclidean", metric_params={"V": Xd.var(axis=0)}, novelty=True), diabetes())
    # 0.22: the other metrics scikit-learn's searches take. Bray-Curtis,
    # Canberra and the boolean metrics through its ball tree (DistanceMetric),
    # squared Euclidean, nan_euclidean, correlation and yule by brute force.
    neighbours("knn_classifier_braycurtis", KNeighborsClassifier(n_neighbors=5, metric="braycurtis"), iris())
    neighbours("knn_regressor_canberra", make_pipeline(StandardScaler(), KNeighborsRegressor(
        n_neighbors=6, metric="canberra", weights="distance")), diabetes())
    neighbours("knn_regressor_sqeuclidean", make_pipeline(StandardScaler(), KNeighborsRegressor(
        n_neighbors=7, metric="sqeuclidean", weights="distance")), diabetes())
    neighbours("knn_classifier_correlation", KNeighborsClassifier(n_neighbors=6, metric="correlation"), cancer())
    neighbours("knn_classifier_nan_euclidean", KNeighborsClassifier(
        n_neighbors=5, metric="nan_euclidean", weights="distance"), with_missing())
    neighbours("nearest_neighbors_nan_euclidean", NearestNeighbors(
        n_neighbors=4, radius=900.0, metric="nan_euclidean"), with_missing())
    for metric in ("hamming", "jaccard", "dice", "rogerstanimoto", "russellrao", "sokalmichener", "sokalsneath",
                   "yule"):
        neighbours(f"knn_classifier_{metric}", KNeighborsClassifier(n_neighbors=7, metric=metric), binary_features())
    neighbours("radius_classifier_jaccard", RadiusNeighborsClassifier(
        radius=0.57, metric="jaccard", outlier_label="most_frequent"), binary_features())
    # Minkowski with weights, and with p below 1 (brute force).
    neighbours("knn_regressor_weighted_minkowski", make_pipeline(StandardScaler(), KNeighborsRegressor(
        n_neighbors=5, metric_params={"w": np.linspace(0.5, 2, 10)}, p=3)), diabetes())
    neighbours("knn_classifier_weighted_manhattan", KNeighborsClassifier(
        n_neighbors=5, p=1, metric_params={"w": np.array([1.0, 0.5, 2.0, 2.0])}), iris())
    neighbours("knn_regressor_p_half", make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=6, p=0.5)),
               diabetes())
    neighbours("local_outlier_factor_canberra", LocalOutlierFactor(
        n_neighbors=10, metric="canberra", novelty=True), diabetes())
    # A DistanceMetric as the metric.
    from sklearn.metrics import DistanceMetric

    neighbours("knn_classifier_distance_metric", KNeighborsClassifier(
        n_neighbors=5, metric=DistanceMetric.get_metric("minkowski", p=3, w=np.array([1.0, 2.0, 1.0, 0.5]))),
        iris())
    # Precomputed distances: a row is its distances to the training rows.
    data, extra = precomputed(iris())
    add("knn_classifier_precomputed", KNeighborsClassifier(n_neighbors=5, metric="precomputed"), data, extra=extra)
    data, extra = precomputed(diabetes())
    add("radius_regressor_precomputed", RadiusNeighborsRegressor(radius=0.12, metric="precomputed",
                                                                 weights="distance"), data, extra=extra)
    add("nearest_neighbors_precomputed", NearestNeighbors(n_neighbors=3, radius=0.1, metric="precomputed"), data,
        extra=extra)
    add("local_outlier_factor_precomputed", LocalOutlierFactor(n_neighbors=8, metric="precomputed", novelty=True),
        data, extra=extra)
    # Ensembles pass their members' unsettled rows on.
    neighbours("voting_knn",
               VotingClassifier([("knn", KNeighborsClassifier()), ("lr", LogisticRegression(max_iter=1000))],
                                voting="soft"),
               grid_classes())
    neighbours("one_vs_rest_knn", OneVsRestClassifier(KNeighborsClassifier(n_neighbors=4)), grid_classes())
    neighbours("knn_regressor", KNeighborsRegressor(), diabetes())
    neighbours("knn_regressor_distance", KNeighborsRegressor(n_neighbors=10, weights="distance"), diabetes())
    # Several targets (0.22): a copy per target. 10 neighbours, where numpy's
    # order of summing them matters.
    neighbours("knn_regressor_two_targets", make_pipeline(StandardScaler(), KNeighborsRegressor()), two_targets())
    neighbours("knn_regressor_two_targets_ten", make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=10)),
               two_targets())
    neighbours("knn_regressor_two_targets_distance",
               make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=12, weights="distance")), two_targets())
    neighbours("radius_regressor_two_targets", make_pipeline(StandardScaler(), RadiusNeighborsRegressor(radius=3.0)),
               two_targets(), far=1e4)
    neighbours("radius_regressor_two_targets_distance",
               make_pipeline(StandardScaler(), RadiusNeighborsRegressor(radius=3.0, weights="distance")), two_targets(),
               far=1e4)
    neighbours("knn_regressor_brute_scaled",
               make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=3, weights="distance", algorithm="brute")),
               diabetes())
    neighbours("radius_classifier",
               make_pipeline(StandardScaler(), RadiusNeighborsClassifier(radius=4.0, outlier_label="most_frequent")),
               cancer(), far=1e4)
    neighbours("radius_classifier_distance", RadiusNeighborsClassifier(radius=0.8, weights="distance", outlier_label=2),
               iris(), far=50.0)
    # 0.22: an outlier_label that isn't a class: predict gives it.
    neighbours("radius_classifier_outlier_label", RadiusNeighborsClassifier(radius=0.8, outlier_label=-1),
               iris(), far=50.0)
    neighbours("radius_classifier_outlier_string", make_pipeline(StandardScaler(), RadiusNeighborsClassifier(
        radius=3.0, outlier_label="unknown")), cancer_named(), far=1e4)
    # Several outputs (0.22): each output's outlier label after its classes.
    neighbours("radius_classifier_two_outputs_outlier",
               make_pipeline(StandardScaler(), RadiusNeighborsClassifier(radius=1.0, outlier_label=-1)),
               two_labels(numbers=True), far=1e4)
    neighbours("radius_classifier_two_outputs_outlier_strings",
               make_pipeline(StandardScaler(), RadiusNeighborsClassifier(radius=1.0, outlier_label=["none", "medium"])),
               two_labels(), far=1e4)
    neighbours("radius_regressor", RadiusNeighborsRegressor(radius=0.1), diabetes(), far=5.0)
    neighbours("radius_regressor_distance_manhattan",
               RadiusNeighborsRegressor(radius=0.25, weights="distance", metric="manhattan"), diabetes())
    # LocalOutlierFactor(novelty=True): far rows are outliers.
    neighbours("local_outlier_factor", LocalOutlierFactor(novelty=True), cancer(), far=1e4)
    neighbours("local_outlier_factor_scaled_manhattan",
               make_pipeline(StandardScaler(), LocalOutlierFactor(n_neighbors=10, metric="manhattan", novelty=True,
                                                                  contamination=0.1)),
               cancer(), far=30.0)
    neighbours("local_outlier_factor_cosine", LocalOutlierFactor(n_neighbors=15, metric="cosine", novelty=True),
               diabetes())

    # NearestNeighbors: kneighbors and radius_neighbors (task "neighbors").
    # Every metric, trees and brute force (Euclidean and cosine through
    # BLAS), iris's duplicate rows for points at the same distance, and
    # radii that take a few to a few dozen points.
    neighbours("nearest_neighbors", NearestNeighbors(), iris())
    neighbours("nearest_neighbors_brute_scaled",
               make_pipeline(StandardScaler(), NearestNeighbors(n_neighbors=8, radius=4.0, algorithm="brute")),
               cancer(), far=30.0)
    neighbours("nearest_neighbors_brute_raw", NearestNeighbors(n_neighbors=3, radius=150.0, algorithm="brute"),
               cancer())
    neighbours("nearest_neighbors_cosine", NearestNeighbors(n_neighbors=4, metric="cosine", radius=0.3), diabetes())
    neighbours("nearest_neighbors_manhattan", NearestNeighbors(n_neighbors=6, metric="manhattan", radius=0.5), iris())
    neighbours("nearest_neighbors_minkowski_p3", NearestNeighbors(n_neighbors=5, p=3, radius=0.08), diabetes())
    neighbours("nearest_neighbors_chebyshev", NearestNeighbors(n_neighbors=7, metric="chebyshev"), iris())

    # 0.22: fitted on a sparse matrix (brute force; scikit-learn's sparse
    # distances), the points written densely, and a text pipeline's.
    def sparse_held(name, model, data):
        train, extra = held_out(data)
        add(name, model, train, extra=extra, sparse=True)

    sparse_held("knn_sparse_classifier", KNeighborsClassifier(weights="distance"), sparse_classes())
    sparse_held("knn_sparse_regressor_manhattan", KNeighborsRegressor(n_neighbors=4, metric="manhattan"), sparse_counts())
    sparse_held("radius_sparse_regressor", RadiusNeighborsRegressor(radius=0.6), sparse_counts())
    sparse_held("local_outlier_factor_sparse", LocalOutlierFactor(n_neighbors=10, novelty=True), sparse_counts())
    sparse_held("nearest_neighbors_sparse", NearestNeighbors(n_neighbors=4, radius=0.6), sparse_counts())
    add("knn_tfidf_cosine", make_pipeline(TfidfVectorizer(), KNeighborsClassifier(n_neighbors=5, metric="cosine")),
        messages(), extra=unseen_text)

    # 0.22: fitted and scored on float32 data (scikit-learn computes in float32;
    # the sample is held to float32's precision).
    neighbours("knn_classifier_float32", KNeighborsClassifier(weights="distance"), iris(), float32=True)
    neighbours("knn_regressor_float32", KNeighborsRegressor(n_neighbors=6), diabetes(), float32=True)
    neighbours("nearest_neighbors_float32", NearestNeighbors(n_neighbors=4, radius=0.08), diabetes(), float32=True)

    # Packed arrays (with formats.py's): the stored points as base64.
    neighbours("packed_knn_classifier", make_pipeline(StandardScaler(), KNeighborsClassifier(weights="distance")),
               cancer(), packed=True)
    neighbours("packed_nearest_neighbors", make_pipeline(StandardScaler(), NearestNeighbors(n_neighbors=4, radius=3.0)), cancer(),
               packed=True)

"""Nearest neighbours, NearestCentroid and LocalOutlierFactor."""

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
    cancer, cancer_named, diabetes, grid_classes, halves, held_out, iris, messages, sparse_classes, sparse_counts, stack,
    unseen_text,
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
    # Ensembles pass their members' unsettled rows on.
    neighbours("voting_knn",
               VotingClassifier([("knn", KNeighborsClassifier()), ("lr", LogisticRegression(max_iter=1000))],
                                voting="soft"),
               grid_classes())
    neighbours("one_vs_rest_knn", OneVsRestClassifier(KNeighborsClassifier(n_neighbors=4)), grid_classes())
    neighbours("knn_regressor", KNeighborsRegressor(), diabetes())
    neighbours("knn_regressor_distance", KNeighborsRegressor(n_neighbors=10, weights="distance"), diabetes())
    neighbours("knn_regressor_brute_scaled",
               make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=3, weights="distance", algorithm="brute")),
               diabetes())
    neighbours("radius_classifier",
               make_pipeline(StandardScaler(), RadiusNeighborsClassifier(radius=4.0, outlier_label="most_frequent")),
               cancer(), far=1e4)
    neighbours("radius_classifier_distance", RadiusNeighborsClassifier(radius=0.8, weights="distance", outlier_label=2),
               iris(), far=50.0)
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

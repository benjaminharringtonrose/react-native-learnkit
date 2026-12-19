"""Packed arrays (schema_version 2)."""

from sklearn.ensemble import GradientBoostingRegressor, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .data import cancer, diabetes, messages, unseen_text, with_missing, with_nan


def add_fixtures(add):
    """Packed arrays (schema_version 2)."""
    # Packed arrays (export(..., packed=True), schema_version 2): the same
    # answers from base64 lists. Trees (i32 node indices, f64 thresholds),
    # a coefficient matrix, cluster centres, a TF-IDF's idf and coefficients.
    add("packed_random_forest", RandomForestClassifier(n_estimators=10, max_depth=6, random_state=0), cancer(),
        extra=with_nan, packed=True)
    add("packed_gradient_boosting_regressor",
        GradientBoostingRegressor(n_estimators=10, max_depth=5, random_state=0), diabetes(), packed=True)
    add("packed_hist_gradient_boosting", HistGradientBoostingClassifier(max_iter=20, random_state=0), with_missing(),
        packed=True)
    add("packed_svc", make_pipeline(StandardScaler(), SVC(C=10.0)), cancer(), packed=True)
    add("packed_mlp_classifier",
        make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=300, random_state=0)),
        cancer(), packed=True)
    add("packed_kmeans", KMeans(n_clusters=4, n_init=1, random_state=0), cancer(), packed=True)
    add("packed_tfidf_logistic", make_pipeline(TfidfVectorizer(ngram_range=(1, 2)), LogisticRegression(max_iter=1000)),
        messages(), extra=unseen_text, packed=True)

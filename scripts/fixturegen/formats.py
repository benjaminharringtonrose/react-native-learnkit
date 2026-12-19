"""The format itself: packed arrays (schema_version 2), booleans (0.22)."""

from sklearn.compose import make_column_transformer
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import (
    AdaBoostClassifier, BaggingClassifier, GradientBoostingClassifier, GradientBoostingRegressor,
    HistGradientBoostingClassifier, RandomForestClassifier,
)
from sklearn.linear_model import RidgeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.multioutput import MultiOutputClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .data import cancer, diabetes, flagged, flagged_two, messages, one_class, unseen_text, with_missing, with_nan

NUMBERS = ["tier", "age", "spend", "visits", "ios", "trial"]


def add_fixtures(add):
    """Packed arrays (schema_version 2), booleans (0.22)."""
    # Boolean class labels (schema_version 5: the app gets true and false) and
    # boolean feature values, which the app passes as true and false: as
    # numbers (0 and 1), and as an encoder's categories.
    encoded = make_column_transformer(
        (OneHotEncoder(handle_unknown="ignore"), ["region", "device", "ios"]),
        (OrdinalEncoder(), ["trial"]),
        ("passthrough", ["age", "spend", "visits"]),
    )
    add("boolean_labels_logistic", make_pipeline(encoded, StandardScaler(), LogisticRegression(max_iter=1000)),
        flagged())
    add("boolean_labels_forest", RandomForestClassifier(n_estimators=8, max_depth=5, random_state=0),
        (flagged()[0][NUMBERS], flagged()[1]))
    add("boolean_labels_gradient_boosting", GradientBoostingClassifier(n_estimators=6, max_depth=3, random_state=0),
        (flagged()[0][NUMBERS], flagged()[1]))
    add("boolean_labels_two_outputs",
        make_pipeline(StandardScaler(), MultiOutputClassifier(LogisticRegression(max_iter=1000))),
        (flagged_two()[0][NUMBERS], flagged_two()[1]))
    # Classifiers fitted on one class (0.22), written as a DummyClassifier
    # that gives it: predict, and predict_proba where it is one column of 1.
    for name, model in (
        ("tree", DecisionTreeClassifier(random_state=0)),
        ("forest", RandomForestClassifier(n_estimators=4, random_state=0)),
        ("gaussian_nb", GaussianNB()),
        ("kneighbors", KNeighborsClassifier()),
        ("adaboost", AdaBoostClassifier(n_estimators=3, random_state=0)),
        ("bagging", BaggingClassifier(n_estimators=3, random_state=0)),
        ("hist_gradient_boosting", HistGradientBoostingClassifier(max_iter=5)),
        ("mlp", MLPClassifier(max_iter=20, random_state=0)),
        ("ridge", RidgeClassifier()),
        ("lda", LinearDiscriminantAnalysis()),
    ):
        add(f"one_class_{name}", make_pipeline(StandardScaler(), model), one_class())
    add("boolean_labels_kneighbors_two_outputs", make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=7)),
        (flagged_two()[0][NUMBERS], flagged_two()[1]))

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

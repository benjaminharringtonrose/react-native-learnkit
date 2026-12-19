"""Multi-layer perceptrons."""

from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import cancer, diabetes, iris, two_targets


def add_fixtures(add):
    """Multi-layer perceptrons."""
    # Multi-layer perceptrons (BLAS products, so within the tolerance).
    add("mlp_classifier_relu", MLPClassifier(hidden_layer_sizes=(20, 10), max_iter=500, random_state=0), iris())
    add("mlp_classifier_binary_tanh",
        make_pipeline(StandardScaler(), MLPClassifier(activation="tanh", max_iter=300, random_state=0)), cancer())
    add("mlp_classifier_logistic", MLPClassifier(activation="logistic", max_iter=300, random_state=0), iris())
    add("mlp_classifier_identity", MLPClassifier(activation="identity", max_iter=300, random_state=0), iris())
    add("mlp_regressor_relu",
        make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(50,), max_iter=500, random_state=0)),
        diabetes())
    add("mlp_regressor_two_targets",
        make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(16, 8), activation="tanh", max_iter=500,
                                                     random_state=0)),
        two_targets())

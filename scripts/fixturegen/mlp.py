"""Multi-layer perceptrons."""

from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import cancer, diabetes, iris, two_targets


def add_fixtures(add):
    """Multi-layer perceptrons."""
    # 0.22: fitted and scored on float32 data (scikit-learn computes in float32;
    # the sample is held to float32's precision).
    add("mlp_classifier_float32", make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(16,), max_iter=300, random_state=0)),
        cancer(), float32=True)
    add("mlp_regressor_float32", make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(12, 6), max_iter=500, random_state=0)),
        diabetes(), float32=True)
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

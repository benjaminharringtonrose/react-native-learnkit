"""Kernel SVMs."""

from sklearn.linear_model import SGDOneClassSVM
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, SVR, NuSVC, NuSVR, OneClassSVM

from .data import cancer, diabetes, iris


def add_fixtures(add):
    """Kernel SVMs."""
    # Kernel SVMs (libsvm; BLAS dot products, so within the tolerance).
    # probability=True is deprecated in scikit-learn 1.9 but still fitted.
    add("svc_rbf", SVC(), iris())
    add("svc_rbf_probability", SVC(probability=True, random_state=0), iris())
    add("svc_binary_sigmoid_probability",
        make_pipeline(StandardScaler(), SVC(kernel="sigmoid", gamma=0.01, probability=True, random_state=0)), cancer())
    add("svc_poly_ovo", SVC(kernel="poly", degree=3, coef0=1.0, decision_function_shape="ovo"), iris())
    add("svc_linear_break_ties", SVC(kernel="linear", C=0.5, break_ties=True), iris())
    add("nu_svc", NuSVC(nu=0.3, gamma="auto"), iris())
    add("svr_rbf_scaled", make_pipeline(StandardScaler(), SVR(C=50.0, epsilon=2.0)), diabetes())
    add("nu_svr_poly", NuSVR(kernel="poly", degree=2, coef0=0.5, C=100.0), diabetes())
    add("one_class_svm", make_pipeline(StandardScaler(), OneClassSVM(nu=0.1)), cancer(), extra=lambda X: X.iloc[:3] * 3)
    add("sgd_one_class_svm", make_pipeline(StandardScaler(), SGDOneClassSVM(nu=0.1, random_state=0)), cancer(),
        extra=lambda X: X.iloc[:3] * 3)

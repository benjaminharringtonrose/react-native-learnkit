"""Kernel SVMs."""

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDOneClassSVM
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, SVR, NuSVC, NuSVR, OneClassSVM

from .data import cancer, diabetes, iris, messages, sparse_classes, sparse_counts, unseen_text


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
    # 0.22: fitted on a sparse matrix, as a text pipeline's SVM is (libsvm's
    # sparse build); the app's rows are dense.
    add("svc_sparse_rbf", SVC(gamma=0.5), sparse_classes(), sparse=True)
    add("svc_sparse_poly_probability", SVC(kernel="poly", degree=2, coef0=1.0, probability=True, random_state=0),
        sparse_classes(), sparse=True)
    add("svr_sparse_linear", SVR(kernel="linear", C=10.0), sparse_counts(), sparse=True)
    add("one_class_svm_sparse_sigmoid", OneClassSVM(kernel="sigmoid", gamma=0.1, nu=0.2), sparse_counts(),
        sparse=True)
    add("svc_tfidf_linear", make_pipeline(TfidfVectorizer(), SVC(kernel="linear")), messages(), extra=unseen_text)
    add("nu_svc_tfidf_rbf", make_pipeline(TfidfVectorizer(ngram_range=(1, 2)), NuSVC(nu=0.3)), messages(),
        extra=unseen_text)
    add("sgd_one_class_svm", make_pipeline(StandardScaler(), SGDOneClassSVM(nu=0.1, random_state=0)), cancer(),
        extra=lambda X: X.iloc[:3] * 3)

"""Mixtures, discriminant analysis, density, label propagation, Gaussian processes and covariance
estimators (0.19)."""

import numpy as np
from sklearn.kernel_approximation import AdditiveChi2Sampler
from sklearn.covariance import (
    OAS, EllipticEnvelope, EmpiricalCovariance, GraphicalLasso, GraphicalLassoCV, LedoitWolf, MinCovDet,
    ShrunkCovariance,
)
from sklearn.gaussian_process import GaussianProcessClassifier, GaussianProcessRegressor
from sklearn.gaussian_process.kernels import (
    RBF, ConstantKernel, DotProduct, ExpSineSquared, Matern, PairwiseKernel, RationalQuadratic, WhiteKernel,
)
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
from sklearn.kernel_ridge import KernelRidge
from sklearn.mixture import BayesianGaussianMixture, GaussianMixture
from sklearn.neighbors import KernelDensity
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.multiclass import OneVsRestClassifier
from sklearn.semi_supervised import LabelPropagation, LabelSpreading

from .data import as_arrays, binary_features, cancer, diabetes, iris, iris_named, nudged, places, two_targets, whole_numbers


def add_fixtures(add):
    """Mixtures, discriminant analysis, density, label propagation, Gaussian processes and covariance"""
    # v0.19's probabilistic models.
    for cov in ("full", "tied", "diag", "spherical"):
        add(f"gaussian_mixture_{cov}", GaussianMixture(n_components=3, covariance_type=cov, random_state=0), iris())
        add(f"bayesian_gaussian_mixture_{cov}", BayesianGaussianMixture(
            n_components=4, covariance_type=cov, random_state=0, max_iter=300), iris())
    add("gaussian_mixture_scaled", make_pipeline(StandardScaler(), GaussianMixture(
        n_components=4, random_state=0)), diabetes(), extra=lambda X: X.iloc[:4] * 3)
    add("bayesian_gaussian_mixture_dirichlet_distribution", BayesianGaussianMixture(
        n_components=5, weight_concentration_prior_type="dirichlet_distribution", random_state=0), diabetes())
    add("quadratic_discriminant_analysis", QuadraticDiscriminantAnalysis(), iris())
    add("quadratic_discriminant_analysis_binary", QuadraticDiscriminantAnalysis(reg_param=0.1), cancer())
    add("quadratic_discriminant_analysis_scaled", make_pipeline(StandardScaler(), QuadraticDiscriminantAnalysis(
        reg_param=0.01, priors=[0.5, 0.3, 0.2])), iris_named())
    add("elliptic_envelope", EllipticEnvelope(random_state=0), iris(), extra=lambda X: X.iloc[:4] * 1.5)
    add("elliptic_envelope_scaled", make_pipeline(StandardScaler(), EllipticEnvelope(
        contamination=0.05, support_fraction=0.9, random_state=0)), diabetes())
    for kernel in ("linear", "poly", "rbf", "sigmoid", "cosine", "laplacian"):
        add(f"kernel_ridge_{kernel}", make_pipeline(StandardScaler(), KernelRidge(
            alpha=1.0, kernel=kernel, gamma=0.1 if kernel in ("rbf", "sigmoid", "laplacian") else None)), diabetes())
    add("kernel_ridge_two_targets", KernelRidge(kernel="rbf", gamma=2.0, alpha=0.1), two_targets())
    # 0.22: the chi2 kernels; kernel_params, which a named kernel ignores.
    add("kernel_ridge_chi2", KernelRidge(kernel="chi2", gamma=0.5, alpha=0.1), as_arrays(iris()))
    add("kernel_ridge_additive_chi2", KernelRidge(kernel="additive_chi2", alpha=1.0), as_arrays(iris()))
    add("kernel_ridge_kernel_params", make_pipeline(StandardScaler(), KernelRidge(
        kernel="rbf", gamma=0.1, kernel_params={"gamma": 5.0})), diabetes())
    for kernel in ("gaussian", "tophat", "epanechnikov", "exponential", "linear", "cosine"):
        add(f"kernel_density_{kernel}", KernelDensity(kernel=kernel, bandwidth=0.8), iris(), extra=nudged)
    add("kernel_density_scott_manhattan", KernelDensity(bandwidth="scott", metric="manhattan"), iris())
    # 0.22: haversine (on a map), seuclidean and mahalanobis.
    add("kernel_density_haversine", KernelDensity(bandwidth=0.05, metric="haversine"), places())
    Xi = iris()[0].to_numpy()
    add("kernel_density_seuclidean", KernelDensity(bandwidth=0.9, metric="seuclidean",
                                                   metric_params={"V": Xi.var(axis=0)}), iris())
    add("kernel_density_mahalanobis_epanechnikov", KernelDensity(
        kernel="epanechnikov", bandwidth=2.0, metric="mahalanobis", metric_params={"V": np.cov(Xi.T)}), iris())
    add("kernel_density_minkowski", make_pipeline(StandardScaler(), KernelDensity(
        bandwidth=0.5, metric="minkowski", metric_params={"p": 3})), diabetes())
    # 0.22: the ball tree's other metrics, Minkowski's weights and p below 1.
    add("kernel_density_braycurtis", KernelDensity(bandwidth=0.05, metric="braycurtis"), iris())
    add("kernel_density_canberra_tophat", KernelDensity(kernel="tophat", bandwidth=0.4, metric="canberra"), iris())
    add("kernel_density_jaccard", KernelDensity(bandwidth=0.2, metric="jaccard"), binary_features())
    add("kernel_density_hamming_linear", KernelDensity(kernel="linear", bandwidth=0.47, metric="hamming"),
        binary_features())
    add("kernel_density_weighted_minkowski", KernelDensity(bandwidth=0.6, metric="minkowski",
                                                           metric_params={"p": 2, "w": np.array([1, 2, 0.5, 1.0])}),
        iris())
    add("kernel_density_p_half", KernelDensity(bandwidth=1.5, metric="minkowski", metric_params={"p": 0.5}), iris())
    # Rows far from the data, where scikit-learn's tree loses precision:
    # selfTest() leaves them out and compares the rest.
    add("kernel_density_far_rows", KernelDensity(bandwidth=0.3), iris(), extra=lambda X: X.iloc[:6] * 3)
    add("kernel_density_ball_tree_far_rows", KernelDensity(bandwidth=0.3, algorithm="ball_tree"), iris(),
        extra=lambda X: X.iloc[:6] * 3)
    # Whole-number samples: scored as the doubles the app passes.
    add("gaussian_mixture_whole_numbers", GaussianMixture(n_components=2, random_state=0), whole_numbers())
    add("additive_chi2_sampler_whole_numbers", AdditiveChi2Sampler(), whole_numbers())

    def partly_labelled_iris():
        X, y = iris()
        y = y.copy()
        y[np.random.RandomState(0).rand(len(y)) < 0.6] = -1  # unlabelled
        return X, y

    add("label_propagation", LabelPropagation(), partly_labelled_iris())
    add("label_propagation_knn", LabelPropagation(kernel="knn", n_neighbors=5), partly_labelled_iris(), extra=nudged)
    add("label_spreading", make_pipeline(StandardScaler(), LabelSpreading(gamma=0.5)), partly_labelled_iris())
    add("label_spreading_knn", LabelSpreading(kernel="knn", n_neighbors=6, alpha=0.3), partly_labelled_iris(),
        extra=nudged)

    # v0.19's Gaussian processes, predict(return_std=True) and
    # return_cov=True, and the covariance estimators (mahalanobis).
    def bmi_only(data):
        return data[0][["bmi"]], data[1]

    def few(data, step=5):
        X, y = data
        return X.iloc[::step], (y[::step] if isinstance(y, np.ndarray) else y.iloc[::step])

    add("gaussian_process_regressor", GaussianProcessRegressor(
        ConstantKernel() * RBF() + WhiteKernel(), normalize_y=True, random_state=0), few(diabetes()))
    add("gaussian_process_regressor_default", make_pipeline(StandardScaler(), GaussianProcessRegressor(
        alpha=0.5)), few(diabetes(), 9), extra=lambda X: X.iloc[:4] * 2)
    # Other nu (0.22): through the Bessel function.
    for nu in (0.5, 1.5, 2.5, np.inf, 0.8, 1.2, 4.0):
        name = "inf" if np.isinf(nu) else str(nu).replace(".", "")
        add(f"gaussian_process_matern_{name}", make_pipeline(StandardScaler(), GaussianProcessRegressor(
            ConstantKernel() * Matern(length_scale=np.ones(10), nu=nu) + WhiteKernel(), normalize_y=True,
            random_state=0)), few(diabetes(), 7))
    add("gaussian_process_rational_quadratic", make_pipeline(StandardScaler(), GaussianProcessRegressor(
        RationalQuadratic() + WhiteKernel(), normalize_y=True, random_state=0)), few(diabetes(), 7))
    add("gaussian_process_periodic_dot", make_pipeline(StandardScaler(), GaussianProcessRegressor(
        ExpSineSquared(length_scale=2.0, periodicity=3.0) + ConstantKernel(0.1) * DotProduct() ** 2
        + WhiteKernel(0.5), alpha=0.1, normalize_y=True, optimizer=None)),
        bmi_only(few(diabetes(), 7)))  # periodic in one dimension: positive definite only there
    add("gaussian_process_two_targets", make_pipeline(StandardScaler(), GaussianProcessRegressor(
        RBF() + WhiteKernel(), normalize_y=True, random_state=0)), few(two_targets(), 7))
    add("gaussian_process_classifier", make_pipeline(StandardScaler(), GaussianProcessClassifier(
        1.0 * RBF(), random_state=0)), few(cancer(), 6), packed=True)
    add("gaussian_process_classifier_iris", make_pipeline(StandardScaler(), GaussianProcessClassifier(
        1.0 * RBF(), random_state=0)), few(iris_named(), 2), packed=True)
    add("gaussian_process_classifier_matern", make_pipeline(StandardScaler(), GaussianProcessClassifier(
        Matern(nu=2.5), random_state=0)), few(iris(), 5))
    add("gaussian_process_classifier_matern_07", make_pipeline(StandardScaler(), GaussianProcessClassifier(
        Matern(nu=0.7), random_state=0)), few(cancer(), 6))
    # 0.22: PairwiseKernel (pairwise_kernels' kernels, and their kwargs), and
    # one-vs-one classification (predict only, as in scikit-learn).
    add("gaussian_process_pairwise_laplacian", make_pipeline(StandardScaler(), GaussianProcessRegressor(
        ConstantKernel() * PairwiseKernel(metric="laplacian", gamma=0.1) + WhiteKernel(), normalize_y=True,
        random_state=0)), few(diabetes(), 7))
    add("gaussian_process_pairwise_poly", make_pipeline(StandardScaler(), GaussianProcessRegressor(
        PairwiseKernel(metric="poly", gamma=0.1, pairwise_kernels_kwargs={"degree": 2, "coef0": 1.5})
        + WhiteKernel(), normalize_y=True, optimizer=None)), few(diabetes(), 7))
    add("gaussian_process_pairwise_rbf_chi2", GaussianProcessRegressor(
        PairwiseKernel(metric="rbf", gamma=0.5) + PairwiseKernel(metric="chi2", gamma=0.2) + WhiteKernel(),
        normalize_y=True, random_state=0), as_arrays(few(iris(), 2)))  # chi2: non-negative; numpy (as_arrays)
    add("gaussian_process_classifier_pairwise", make_pipeline(StandardScaler(), GaussianProcessClassifier(
        PairwiseKernel(metric="cosine") * 2.0, random_state=0)), few(cancer(), 6))
    add("gaussian_process_classifier_one_vs_one", make_pipeline(StandardScaler(), GaussianProcessClassifier(
        1.0 * RBF(), multi_class="one_vs_one", random_state=0)), few(iris_named(), 2))
    # Inside a wrapper: the exporter cleans its L_ there too.
    add("gaussian_process_classifier_one_vs_rest", OneVsRestClassifier(GaussianProcessClassifier(
        1.0 * RBF(), random_state=0)), few(iris(), 2))
    add("empirical_covariance", EmpiricalCovariance(), iris(), extra=nudged)
    add("shrunk_covariance", ShrunkCovariance(shrinkage=0.2), diabetes())
    add("ledoit_wolf", make_pipeline(StandardScaler(), LedoitWolf()), diabetes())
    add("oas", OAS(assume_centered=True), iris())
    add("min_cov_det", MinCovDet(random_state=0), iris(), extra=lambda X: X.iloc[:4] * 1.5)
    add("graphical_lasso", make_pipeline(StandardScaler(), GraphicalLasso(alpha=0.2)), diabetes())
    add("graphical_lasso_cv", GraphicalLassoCV(cv=3), iris())

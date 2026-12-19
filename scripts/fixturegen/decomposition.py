"""Projections, decompositions, kernel maps and the solver-based transforms (0.17, 0.18)."""

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.cluster import FeatureAgglomeration
from sklearn.cross_decomposition import CCA, PLSSVD, PLSCanonical, PLSRegression
from sklearn.decomposition import (
    NMF, PCA, DictionaryLearning, FactorAnalysis, FastICA, IncrementalPCA, KernelPCA, LatentDirichletAllocation,
    MiniBatchDictionaryLearning, MiniBatchNMF, MiniBatchSparsePCA, SparseCoder, SparsePCA, TruncatedSVD,
)
from sklearn.manifold import Isomap, LocallyLinearEmbedding
from sklearn.kernel_approximation import (
    AdditiveChi2Sampler, Nystroem, PolynomialCountSketch, RBFSampler, SkewedChi2Sampler,
)
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.random_projection import GaussianRandomProjection, SparseRandomProjection
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression, Ridge, SGDClassifier
from sklearn.neural_network import BernoulliRBM
from sklearn.neighbors import (
    KNeighborsTransformer, NeighborhoodComponentsAnalysis, RadiusNeighborsTransformer,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from .data import as_arrays, cancer, diabetes, held_out, iris, messages, nudged, sparse_counts, two_targets, unseen_text


def add_fixtures(add):
    """Projections, decompositions, kernel maps and the solver-based transforms (0.17, 0.18)."""
    # Projections (within the parity tolerance: BLAS sums in its own order).
    add("pca", PCA(n_components=4), diabetes())
    add("pca_whiten_raw_scale", PCA(n_components=3, whiten=True), cancer())
    add("pca_logistic", make_pipeline(StandardScaler(), PCA(n_components=5), LogisticRegression(max_iter=1000)), cancer())
    add("pca_full_svd_ridge", make_pipeline(PCA(n_components=0.95, svd_solver="full"), Ridge()), diabetes())
    add("incremental_pca", IncrementalPCA(n_components=2, batch_size=50), iris())
    add("truncated_svd", TruncatedSVD(n_components=3, random_state=0), diabetes())
    # 0.22: fitted and scored on float32 data (scikit-learn computes in float32;
    # the sample is held to float32's precision).
    add("pca_float32", PCA(n_components=4), diabetes(), float32=True)
    add("truncated_svd_float32", TruncatedSVD(n_components=3, random_state=0), diabetes(), float32=True)
    add(
        "truncated_svd_in_column_transformer",
        make_pipeline(
            ColumnTransformer([("svd", TruncatedSVD(n_components=2, random_state=0), [0, 1, 2, 3, 4]), ("keep", "passthrough", [5, 6])]),
            Ridge(),
        ),
        diabetes(),
    )

    # v0.17's linear projections (within the tolerance, as PCA).
    add("fast_ica", FastICA(n_components=4, random_state=0), diabetes())
    add("fast_ica_unwhitened", FastICA(n_components=3, whiten=False, random_state=0, max_iter=400), diabetes())
    add("fast_ica_logistic", make_pipeline(StandardScaler(), FastICA(n_components=5, random_state=0),
                                           LogisticRegression(max_iter=1000)), cancer())
    add("factor_analysis", FactorAnalysis(n_components=3, random_state=0), diabetes())
    # score_samples and score (0.22): every component (no noise variance,
    # so scikit-learn inverts the covariance), and after a scaler.
    add("pca_all_components_scaled", make_pipeline(StandardScaler(), PCA()), diabetes())
    add("factor_analysis_scaled", make_pipeline(StandardScaler(), FactorAnalysis(n_components=2, random_state=0)),
        cancer())
    add("factor_analysis_varimax_ridge", make_pipeline(FactorAnalysis(n_components=4, rotation="varimax",
                                                                      random_state=0), Ridge()), diabetes())
    add("gaussian_random_projection", GaussianRandomProjection(n_components=5, random_state=0), diabetes())
    add("sparse_random_projection", SparseRandomProjection(n_components=6, density=0.5, random_state=0),
        cancer())
    add("sparse_random_projection_logistic",
        make_pipeline(StandardScaler(), SparseRandomProjection(n_components=8, random_state=0),
                      LogisticRegression(max_iter=1000)), cancer())
    add("nca_logistic", make_pipeline(StandardScaler(), NeighborhoodComponentsAnalysis(n_components=2, random_state=0),
                                      LogisticRegression(max_iter=1000)), iris())
    add("nca", NeighborhoodComponentsAnalysis(random_state=0, max_iter=30), iris())
    add("pls_svd", PLSSVD(n_components=2), two_targets())
    add("pls_regression", PLSRegression(n_components=3), diabetes())
    add("pls_regression_unscaled", PLSRegression(n_components=2, scale=False), diabetes())
    add("pls_regression_two_targets", PLSRegression(n_components=4), two_targets())
    add("pls_canonical", PLSCanonical(n_components=2), two_targets())
    add("cca", CCA(n_components=1), diabetes())
    add("lda", LinearDiscriminantAnalysis(), iris())
    add("lda_binary", LinearDiscriminantAnalysis(), cancer())
    add("lda_eigen_shrinkage", LinearDiscriminantAnalysis(solver="eigen", shrinkage="auto"), iris())
    add("lda_lsqr", LinearDiscriminantAnalysis(solver="lsqr", shrinkage=0.2), cancer())
    add("lda_then_logistic", make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(n_components=1),
                                           LogisticRegression(max_iter=1000)), iris())
    add("lda_in_column_transformer",
        make_pipeline(ColumnTransformer([("lda", LinearDiscriminantAnalysis(n_components=2), [0, 1, 2, 3])]),
                      LogisticRegression(max_iter=1000)), iris())

    # v0.17's kernel maps and approximations, BernoulliRBM, FeatureAgglomeration.
    add("kernel_pca_rbf", KernelPCA(n_components=3, kernel="rbf", gamma=0.5), iris())
    add("kernel_pca_poly_inverse", KernelPCA(n_components=3, kernel="poly", degree=2, fit_inverse_transform=True),
        iris())
    add("kernel_pca_cosine", KernelPCA(n_components=2, kernel="cosine"), iris())
    add("kernel_pca_sigmoid", KernelPCA(n_components=2, kernel="sigmoid", gamma=0.01), iris())
    add("kernel_pca_linear", KernelPCA(n_components=4, kernel="linear"), diabetes())
    add("kernel_pca_logistic", make_pipeline(StandardScaler(), KernelPCA(n_components=5, kernel="rbf"),
                                             LogisticRegression(max_iter=1000)), cancer())
    add("nystroem", Nystroem(n_components=30, random_state=0), iris())
    # 0.22: kernel_params (gamma, degree and coef0 override them), and the
    # chi2 kernels (non-negative data; chi2's gamma defaults to 1).
    add("nystroem_kernel_params", Nystroem(kernel_params={"gamma": 0.3}, n_components=30, random_state=0), iris())
    add("nystroem_poly_kernel_params", make_pipeline(StandardScaler(), Nystroem(
        kernel="poly", kernel_params={"degree": 2, "coef0": 5.0}, coef0=0.5, n_components=25, random_state=0)),
        diabetes())
    add("nystroem_chi2", Nystroem(kernel="chi2", n_components=30, random_state=0), as_arrays(iris()))
    add("nystroem_additive_chi2", Nystroem(kernel="additive_chi2", n_components=20, random_state=0),
        as_arrays(iris()))
    add("nystroem_poly_ridge", make_pipeline(StandardScaler(), Nystroem(kernel="poly", degree=2, n_components=25,
                                                                        random_state=0), Ridge()), diabetes())
    add("nystroem_laplacian_logistic",
        make_pipeline(StandardScaler(), Nystroem(kernel="laplacian", n_components=40, random_state=0),
                      LogisticRegression(max_iter=1000)), cancer())
    # A nearly singular kernel matrix: the normalization magnifies the
    # kernels' rounding, and the classifier after it sees that.
    add("nystroem_singular_sgd", make_pipeline(StandardScaler(), Nystroem(gamma=0.01, random_state=0),
                                               SGDClassifier(random_state=0)), iris())
    add("rbf_sampler_logistic", make_pipeline(StandardScaler(), RBFSampler(n_components=50, random_state=0),
                                              LogisticRegression(max_iter=1000)), cancer())
    add("skewed_chi2_sampler", SkewedChi2Sampler(n_components=15, skewedness=1.0, random_state=0), iris())
    add("additive_chi2_sampler", AdditiveChi2Sampler(sample_steps=2), iris(),
        extra=lambda X: X.iloc[:3] * 0)
    add("polynomial_count_sketch", PolynomialCountSketch(n_components=50, degree=2, random_state=0), iris())
    add("polynomial_count_sketch_coef0_ridge",
        make_pipeline(StandardScaler(), PolynomialCountSketch(n_components=64, degree=3, coef0=1, gamma=0.5,
                                                              random_state=0), Ridge()), diabetes())
    add("bernoulli_rbm_logistic", make_pipeline(MinMaxScaler(), BernoulliRBM(n_components=10, random_state=0),
                                                LogisticRegression(max_iter=1000)), cancer())
    add("feature_agglomeration", FeatureAgglomeration(n_clusters=4), diabetes())
    add("feature_agglomeration_median", FeatureAgglomeration(n_clusters=6, pooling_func=np.median), cancer())
    add("feature_agglomeration_max_ridge", make_pipeline(FeatureAgglomeration(n_clusters=3, pooling_func=np.max),
                                                         Ridge()), diabetes())

    # v0.18's solver-based transforms, scored row by row (scikit-learn's NMF
    # for one row at a time).
    add("knn_transformer_distance", KNeighborsTransformer(n_neighbors=5), iris(), extra=nudged)
    add("knn_transformer_connectivity_manhattan",
        KNeighborsTransformer(n_neighbors=4, mode="connectivity", metric="manhattan"), diabetes(), extra=nudged)
    add("radius_transformer", RadiusNeighborsTransformer(radius=0.8), iris(), extra=nudged)
    add("radius_transformer_connectivity", make_pipeline(StandardScaler(), RadiusNeighborsTransformer(
        radius=1.0, mode="connectivity")), iris(), extra=nudged)
    # 0.22: fitted on a sparse matrix, the points written densely.
    train, extra = held_out(sparse_counts())
    add("knn_transformer_sparse", KNeighborsTransformer(n_neighbors=4), train, extra=extra, sparse=True)
    add("isomap_sparse", Isomap(n_components=2, n_neighbors=8), train, extra=extra, sparse=True)
    add("kernel_pca_sparse_rbf", KernelPCA(n_components=3, kernel="rbf", gamma=0.5), sparse_counts(), sparse=True)
    add("nystroem_sparse_poly_ridge", make_pipeline(Nystroem(kernel="poly", degree=2, n_components=20, random_state=0),
                                                    Ridge()), sparse_counts(), sparse=True)
    add("isomap", Isomap(n_components=2), iris(), extra=nudged)
    add("isomap_radius", Isomap(n_neighbors=None, radius=1.2, n_components=2), iris(), extra=nudged)
    add("isomap_logistic", make_pipeline(StandardScaler(), Isomap(n_components=3, n_neighbors=10),
                                         LogisticRegression(max_iter=1000)), iris(), extra=nudged)
    add("lle", LocallyLinearEmbedding(n_components=2, n_neighbors=8, random_state=0), iris(), extra=nudged)
    add("lle_modified_ridge", make_pipeline(StandardScaler(), LocallyLinearEmbedding(
        n_components=3, n_neighbors=12, method="modified", random_state=0), Ridge()), diabetes(), extra=nudged)
    add("sparse_pca", SparsePCA(n_components=3, random_state=0), diabetes())
    add("mini_batch_sparse_pca", MiniBatchSparsePCA(n_components=4, random_state=0, max_iter=20), diabetes())
    add("nmf_cd", NMF(n_components=3, random_state=0, max_iter=500), iris())
    add("nmf_cd_shuffle_regularized", NMF(n_components=4, random_state=0, shuffle=True, alpha_W=0.01, l1_ratio=0.5),
        iris())
    add("nmf_mu", NMF(n_components=3, solver="mu", random_state=0, max_iter=400), iris())
    add("nmf_kullback_leibler", NMF(n_components=3, solver="mu", beta_loss="kullback-leibler", random_state=0,
                                    max_iter=400), iris())
    add("nmf_itakura_saito", NMF(n_components=2, solver="mu", beta_loss="itakura-saito", init="nndsvda",
                                 random_state=0, max_iter=300), (iris()[0] + 0.1, iris()[1]))
    add("nmf_beta_1_5", NMF(n_components=3, solver="mu", beta_loss=1.5, init="nndsvda", random_state=0,
                            max_iter=300), iris())
    add("mini_batch_nmf", MiniBatchNMF(n_components=3, random_state=0), iris())
    add("mini_batch_nmf_kl_logistic", make_pipeline(MinMaxScaler(), MiniBatchNMF(
        n_components=4, beta_loss="kullback-leibler", random_state=0), LogisticRegression(max_iter=1000)), cancer())
    add("nmf_counts_logistic", make_pipeline(CountVectorizer(), NMF(n_components=4, random_state=0, max_iter=500),
                                             LogisticRegression(max_iter=1000)), messages(), extra=unseen_text)

    def scaled_diabetes():
        X, y = diabetes()
        return X * 20, y

    atoms = DictionaryLearning(n_components=8, random_state=0, max_iter=20).fit(scaled_diabetes()[0]).components_
    add("sparse_coder_omp", SparseCoder(dictionary=atoms, transform_algorithm="omp", transform_n_nonzero_coefs=3),
        scaled_diabetes())
    add("sparse_coder_threshold", SparseCoder(dictionary=atoms, transform_algorithm="threshold",
                                              transform_alpha=0.5), scaled_diabetes())
    add("sparse_coder_threshold_positive_split", SparseCoder(
        dictionary=atoms, transform_algorithm="threshold", transform_alpha=0.5, positive_code=True,
        split_sign=True), scaled_diabetes())
    add("sparse_coder_lars", SparseCoder(dictionary=atoms, transform_algorithm="lars", transform_n_nonzero_coefs=4),
        scaled_diabetes())
    add("sparse_coder_lasso_lars", SparseCoder(dictionary=atoms, transform_algorithm="lasso_lars",
                                               transform_alpha=0.3), scaled_diabetes())
    add("sparse_coder_lasso_lars_positive", SparseCoder(dictionary=atoms, transform_algorithm="lasso_lars",
                                                        transform_alpha=0.1, positive_code=True), scaled_diabetes())
    add("dictionary_learning", DictionaryLearning(n_components=6, random_state=0, max_iter=30), scaled_diabetes())
    add("dictionary_learning_lasso_lars_ridge", make_pipeline(DictionaryLearning(
        n_components=10, transform_algorithm="lasso_lars", transform_alpha=0.05, random_state=0, max_iter=30),
        Ridge()), scaled_diabetes())
    add("mini_batch_dictionary_learning_lars", MiniBatchDictionaryLearning(
        n_components=12, transform_algorithm="lars", random_state=0, max_iter=5), cancer())
    add("lda_topics", LatentDirichletAllocation(n_components=5, random_state=0), sparse_counts())
    add("lda_topics_messages", make_pipeline(CountVectorizer(), LatentDirichletAllocation(
        n_components=3, random_state=0, learning_method="online"), LogisticRegression(max_iter=1000)), messages(),
        extra=unseen_text)

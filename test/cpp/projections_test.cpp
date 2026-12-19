// Projections, kernel maps, the per-row solvers, the probabilistic models and Gaussian
// processes.

#include "TestSupport.h"

namespace lktest {

void testProjections17() {
  std::printf("v0.17 projections\n");
  // x - mean, / scale, then each map: [[1, 2], [0, -1]] then [[1, 1]] + 10.
  const std::string proj =
      "[{\"type\": \"FastICA\", \"mean\": [1, 2], \"scale\": [2, 1], \"maps\": ["
      "{\"weights\": [[1, 2], [0, -1]], \"offset\": null}, {\"weights\": [[1, 1]], \"offset\": [10]}], "
      "\"inverse\": {\"maps\": [{\"weights\": [[2], [4]], \"offset\": null}]}}]";
  auto ica = pipeline(2, proj, kTransform);
  // (5 - 1) / 2 = 2, (4 - 2) / 1 = 2; [2 + 4, -2] = [6, -2]; 6 - 2 + 10 = 14.
  check(sameValues(runRows(*ica, Method::Transform, {5, 4}), {14}), "a projection's mean, scale and maps");
  check(transformNames(*ica) == std::vector<std::string>{"fastica0"}, "a projection's output names");
  // inverse: [2 * 3, 4 * 3] = [6, 12], * scale [12, 12], + mean [13, 14].
  check(sameValues(runRows(*ica, Method::InverseTransform, {3}), {13, 14}), "a projection's inverse");
  throwsWith([&] { runRows(*ica, Method::Transform, {nan, 1}); }, "NaN", "a projection refuses NaN");

  auto bad = [&](const std::string& fields, const std::string& message, const std::string& what) {
    throwsWith([&] { pipeline(2, "[{\"type\": \"PLSSVD\", " + fields + "}]", kTransform); }, message, what);
  };
  bad("\"maps\": []", "must not be empty", "no maps");
  bad("\"maps\": [{\"weights\": [[1, 2, 3]]}]", "must have 2 values", "weights wider than the input");
  bad("\"maps\": [{\"weights\": [[1, 2]]}, {\"weights\": [[1, 2]]}]", "must have 1 values", "maps that don't chain");
  bad("\"maps\": [{\"weights\": [[1, null]]}]", "must be a finite number", "a missing weight");
  bad("\"scale\": [1, 0], \"maps\": [{\"weights\": [[1, 2]]}]", "must not be 0", "a zero scale");
  bad("\"mean\": [1], \"maps\": [{\"weights\": [[1, 2]]}]", "'steps[0].mean' has 1 values", "a short mean");
  bad("\"maps\": [{\"weights\": [[1, 2]], \"offset\": [1, 2]}]", "'steps[0].maps[0].offset' has 2 values",
      "an offset per output");
  bad("\"maps\": [{\"weights\": [[1, 2]]}], \"inverse\": {\"maps\": [{\"weights\": [[1]]}]}", "must end with 2 outputs",
      "an inverse to the wrong width");

  // LinearDiscriminantAnalysis: a linear classifier with its own
  // predict_log_proba and a transform; before the final step, its transform.
  const std::string classes3 = "\"classes\": [\"a\", \"b\", \"c\"]";
  const std::string lda =
      "{\"type\": \"LinearDiscriminantAnalysis\", \"coef\": [[1, 0], [0, 1], [-800, -800]], \"intercept\": [0, 0, 0], "
      "\"proba\": \"softmax\", \"transform\": {\"mean\": [1, 1], \"scale\": null, \"maps\": [{\"weights\": [[1, "
      "-1]]}]}}";
  auto m = pipeline(2, "[" + lda + "]",
                    "{\"task\": \"classification\", " + classes3 +
                        ", \"methods\": [\"predict\", \"predict_proba\", \"decision_function\", \"transform\"]}");
  check(sameValues(runRows(*m, Method::Transform, {3, 1}), {2}), "LDA transform");
  const std::vector<double> logp = runRows(*m, Method::PredictLogProba, {1, 1});
  check(logp.size() == 3 && logp[2] == std::log(DBL_MIN), "LDA log proba raises 0 to the smallest normal");
  check(std::find(m->methods.begin(), m->methods.end(), "predict_log_proba") != m->methods.end(),
        "LDA offers predict_log_proba");
  auto mid = pipeline(2, "[" + lda + ", {\"type\": \"StandardScaler\", \"mean\": [0], \"scale\": [2]}]", kTransform);
  check(sameValues(runRows(*mid, Method::Transform, {3, 1}), {1}), "LDA before the final step is its transform");
  throwsWith(
      [&] {
        pipeline(2,
                 "[{\"type\": \"LinearDiscriminantAnalysis\", \"coef\": [[1, 0]], \"intercept\": [0], \"proba\": "
                 "\"logistic\", \"transform\": null}, {\"type\": \"StandardScaler\", \"mean\": [0], \"scale\": [1]}]",
                 kTransform);
      },
      "has no transform", "LDA without a transform can't come first");

  // PLSRegression: predict and transform, each a projection.
  const std::string pls =
      "[{\"type\": \"PLSRegression\", \"predict\": {\"mean\": [1, 1], \"maps\": [{\"weights\": [[2, 3], [1, 0]], "
      "\"offset\": [5, 6]}]}, \"transform\": {\"mean\": [1, 1], \"scale\": [2, 2], \"maps\": [{\"weights\": [[1, "
      "1]]}]}}]";
  auto plsTwo = pipeline(2, pls, "{\"task\": \"regression\", \"targets\": 2, \"methods\": [\"predict\"]}");
  // (x - 1) = [1, 2]: [2 + 6 + 5, 1 + 6] = [13, 7].
  check(sameValues(runRows(*plsTwo, Method::Predict, {2, 3}), {13, 7}), "PLS predicts each target");
  throwsWith([&] { pipeline(2, pls, "{\"task\": \"regression\", \"methods\": [\"predict\"]}"); },
             "'output.targets' is 1 but the model predicts 2", "PLS targets must agree");
}

// Gaussian processes, predict_std and predict_cov, and the covariance
// estimators' mahalanobis (0.19 part 2).
void testGaussianProcess19() {
  std::printf("v0.19 Gaussian processes\n");
  const std::string regression = "{\"task\": \"regression\", \"methods\": [\"predict\"]}";
  // One point at 0; k = RBF(1) + White(0.5); L = [[2]] (K + alpha = 4);
  // alpha = [[1]]; y = 2 * f + 10.
  auto gpr = [&](const std::string& kernel, const std::string& L, const std::string& alpha) {
    return pipeline(1,
                    "[{\"type\": \"GaussianProcessRegressor\", \"kernel\": " + kernel +
                        ", \"points\": [[0]], \"alpha\": " + alpha + ", \"L\": " + L +
                        ", \"y_mean\": [10], \"y_std\": [2]}]",
                    regression);
  };
  const std::string kernel =
      "{\"kind\": \"sum\", \"k1\": {\"kind\": \"rbf\", \"length_scale\": [1]}, \"k2\": {\"kind\": \"white\", "
      "\"noise_level\": 0.5}}";
  auto m = gpr(kernel, "[[2]]", "[[1]]");
  const double e = std::exp(-0.5);
  check(nearValues(runRows(*m, Method::Predict, {0, 1}), {12, 2 * e + 10}),
        "GaussianProcessRegressor: predict (no white noise between a row and a point)");
  check(m->methods == std::vector<std::string>{"predict", "predict_std", "predict_cov", "score"},
        "GaussianProcessRegressor: the runtime adds predict_std and predict_cov");
  check(nearValues(runRows(*m, Method::PredictStd, {0}), {std::sqrt(5.0)}),
        "GaussianProcessRegressor: predict_std = sqrt((k(x, x) - |L^-1 k|^2) * y_std^2)");
  const std::vector<double> X = {0, 1};
  check(nearValues(runPacked(*m, Method::PredictCov, X.data(), 2), {5, 3 * e, 3 * e, 6 - std::exp(-1.0)}),
        "GaussianProcessRegressor: predict_cov pairs the rows (white noise on the diagonal only)");
  std::vector<double> out(4);
  throwsWith([&] { run(*m, Method::PredictCov, X.data(), 2, out.data()); }, "",
             "run() refuses predict_cov, which pairs rows");
  throwsWith([&] { gpr("{\"kind\": \"laplacian\"}", "[[2]]", "[[1]]"); }, "kind' must be sum, product",
             "an unknown kernel kind");
  throwsWith([&] { gpr("{\"kind\": \"pairwise\", \"metric\": \"precomputed\", \"gamma\": 1, \"degree\": 3, "
                       "\"coef0\": 1}", "[[2]]", "[[1]]"); },
             "kernel.metric' must be linear, poly, rbf", "a pairwise kernel's unknown metric");
  {
    // PairwiseKernel (0.22): laplacian, exp(-gamma |x - y|).
    auto m = gpr("{\"kind\": \"pairwise\", \"metric\": \"laplacian\", \"gamma\": 0.5, \"degree\": 3, "
                 "\"coef0\": 1}", "[[2]]", "[[1]]");
    check(std::fabs(runRows(*m, Method::Predict, {4})[0] - (2 * std::exp(-2.0) + 10)) < 1e-12, "a pairwise laplacian kernel");
  }
  // Matern with other nu (0.22): the Bessel function, against scikit-learn's
  // kernel (scipy's kv); at distance 0, the eps scikit-learn adds.
  auto matern = gpr("{\"kind\": \"matern\", \"length_scale\": [1], \"nu\": 1}", "[[2]]", "[[1]]");
  check(nearValues(runRows(*matern, Method::Predict, {0, 1}), {10 + 2 * 1.0, 10 + 2 * 0.4443425236322361}),
        "Matern nu=1 through the Bessel function");
  throwsWith([&] { gpr("{\"kind\": \"matern\", \"length_scale\": [1], \"nu\": 101}", "[[2]]", "[[1]]"); },
             "must be a positive number up to 100", "Matern's nu above 100");
  throwsWith([&] { gpr("{\"kind\": \"matern\", \"length_scale\": [1], \"nu\": 0}", "[[2]]", "[[1]]"); },
             "must be a positive number up to 100", "Matern's nu of 0");
  throwsWith([&] { gpr("{\"kind\": \"rbf\", \"length_scale\": [1, 1]}", "[[2]]", "[[1]]"); },
             "1 value or 1 (one per column)", "RBF's length scales per column");
  throwsWith([&] { gpr(kernel, "[[2, 0]]", "[[1]]"); }, "must have 1 values (row i: i + 1)",
             "L's rows are its lower triangle");
  throwsWith([&] { gpr(kernel, "[[0]]", "[[1]]"); }, "(the diagonal) must not be 0", "L's diagonal");
  throwsWith([&] { gpr(kernel, "[[2]]", "[1]"); }, "must be an array of 1 rows", "alpha per point");
  std::string deep = "{\"kind\": \"constant\", \"constant_value\": 1}";
  for (int i = 0; i < 40; ++i) deep = "{\"kind\": \"exponentiation\", \"exponent\": 1, \"kernel\": " + deep + "}";
  throwsWith([&] { gpr(deep, "[[2]]", "[[1]]"); }, "nests kernels more than 32 deep", "a kernel nested too deep");
  // The other kernels at distance 1 from the point (length scale 1).
  auto at1 = [&](const std::string& k) {
    return (runRows(*gpr(k, "[[2]]", "[[1]]"), Method::Predict, {1})[0] - 10) / 2;
  };
  const double r3 = std::sqrt(3.0), r5 = std::sqrt(5.0);
  check(nearValues({at1("{\"kind\": \"matern\", \"length_scale\": [1], \"nu\": 0.5}"),
                    at1("{\"kind\": \"matern\", \"length_scale\": [1], \"nu\": 1.5}"),
                    at1("{\"kind\": \"matern\", \"length_scale\": [1], \"nu\": 2.5}"),
                    at1("{\"kind\": \"matern\", \"length_scale\": [1], \"nu\": null}"),
                    at1("{\"kind\": \"rational_quadratic\", \"length_scale\": [1], \"alpha\": 2}"),
                    at1("{\"kind\": \"exp_sine_squared\", \"length_scale\": [1], \"periodicity\": 4}"),
                    at1("{\"kind\": \"dot_product\", \"sigma_0\": 2}"),
                    at1("{\"kind\": \"product\", \"k1\": {\"kind\": \"constant\", \"constant_value\": 3}, \"k2\": "
                        "{\"kind\": \"exponentiation\", \"exponent\": 2, \"kernel\": {\"kind\": \"rbf\", "
                        "\"length_scale\": [1]}}}")},
                   {std::exp(-1.0), (1 + r3) * std::exp(-r3), (1 + r5 + 5.0 / 3) * std::exp(-r5), e,
                    std::pow(1.25, -2.0), std::exp(-2 * 0.5), 4, 3 * std::exp(-1.0)},
                   1e-12),
        "GP kernels: Matern 0.5, 1.5, 2.5, inf, RationalQuadratic, ExpSineSquared, DotProduct, product, power");

  // GaussianProcessClassifier: f = 0.
  auto gpc = [&](const std::string& estimators) {
    return pipeline(
        1, "[{\"type\": \"GaussianProcessClassifier\", \"estimators\": " + estimators + "}]",
        "{\"task\": \"classification\", \"methods\": [\"predict\", \"predict_proba\"], \"classes\": [0, 1]}");
  };
  const std::string laplace =
      "{\"kernel\": {\"kind\": \"rbf\", \"length_scale\": [1]}, \"points\": [[0]], \"f_weights\": [0], "
      "\"W_sr\": [0.5], \"L\": [[1.25]]}";
  auto c = gpc("[" + laplace + "]");
  // scikit-learn's five coefficients sum to 0.99999999, not 1.
  const double half = 0.5 * (-1854.8214151 + 3516.89893646 + 221.29346712 + 128.12323805 + -2010.49422654);
  check(nearValues(runRows(*c, Method::PredictProba, {0.3}), {1 - half, half}, 1e-12) &&
            sameValues(runRows(*c, Method::Predict, {0.3}), {0}),
        "GaussianProcessClassifier: f = 0 gives half the coefficients' sum");
  throwsWith([&] { gpc("[" + laplace + ", " + laplace + "]"); }, "must have 1 entries for 2 classes",
             "GaussianProcessClassifier's binary models");

  // The covariance estimators, EllipticEnvelope and BayesianRidge's std.
  auto cov = pipeline(1, "[{\"type\": \"LedoitWolf\", \"location\": [1], \"precision\": [[4]]}]",
                      "{\"task\": \"covariance\", \"methods\": [\"mahalanobis\"]}");
  check(nearValues(runRows(*cov, Method::Mahalanobis, {2, 0.5}), {4, 1}), "LedoitWolf: mahalanobis");
  auto envelope = pipeline(1,
                           "[{\"type\": \"EllipticEnvelope\", \"location\": [1], \"precision\": [[4]], "
                           "\"offset\": -2}]",
                           "{\"task\": \"anomaly_detection\", \"methods\": [\"predict\", \"mahalanobis\"]}");
  check(nearValues(runRows(*envelope, Method::Mahalanobis, {2}), {4}), "EllipticEnvelope: mahalanobis");
  auto bayes = [&](const std::string& std) {
    return pipeline(1, "[{\"type\": \"BayesianRidge\", \"coef\": [2], \"intercept\": 1, \"std\": " + std + "}]",
                    regression);
  };
  auto b = bayes("{\"sigma\": [[0.5]], \"alpha\": 4, \"columns\": null, \"center\": [1]}");
  check(nearValues(runRows(*b, Method::PredictStd, {3}), {1.5}) &&
            b->methods == std::vector<std::string>{"predict", "predict_std", "score"},
        "BayesianRidge: predict_std = sqrt(xs sigma xs + 1 / alpha), xs centred");
  check(bayes("null")->methods == std::vector<std::string>{"predict", "score"},
        "BayesianRidge without std: predict only");
  throwsWith([&] { bayes("{\"sigma\": [[0.5]], \"alpha\": 0, \"columns\": null, \"center\": null}"); },
             "alpha' must be a positive number", "BayesianRidge's std alpha");
}

void testProbabilistic19() {
  std::printf("v0.19 probabilistic models\n");
  const double logHalf = std::log(0.5);
  const double logRoot2Pi = 0.5 * std::log(2 * 3.14159265358979323846);
  // GaussianMixture: unit components at 0 and 4, equal weights, in each
  // covariance layout.
  const std::string mixture =
      "{\"task\": \"clustering\", \"methods\": [\"predict\", \"predict_proba\", \"score_samples\"]}";
  auto gmm = [&](const std::string& cov, const std::string& chol) {
    return pipeline(1,
                    "[{\"type\": \"GaussianMixture\", \"covariance_type\": \"" + cov +
                        "\", \"means\": [[0], [4]], \"precisions_cholesky\": " + chol + ", \"log_weights\": [" +
                        std::to_string(logHalf) + ", " + std::to_string(logHalf) + "]}]",
                    mixture);
  };
  for (const auto& [cov, chol] : std::vector<std::pair<std::string, std::string>>{
           {"full", "[[[1]], [[1]]]"}, {"tied", "[[1]]"}, {"diag", "[[1], [1]]"}, {"spherical", "[1, 1]"}}) {
    auto m = gmm(cov, chol);
    check(sameValues(runRows(*m, Method::Predict, {0, 3, 2}), {0, 1, 0}), "GaussianMixture " + cov + ": predict");
    const double p0 = 1 / (1 + std::exp(-8.0));
    check(nearValues(runRows(*m, Method::PredictProba, {0, 2}), {p0, 1 - p0, 0.5, 0.5}),
          "GaussianMixture " + cov + ": predict_proba");
    const double lw = std::stod(std::to_string(logHalf));
    check(nearValues(runRows(*m, Method::ScoreSamples, {2}), {-logRoot2Pi - 2 + lw + std::log(2.0)}),
          "GaussianMixture " + cov + ": score_samples");
  }
  throwsWith([&] { gmm("block", "[1, 1]"); }, "must be full, tied, diag or spherical",
             "GaussianMixture's unknown covariance_type");
  throwsWith([&] { gmm("spherical", "[1, -1]"); }, "positive diagonal", "GaussianMixture's precision factor");
  throwsWith([&] { gmm("full", "[[[1]]]"); }, "2 matrices", "GaussianMixture's precisions per component");

  // QuadraticDiscriminantAnalysis: unit classes at 0 and 2.
  const std::string binary =
      "{\"task\": \"classification\", \"methods\": [\"predict\", \"predict_proba\", \"decision_function\"], "
      "\"classes\": [0, 1]}";
  auto qda = [&](const std::string& scalings) {
    return pipeline(1,
                    "[{\"type\": \"QuadraticDiscriminantAnalysis\", \"means\": [[0], [2]], "
                    "\"rotations\": [[[1]], [[1]]], \"scalings\": " +
                        scalings + ", \"priors\": [0.5, 0.5]}]",
                    binary);
  };
  auto q = qda("[[1], [1]]");
  check(nearValues(runRows(*q, Method::DecisionFunction, {0, 1.5}), {-2, 1}),
        "QuadraticDiscriminantAnalysis: decision_function");
  check(sameValues(runRows(*q, Method::Predict, {0, 1.5}), {0, 1}), "QuadraticDiscriminantAnalysis: predict");
  check(nearValues(runRows(*q, Method::PredictProba, {1}), {0.5, 0.5}), "QuadraticDiscriminantAnalysis: predict_proba");
  check(nearValues(runRows(*q, Method::PredictLogProba, {1}), {logHalf, logHalf}),
        "QuadraticDiscriminantAnalysis: predict_log_proba");
  throwsWith([&] { qda("[[0], [1]]"); }, "must be a positive number", "QuadraticDiscriminantAnalysis's scalings");

  // EllipticEnvelope: squared Mahalanobis distance 4 (x - 1)^2.
  auto envelope = pipeline(1,
                           "[{\"type\": \"EllipticEnvelope\", \"location\": [1], \"precision\": [[4]], "
                           "\"offset\": -2}]",
                           "{\"task\": \"anomaly_detection\", \"methods\": [\"predict\", \"decision_function\", "
                           "\"score_samples\"]}");
  check(nearValues(runRows(*envelope, Method::ScoreSamples, {2, 1.5}), {-4, -1}), "EllipticEnvelope: score_samples");
  check(nearValues(runRows(*envelope, Method::DecisionFunction, {2, 1.5}), {-2, 1}),
        "EllipticEnvelope: decision_function");
  check(sameValues(runRows(*envelope, Method::Predict, {2, 1.5}), {-1, 1}), "EllipticEnvelope: predict");

  // KernelRidge, linear: x * 1 * 1 + x * 2 * 0.5 = 2x.
  const std::string regression = "{\"task\": \"regression\", \"methods\": [\"predict\"]}";
  auto ridge = [&](const std::string& dual) {
    return pipeline(1,
                    "[{\"type\": \"KernelRidge\", \"kernel\": \"linear\", \"gamma\": 1, \"degree\": 3, \"coef0\": 1, "
                    "\"points\": [[1], [2]], \"dual_coef\": " +
                        dual + "}]",
                    regression);
  };
  check(nearValues(runRows(*ridge("[[1], [0.5]]"), Method::Predict, {3}), {6}), "KernelRidge: K(x, points) @ dual");
  throwsWith([&] { ridge("[1, 0.5]"); }, "array of rows", "KernelRidge's dual_coef");

  // KernelDensity: one point at 0, bandwidth 1.
  auto density = [&](const std::string& kernel) {
    return pipeline(1,
                    "[{\"type\": \"KernelDensity\", \"kernel\": \"" + kernel +
                        "\", \"bandwidth\": 1, \"metric\": \"euclidean\", \"points\": [[0]], \"weights\": null}]",
                    "{\"task\": \"density\", \"methods\": [\"score_samples\"]}");
  };
  check(nearValues(runRows(*density("gaussian"), Method::ScoreSamples, {0}), {-logRoot2Pi}),
        "KernelDensity: the gaussian's log norm");
  const std::vector<double> outside = runRows(*density("tophat"), Method::ScoreSamples, {2, 0});
  check(outside[0] == -std::numeric_limits<double>::infinity() && nearValues({outside[1]}, {std::log(0.5)}),
        "KernelDensity: tophat");
  throwsWith([&] { density("triangle"); }, "must be gaussian, tophat", "KernelDensity's unknown kernel");
  throwsWith(
      [&] {
        pipeline(1,
                 "[{\"type\": \"KernelDensity\", \"kernel\": \"gaussian\", \"bandwidth\": 1, "
                 "\"metric\": \"euclidean\", \"points\": [[0]], \"weights\": [-1]}]",
                 "{\"task\": \"density\", \"methods\": [\"score_samples\"]}");
      },
      "must be a finite number from 0", "KernelDensity's weights");
  throwsWith(
      [&] {
        pipeline(1,
                 "[{\"type\": \"KernelDensity\", \"kernel\": \"gaussian\", \"bandwidth\": 1, "
                 "\"metric\": \"euclidean\", \"points\": [[0]], \"weights\": null}]",
                 "{\"task\": \"clustering\", \"methods\": [\"score_samples\"]}");
      },
      "is for density", "KernelDensity needs the density task");

  // LabelSpreading, knn: points 0 and 1 (one class each) and 10.
  auto spreading = [&](const std::string& kernel) {
    return pipeline(1,
                    "[{\"type\": \"LabelSpreading\", \"kernel\": \"" + kernel +
                        "\", \"points\": [[0], [1], [10]], \"metric\": \"euclidean\", \"n_neighbors\": 2, "
                        "\"label_distributions\": [[1, 0], [0, 1], [0, 1]]}]",
                    "{\"task\": \"classification\", \"methods\": [\"predict\", \"predict_proba\"], "
                    "\"classes\": [0, 1]}");
  };
  auto knn = spreading("knn");
  check(nearValues(runRows(*knn, Method::PredictProba, {0.2, 9}), {0.5, 0.5, 0, 1}),
        "LabelSpreading knn: the neighbours' distributions");
  check(sameValues(runRows(*knn, Method::Predict, {0.2, 9}), {0, 1}), "LabelSpreading knn: predict");
  throwsWith([&] { spreading("poly"); }, "must be rbf or knn", "LabelSpreading's unknown kernel");
}

void testSolvers18() {
  std::printf("v0.18 solvers and neighbour transforms\n");
  // The neighbour graphs: points 0, 1 and 3.
  const std::string points = "\"points\": [[0], [1], [3]], \"metric\": \"euclidean\", ";
  auto graph = [&](const std::string& fields) {
    return pipeline(1, "[{\"type\": \"KNeighborsTransformer\", " + points + fields + "}]", kTransform);
  };
  check(nearValues(runRows(*graph("\"n_neighbors\": 2, \"mode\": \"distance\""), Method::Transform, {0.9}),
                   {0.9, 0.1, 0}),
        "KNeighborsTransformer: the distances at the neighbours");
  check(sameValues(runRows(*graph("\"n_neighbors\": 2, \"mode\": \"connectivity\""), Method::Transform, {0.9}),
                   {1, 1, 0}),
        "KNeighborsTransformer: connectivity");
  auto radius = pipeline(1,
                         "[{\"type\": \"RadiusNeighborsTransformer\", " + points +
                             "\"n_neighbors\": null, \"radius\": 1.5, \"mode\": \"distance\"}]",
                         kTransform);
  check(sameValues(runRows(*radius, Method::Transform, {2}), {0, 1, 1}), "RadiusNeighborsTransformer");
  throwsWith([&] { graph("\"n_neighbors\": 2, \"mode\": \"binary\""); }, "must be 'distance' or 'connectivity'",
             "a graph's unknown mode");
  throwsWith([&] { graph("\"n_neighbors\": 4, \"mode\": \"distance\""); }, "n_neighbors",
             "more neighbours than points");

  // Isomap: points 0 and 2, one neighbour; G = geodesic + d, then -G^2 / 2.
  const std::string iso =
      "\"type\": \"Isomap\", \"points\": [[0], [2]], \"metric\": \"euclidean\", \"n_neighbors\": 1, "
      "\"maps\": [{\"weights\": [[1, 0], [0, 1]], \"offset\": null}], ";
  auto isomap = pipeline(1, "[{" + iso + "\"geodesic\": [[0, 2], [2, 0]]}]", kTransform);
  check(nearValues(runRows(*isomap, Method::Transform, {0.5}), {-0.125, -3.125}), "Isomap: geodesic, then -G^2 / 2");
  throwsWith([&] { pipeline(1, "[{" + iso + "\"geodesic\": [[0, 2]]}]", kTransform); }, "must have 2 rows",
             "Isomap's geodesic must have a row per point");
  throwsWith([&] { pipeline(1, "[{" + iso + "\"geodesic\": [[0, -2], [2, 0]]}]", kTransform); }, "none below 0",
             "Isomap's geodesic distances");

  // LocallyLinearEmbedding: x = 1 between points 0 and 2 weighs each 0.5.
  const std::string lle =
      "\"type\": \"LocallyLinearEmbedding\", \"points\": [[0], [2]], \"metric\": \"euclidean\", \"n_neighbors\": 2, ";
  auto embed = pipeline(1, "[{" + lle + "\"reg\": 0.001, \"embedding\": [[0], [10]]}]", kTransform);
  check(nearValues(runRows(*embed, Method::Transform, {1}), {5}), "LocallyLinearEmbedding: barycentre weights");
  throwsWith([&] { pipeline(1, "[{" + lle + "\"reg\": 0, \"embedding\": [[0], [10]]}]", kTransform); },
             "must be a finite number above 0", "LocallyLinearEmbedding's reg");
  throwsWith([&] { pipeline(1, "[{" + lle + "\"reg\": 0.001, \"embedding\": [[0]]}]", kTransform); }, "a row per point",
             "LocallyLinearEmbedding's embedding");

  // NMF with H = I: W is x.
  const std::string nmfFields =
      "\"components\": [[1, 0], [0, 1]], \"beta_loss\": 2, \"tol\": 0.0001, \"max_iter\": 200, \"l1_reg\": 0, "
      "\"l2_reg\": 0, ";
  auto cd = pipeline(2, "[{\"type\": \"NMF\", " + nmfFields + "\"solver\": \"cd\"}]", kTransform);
  check(sameValues(runRows(*cd, Method::Transform, {2, 3}), {2, 3}), "NMF cd");
  check(sameValues(runRows(*cd, Method::InverseTransform, {2, 3}), {2, 3}), "NMF inverse: W @ H");
  throwsWith([&] { runRows(*cd, Method::Transform, {-1, 3}); }, "no negative values", "NMF refuses negatives");
  auto mu = pipeline(2, "[{\"type\": \"NMF\", " + nmfFields + "\"solver\": \"mu\"}]", kTransform);
  check(nearValues(runRows(*mu, Method::Transform, {2, 3}), {2, 3}), "NMF mu");
  auto mini = pipeline(2, "[{\"type\": \"MiniBatchNMF\", " + nmfFields + "\"solver\": null}]", kTransform);
  check(nearValues(runRows(*mini, Method::Transform, {2, 3}), {2, 3}), "MiniBatchNMF");
  throwsWith([&] { pipeline(2, "[{\"type\": \"NMF\", " + nmfFields + "\"solver\": \"pg\"}]", kTransform); },
             "must be 'cd' or 'mu'", "NMF's unknown solver");
  throwsWith(
      [&] {
        pipeline(2, "[{\"type\": \"NMF\", " + nmfFields + "\"solver\": \"cd\", \"permutations\": [[0, 0]]}]",
                 kTransform);
      },
      "an order for each", "NMF's permutations, one per iteration");
  throwsWith(
      [&] {
        pipeline(2,
                 "[{\"type\": \"NMF\", \"components\": [[1, -1]], \"beta_loss\": 2, \"tol\": 0, \"max_iter\": 1, "
                 "\"l1_reg\": 0, \"l2_reg\": 0, \"solver\": \"cd\"}]",
                 kTransform);
      },
      "no negative values", "NMF's components");

  // Sparse coding on the identity dictionary: x = [2, -3].
  auto coder = [&](const std::string& fields) {
    return pipeline(
        2, "[{\"type\": \"SparseCoder\", \"dictionary\": [[1, 0], [0, 1]], \"positive\": false, " + fields + "}]",
        kTransform);
  };
  check(sameValues(runRows(*coder("\"algorithm\": \"threshold\", \"alpha\": 0.5, \"split_sign\": false"),
                           Method::Transform, {2, -0.3}),
                   {1.5, 0}),
        "SparseCoder threshold");
  auto split = coder("\"algorithm\": \"threshold\", \"alpha\": 0.5, \"split_sign\": true");
  check(sameValues(runRows(*split, Method::Transform, {2, -3}), {1.5, 0, 0, 2.5}), "split_sign");
  check(sameValues(runRows(*split, Method::InverseTransform, {1.5, 0, 0, 2.5}), {1.5, -2.5}), "split_sign inverse");
  check(nearValues(runRows(*coder("\"algorithm\": \"omp\", \"n_nonzero_coefs\": 1, \"split_sign\": false"),
                           Method::Transform, {2, -3}),
                   {0, -3}),
        "OMP takes the most correlated atom");
  check(nearValues(runRows(*coder("\"algorithm\": \"lars\", \"n_nonzero_coefs\": 1, \"split_sign\": false"),
                           Method::Transform, {2, -3}),
                   {0, -1}),
        "LARS: one step to where the next atom is as correlated");
  // The lasso on an orthonormal dictionary soft-thresholds at alpha.
  check(nearValues(runRows(*coder("\"algorithm\": \"lasso_lars\", \"alpha\": 1, \"max_iter\": 1000, "
                                  "\"split_sign\": false"),
                           Method::Transform, {2, -3}),
                   {1, -2}),
        "lasso LARS");
  throwsWith([&] { coder("\"algorithm\": \"lasso_cd\", \"alpha\": 1, \"split_sign\": false"); },
             "must be 'threshold', 'omp', 'lars' or 'lasso_lars'", "lasso_cd is refused");
  throwsWith([&] { coder("\"algorithm\": \"omp\", \"n_nonzero_coefs\": 3, \"split_sign\": false"); }, "n_nonzero_coefs",
             "more atoms than the dictionary has");
  throwsWith(
      [&] {
        pipeline(2,
                 "[{\"type\": \"SparseCoder\", \"dictionary\": [[1, 0]], \"positive\": true, \"algorithm\": \"omp\", "
                 "\"n_nonzero_coefs\": 1, \"split_sign\": false}]",
                 kTransform);
      },
      "is not available with 'omp'", "positive OMP");

  // LatentDirichletAllocation: two equal topics share the document.
  const std::string lda =
      "\"type\": \"LatentDirichletAllocation\", \"exp_dirichlet_component\": [[0.5, 0.5], [0.5, 0.5]], "
      "\"max_doc_update_iter\": 100, \"mean_change_tol\": 0.001, ";
  auto topics = pipeline(2, "[{" + lda + "\"doc_topic_prior\": 0.5}]", kTransform);
  check(nearValues(runRows(*topics, Method::Transform, {3, 1}), {0.5, 0.5}), "LatentDirichletAllocation");
  check(nearValues(runRows(*topics, Method::Transform, {0, 0}), {0.5, 0.5}), "an empty document");
  throwsWith([&] { runRows(*topics, Method::Transform, {-1, 1}); }, "no negative values", "LDA refuses negatives");
  throwsWith([&] { pipeline(2, "[{" + lda + "\"doc_topic_prior\": 0}]", kTransform); }, "must be above 0",
             "LDA's doc_topic_prior");
}

void testKernels17() {
  std::printf("v0.17 kernels\n");
  // KernelPCA, linear kernel on points [1, 0] and [0, 2], centred, then a map.
  const std::string kpca =
      "[{\"type\": \"KernelPCA\", \"kernel\": \"linear\", \"gamma\": 1, \"degree\": 3, \"coef0\": 1, "
      "\"points\": [[1, 0], [0, 2]], \"center\": {\"fit_rows\": [0.5, 2], \"fit_all\": 1}, "
      "\"maps\": [{\"weights\": [[1, -1]], \"offset\": null}], \"inverse\": null}]";
  auto k = pipeline(2, kpca, kTransform);
  // K = [3, 2]; mean 2.5: [3 - 0.5 - 2.5 + 1, 2 - 2 - 2.5 + 1] = [1, -1.5]; 1 + 1.5.
  check(sameValues(runRows(*k, Method::Transform, {3, 1}), {2.5}), "KernelPCA: kernel, centring, map");
  auto kernelError = [&](const std::string& fields, const std::string& message, const std::string& what) {
    throwsWith([&] { pipeline(2, "[{\"type\": \"Nystroem\", " + fields + "}]", kTransform); }, message, what);
  };
  const std::string params = "\"gamma\": 1, \"degree\": 3, \"coef0\": 1, ";
  kernelError("\"kernel\": \"precomputed\", " + params + "\"points\": [[1, 0]], \"maps\": [{\"weights\": [[1]]}]",
              "must be linear, poly, rbf, sigmoid, cosine, laplacian, chi2 or additive_chi2", "an unknown kernel");
  kernelError("\"kernel\": \"chi2\", " + params + "\"points\": [[1, -1]], \"maps\": [{\"weights\": [[1]]}]",
              "'steps[0].points' must hold numbers of at least 0 for the chi2 kernel", "a negative chi2 point");
  {
    // chi2 (0.22): exp(gamma * -sum (x - p)^2 / (x + p)), skipping x + p = 0.
    auto m = pipeline(2,
                      "[{\"type\": \"Nystroem\", \"kernel\": \"chi2\", \"gamma\": 0.5, \"degree\": 3, \"coef0\": 1, "
                      "\"points\": [[1, 0]], \"maps\": [{\"weights\": [[1]], \"offset\": null}]}]",
                      kTransform);
    check(sameValues(runRows(*m, Method::Transform, {3, 0}), {std::exp(0.5 * -(4.0 / 4))}), "the chi2 kernel");
    throwsWith([&] { runRows(*m, Method::Transform, {3, -1}); }, "column 2 is negative", "a negative chi2 input");
  }
  kernelError("\"kernel\": \"rbf\", " + params + "\"points\": [[1, 0, 2]], \"maps\": [{\"weights\": [[1]]}]",
              "must have 2 values", "points of the wrong width");
  kernelError("\"kernel\": \"rbf\", " + params + "\"points\": [[1, 0]], \"maps\": [{\"weights\": [[1, 2]]}]",
              "must have 1 values", "a map wider than the points");
  kernelError(
      "\"kernel\": \"rbf\", \"gamma\": null, \"degree\": 3, \"coef0\": 1, \"points\": [[1, 0]], "
      "\"maps\": [{\"weights\": [[1]]}]",
      "must be a finite number", "a missing gamma");
  auto rbf = pipeline(2,
                      "[{\"type\": \"Nystroem\", \"kernel\": \"rbf\", " + params +
                          "\"points\": [[1, 0]], \"maps\": [{\"weights\": [[2]]}]}]",
                      kTransform);
  check(sameValues(runRows(*rbf, Method::Transform, {1, 0}), {2}), "rbf kernel of a stored point is 1");

  // RBFSampler: cos(x . w + offset) * factor.
  auto sampler = pipeline(
      1, "[{\"type\": \"RBFSampler\", \"weights\": [[0]], \"offset\": [0], \"factor\": 0.5, \"skewedness\": null}]",
      kTransform);
  check(sameValues(runRows(*sampler, Method::Transform, {7}), {0.5}), "RBFSampler");
  auto skewed = pipeline(
      1, "[{\"type\": \"SkewedChi2Sampler\", \"weights\": [[1]], \"offset\": [0], \"factor\": 1, \"skewedness\": 1}]",
      kTransform);
  check(sameValues(runRows(*skewed, Method::Transform, {0}), {1}), "SkewedChi2Sampler: cos(log(0 + 1))");
  throwsWith([&] { runRows(*skewed, Method::Transform, {-1}); }, "smaller than -skewedness",
             "SkewedChi2Sampler refuses x <= -skewedness");

  // AdditiveChi2Sampler: zeros stay zeros; negatives are refused.
  auto chi2 =
      pipeline(2, "[{\"type\": \"AdditiveChi2Sampler\", \"sample_steps\": 2, \"sample_interval\": 0.5}]", kTransform);
  const std::vector<double> c = runRows(*chi2, Method::Transform, {0, 2});
  check(c.size() == 6 && c[0] == 0 && c[2] == 0 && c[4] == 0 && c[1] == 1, "AdditiveChi2Sampler blocks");
  throwsWith([&] { runRows(*chi2, Method::Transform, {-1, 2}); }, "negative value", "AdditiveChi2Sampler negatives");

  // PolynomialCountSketch, degree 2, 3 components: the sketches' circular
  // convolution.
  auto sketch = pipeline(2,
                         "[{\"type\": \"PolynomialCountSketch\", \"gamma\": 1, \"coef0\": 0, \"n_components\": 3, "
                         "\"index_hash\": [[0, 1], [2, 2]], \"bit_hash\": [[1, -1], [1, 1]]}]",
                         kTransform);
  // c0 = [2, -3, 0], c1 = [0, 0, 5]: (c0 * c1)[k] = sum c1[i] c0[k - i]: [-15, 0, 10].
  check(sameValues(runRows(*sketch, Method::Transform, {2, 3}), {-15, 0, 10}), "PolynomialCountSketch");
  throwsWith(
      [&] {
        pipeline(2,
                 "[{\"type\": \"PolynomialCountSketch\", \"gamma\": 1, \"coef0\": 0, \"n_components\": 3, "
                 "\"index_hash\": [[0, 3]], \"bit_hash\": [[1, 1]]}]",
                 kTransform);
      },
      "index_hash[0][1]' must be a whole number from 0 to 2", "a hash index past the components");

  // FeatureAgglomeration: exact pooling and its inverse.
  auto agglo =
      pipeline(3, "[{\"type\": \"FeatureAgglomeration\", \"labels\": [1, 0, 1], \"pooling\": \"mean\"}]", kTransform);
  check(sameValues(runRows(*agglo, Method::Transform, {1, 5, 2}), {5, 1.5}), "FeatureAgglomeration mean");
  check(sameValues(runRows(*agglo, Method::InverseTransform, {5, 1.5}), {1.5, 5, 1.5}), "FeatureAgglomeration inverse");
  throwsWith(
      [&] {
        pipeline(3, "[{\"type\": \"FeatureAgglomeration\", \"labels\": [0, 2, 2], \"pooling\": \"mean\"}]", kTransform);
      },
      "must use every cluster", "FeatureAgglomeration skips a cluster");

  // BernoulliRBM: a projection with the logistic activation.
  auto rbm = pipeline(1,
                      "[{\"type\": \"BernoulliRBM\", \"mean\": null, \"scale\": null, \"maps\": [{\"weights\": [[1]], "
                      "\"offset\": [0]}], \"activation\": \"logistic\"}]",
                      kTransform);
  check(sameValues(runRows(*rbm, Method::Transform, {0}), {0.5}), "BernoulliRBM: expit");
}

}  // namespace lktest

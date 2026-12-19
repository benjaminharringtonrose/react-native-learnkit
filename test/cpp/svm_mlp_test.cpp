// Kernel SVMs and multi-layer perceptrons.

#include "TestSupport.h"

namespace lktest {

void testSvm() {
  std::printf("svm\n");
  const std::string reg = "{\"task\": \"regression\", \"methods\": [\"predict\"]}";
  const auto svr = [&](const std::string& kernel, const std::string& sv, const std::string& coef) {
    return pipeline(sv == "[[1, 2]]" ? 2 : 1,
                    "[{\"type\": \"SVR\", \"support_vectors\": " + sv + ", \"dual_coef\": " + coef + ", \"rho\": 1, " +
                        kernel + "}]",
                    reg);
  };
  auto linear = svr("\"kernel\": \"linear\", \"gamma\": 0.5, \"coef0\": 0, \"degree\": 3", "[[1, 2]]", "[2]");
  check(sameValues(runRows(*linear, Method::Predict, {3, 4}), {21}), "SVR linear: 2 * (x . sv) - rho");
  auto rbf = svr("\"kernel\": \"rbf\", \"gamma\": 0.5, \"coef0\": 0, \"degree\": 3", "[[0]]", "[1]");
  check(sameValues(runRows(*rbf, Method::Predict, {2}), {std::exp(-0.5 * 4) - 1}), "SVR rbf");
  auto poly = svr("\"kernel\": \"poly\", \"gamma\": 1, \"coef0\": 1, \"degree\": 2", "[[1]]", "[1]");
  check(sameValues(runRows(*poly, Method::Predict, {2}), {8}), "SVR poly: (gamma x.y + coef0)^degree");
  auto sigmoid = svr("\"kernel\": \"sigmoid\", \"gamma\": 1, \"coef0\": 0, \"degree\": 3", "[[1]]", "[1]");
  check(sameValues(runRows(*sigmoid, Method::Predict, {0.5}), {std::tanh(0.5) - 1}), "SVR sigmoid");

  auto ocsvm = pipeline(2,
                        "[{\"type\": \"OneClassSVM\", \"support_vectors\": [[1, 2]], \"dual_coef\": [2], \"rho\": 1,"
                        " \"offset\": 1, \"kernel\": \"linear\", \"gamma\": 1, \"coef0\": 0, \"degree\": 3}]",
                        "{\"task\": \"anomaly_detection\", \"methods\": [\"predict\", \"decision_function\", "
                        "\"score_samples\"]}");
  check(sameValues(runRows(*ocsvm, Method::DecisionFunction, {3, 4}), {21}), "OneClassSVM decision_function");
  check(sameValues(runRows(*ocsvm, Method::ScoreSamples, {3, 4}), {22}), "OneClassSVM score_samples");
  check(sameValues(runRows(*ocsvm, Method::Predict, {3, 4, 0, 0}), {1, -1}), "OneClassSVM predict");

  const std::string two =
      "{\"task\": \"classification\", \"classes\": [\"a\", \"b\"], \"methods\": [\"predict\", "
      "\"decision_function\"]}";
  const auto svc = [&](const std::string& fields) {
    return pipeline(
        1, "[{\"type\": \"SVC\", \"kernel\": \"linear\", \"gamma\": 1, \"coef0\": 0, \"degree\": 3, " + fields + "}]",
        two);
  };
  const std::string fitted =
      "\"support_vectors\": [[0], [1]], \"n_support\": [1, 1], \"dual_coef\": [[1, -1]], \"rho\": [0.5],"
      " \"decision_function_shape\": \"ovr\", \"break_ties\": false";
  auto binary = svc(fitted + ", \"prob_a\": null, \"prob_b\": null");
  // libsvm's decision is -x - 0.5; scikit-learn's decision_function flips it.
  check(sameValues(runRows(*binary, Method::DecisionFunction, {1, -1}), {1.5, -0.5}), "SVC binary decision");
  check(sameValues(runRows(*binary, Method::Predict, {1, -1}), {1, 0}), "SVC binary predict");

  const auto bad = [&](const std::string& fields, const std::string& message, const std::string& what) {
    throwsWith([&] { svc(fields); }, message, what);
  };
  const std::string nulls = ", \"prob_a\": null, \"prob_b\": null";
  bad("\"support_vectors\": [[0], [1]], \"n_support\": [1, 2], \"dual_coef\": [[1, -1]], \"rho\": [0.5],"
      " \"decision_function_shape\": \"ovr\", \"break_ties\": false" +
          nulls,
      "steps[0].n_support", "n_support past the support vectors");
  bad("\"support_vectors\": [[0], [1]], \"n_support\": [1, 0], \"dual_coef\": [[1, -1]], \"rho\": [0.5],"
      " \"decision_function_shape\": \"ovr\", \"break_ties\": false" +
          nulls,
      "'steps[0].n_support' adds up to 1, but support_vectors has 2 rows", "n_support short of the vectors");
  bad("\"support_vectors\": [[0], [1]], \"n_support\": [1, 1], \"dual_coef\": [[1]], \"rho\": [0.5],"
      " \"decision_function_shape\": \"ovr\", \"break_ties\": false" +
          nulls,
      "steps[0].dual_coef", "dual_coef too short");
  bad("\"support_vectors\": [[0], [1]], \"n_support\": [1, 1], \"dual_coef\": [[1, -1]], \"rho\": [0.5, 1],"
      " \"decision_function_shape\": \"ovr\", \"break_ties\": false" +
          nulls,
      "steps[0].rho", "one rho per pair of classes");
  bad("\"support_vectors\": [], \"n_support\": [0, 0], \"dual_coef\": [[]], \"rho\": [0.5],"
      " \"decision_function_shape\": \"ovr\", \"break_ties\": false" +
          nulls,
      "'steps[0].support_vectors' must be a non-empty array", "no support vectors");
  bad(fitted + ", \"prob_a\": [1, 2], \"prob_b\": [1]", "steps[0].prob_a", "one Platt A per pair");
  bad("\"support_vectors\": [[0], [1]], \"n_support\": [1, 1], \"dual_coef\": [[1, -1]], \"rho\": [0.5],"
      " \"decision_function_shape\": \"ovo\", \"break_ties\": true" +
          nulls,
      "'steps[0].break_ties' needs decision_function_shape 'ovr'", "break_ties with ovo");
  bad("\"support_vectors\": [[0], [1]], \"n_support\": [1, 1], \"dual_coef\": [[1, -1]], \"rho\": [0.5],"
      " \"decision_function_shape\": \"ovx\", \"break_ties\": false" +
          nulls,
      "'steps[0].decision_function_shape' must be 'ovr' or 'ovo'", "an unknown shape");
  throwsWith([&] { svr("\"kernel\": \"precomputed\", \"gamma\": 1, \"coef0\": 0, \"degree\": 3", "[[0]]", "[1]"); },
             "'steps[0].kernel' must be 'linear', 'poly', 'rbf' or 'sigmoid' (got 'precomputed')",
             "a precomputed kernel");
  throwsWith([&] { svr("\"kernel\": \"poly\", \"gamma\": 1, \"coef0\": 0, \"degree\": -1", "[[0]]", "[1]"); },
             "steps[0].degree", "a negative degree");
  throwsWith([&] { svr("\"kernel\": \"rbf\", \"gamma\": null, \"coef0\": 0, \"degree\": 3", "[[0]]", "[1]"); },
             "'steps[0].gamma' must be a finite number", "a missing gamma");
  throwsWith([&] { svr("\"kernel\": \"rbf\", \"gamma\": 1, \"coef0\": 0, \"degree\": 3", "[[0]]", "[1, 2]"); },
             "steps[0].dual_coef", "a dual_coef per support vector");
}

void testMlp() {
  std::printf("mlp\n");
  const std::string reg = "{\"task\": \"regression\", \"methods\": [\"predict\"]}";
  const std::string two =
      "{\"task\": \"classification\", \"classes\": [\"a\", \"b\"], \"methods\": [\"predict\", "
      "\"predict_proba\"]}";
  const std::string three =
      "{\"task\": \"classification\", \"classes\": [\"a\", \"b\", \"c\"], \"methods\": "
      "[\"predict\", \"predict_proba\"]}";
  // relu(x) + relu(-x) + b = |x| + b.
  const auto absolute = [](const std::string& out, double b) {
    return "\"activation\": \"relu\", \"out_activation\": \"" + out +
           "\", \"layers\": [{\"coef\": [[1, -1]], \"intercept\": [0, 0]}, {\"coef\": [[1], [1]], \"intercept\": [" +
           std::to_string(b) + "]}]";
  };
  auto regressor = pipeline(1, "[{\"type\": \"MLPRegressor\", " + absolute("identity", 0.5) + "}]", reg);
  check(sameValues(runRows(*regressor, Method::Predict, {-2, 3}), {2.5, 3.5}), "MLPRegressor: relu layers");
  auto binary = pipeline(1, "[{\"type\": \"MLPClassifier\", " + absolute("logistic", -1) + "}]", two);
  check(sameValues(runRows(*binary, Method::Predict, {0, 3}), {0, 1}), "MLPClassifier binary: class 1 above 0.5");
  const double p = 1 / (1 + std::exp(-2.0));
  check(sameValues(runRows(*binary, Method::PredictProba, {3}), {1 - p, p}), "binary probabilities [1 - p, p]");
  auto softmax = pipeline(1,
                          "[{\"type\": \"MLPClassifier\", \"activation\": \"tanh\", \"out_activation\": \"softmax\","
                          " \"layers\": [{\"coef\": [[1, 0, -1]], \"intercept\": [0, 0, 0]}]}]",
                          three);
  check(sameValues(runRows(*softmax, Method::Predict, {2, -1}), {0, 2}), "MLPClassifier softmax predict");
  const auto sp = runRows(*softmax, Method::PredictProba, {2});
  const double sum = 1 + std::exp(-2.0) + std::exp(-4.0);
  check(sameValues(sp, {1 / sum, std::exp(-2.0) / sum, std::exp(-4.0) / sum}), "softmax: exp(z - max) / sum");

  const auto bad = [&](const std::string& type, const std::string& fields, const std::string& out,
                       const std::string& message, const std::string& what) {
    throwsWith([&] { pipeline(1, "[{\"type\": \"" + type + "\", " + fields + "}]", out); }, message, what);
  };
  bad("MLPRegressor", "\"activation\": \"relu\", \"out_activation\": \"identity\", \"layers\": []", reg,
      "'steps[0].layers' must be a non-empty array", "no layers");
  bad("MLPRegressor",
      "\"activation\": \"relu\", \"out_activation\": \"identity\", \"layers\": [{\"coef\": [[1, 2]], "
      "\"intercept\": [0]}]",
      reg, "steps[0].layers[0].coef", "a coef of the wrong width");
  bad("MLPRegressor",
      "\"activation\": \"relu\", \"out_activation\": \"identity\", \"layers\": [{\"coef\": [[1]], "
      "\"intercept\": [null]}]",
      reg, "'steps[0].layers[0].intercept' must hold finite numbers", "a missing intercept");
  bad("MLPRegressor",
      "\"activation\": \"gelu\", \"out_activation\": \"identity\", \"layers\": [{\"coef\": [[1]], \"intercept\": [0]}]",
      reg, "'steps[0].activation' must be 'identity', 'logistic', 'tanh' or 'relu' (got 'gelu')",
      "an unknown activation");
  bad("MLPRegressor", absolute("logistic", 0), reg, "'steps[0].out_activation' must be 'identity' for a regressor",
      "a regressor with a logistic output");
  bad("MLPClassifier", absolute("softmax", 0), three,
      "'steps[0].layers' end in 1 units with out_activation 'softmax', but the model has 3 classes",
      "too few output units");
  bad("MLPRegressor", absolute("identity", 0), "{\"task\": \"regression\", \"targets\": 2, \"methods\": [\"predict\"]}",
      "'output.targets' is 2 but the model predicts 1", "targets that disagree with the output units");
}

}  // namespace lktest

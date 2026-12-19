// Nearest neighbours and LocalOutlierFactor.

#include "TestSupport.h"

namespace lktest {

void testNeighbors() {
  std::printf("neighbors\n");
  const std::string two =
      "{\"task\": \"classification\", \"classes\": [\"a\", \"b\"], \"methods\": [\"predict\", "
      "\"predict_proba\"]}";
  const std::string reg = "{\"task\": \"regression\", \"methods\": [\"predict\"]}";
  const auto knc = [&](const std::string& fields) {
    return pipeline(1, "[{\"type\": \"KNeighborsClassifier\", " + fields + "}]", two);
  };
  const std::string line = "\"points\": [[0], [1], [2], [10]], \"labels\": [0, 0, 1, 1], \"metric\": \"euclidean\"";
  auto uniform = knc(line + ", \"weights\": \"uniform\", \"n_neighbors\": 3");
  check(sameValues(runRows(*uniform, Method::Predict, {0, 10}), {0, 1}), "KNeighborsClassifier predict");
  check(sameValues(runRows(*uniform, Method::PredictProba, {0}), {2.0 / 3.0, 1.0 / 3.0}), "a vote per neighbour");
  auto distance = knc(line + ", \"weights\": \"distance\", \"n_neighbors\": 3");
  check(sameValues(runRows(*distance, Method::PredictProba, {0}), {1, 0}),
        "a neighbour at distance 0 takes all the weight");
  check(sameValues(runRows(*distance, Method::PredictProba, {0.5}),
                   {4.0 / 4.6666666666666667, 0.6666666666666666 / 4.6666666666666667}),
        "weights 1 / distance");
  auto tie =
      knc("\"points\": [[0], [2]], \"labels\": [1, 0], \"metric\": \"euclidean\", \"weights\": \"uniform\","
          " \"n_neighbors\": 1");
  check(sameValues(runRows(*tie, Method::Predict, {1}), {1}), "a tie goes to the lower index");
  check(tie->estimator->unsettled(std::vector<double>{1}.data()) &&
            !tie->estimator->unsettled(std::vector<double>{0.5}.data()),
        "a tie at the k-th neighbour between labels is unsettled");
  auto sameLabel =
      knc("\"points\": [[0], [2]], \"labels\": [1, 1], \"metric\": \"euclidean\","
          " \"weights\": \"uniform\", \"n_neighbors\": 1");
  check(!sameLabel->estimator->unsettled(std::vector<double>{1}.data()), "a tie within one label is settled");

  auto cosine = pipeline(2,
                         "[{\"type\": \"KNeighborsClassifier\", \"points\": [[1, 0], [0, 1]], \"labels\": [0, 1],"
                         " \"metric\": \"cosine\", \"weights\": \"uniform\", \"n_neighbors\": 1}]",
                         two);
  check(sameValues(runRows(*cosine, Method::Predict, {20, 1, 0.1, 3}), {0, 1}), "cosine distance ignores length");
  auto manhattan = pipeline(2,
                            "[{\"type\": \"KNeighborsClassifier\", \"points\": [[0, 0], [3, 3]], \"labels\": [0, 1],"
                            " \"metric\": \"manhattan\", \"weights\": \"uniform\", \"n_neighbors\": 1}]",
                            two);
  check(sameValues(runRows(*manhattan, Method::Predict, {2.9, 0.5, 1.4, 1.4}), {1, 0}), "manhattan distance");
  auto chebyshev = pipeline(2,
                            "[{\"type\": \"KNeighborsClassifier\", \"points\": [[0, 0], [3, 3]], \"labels\": [0, 1],"
                            " \"metric\": \"chebyshev\", \"weights\": \"uniform\", \"n_neighbors\": 1}]",
                            two);
  check(sameValues(runRows(*chebyshev, Method::Predict, {2.9, 0.5, 1.4, 1.4}), {1, 0}), "chebyshev distance");

  const std::string targets = "\"points\": [[0], [1], [2], [3]], \"targets\": [1, 2, 3, 4], \"metric\": \"euclidean\"";
  auto knr = pipeline(1,
                      "[{\"type\": \"KNeighborsRegressor\", " + targets +
                          ", \"weights\": \"uniform\", "
                          "\"n_neighbors\": 2}]",
                      reg);
  check(sameValues(runRows(*knr, Method::Predict, {0.25}), {1.5}), "KNeighborsRegressor: the mean");
  auto knrd = pipeline(1,
                       "[{\"type\": \"KNeighborsRegressor\", " + targets +
                           ", \"weights\": \"distance\", "
                           "\"n_neighbors\": 2}]",
                       reg);
  check(sameValues(runRows(*knrd, Method::Predict, {0.25}), {1.25}), "KNeighborsRegressor: weighted by 1 / distance");

  // kneighbors: the k distances, nearest first, then the k indices; points
  // at the same distance in index order. The k-neighbours models get it
  // without listing it.
  check(sameValues(runRows(*knr, Method::KNeighbors, {0.25, 2.5}), {0.25, 0.75, 0, 1, 0.5, 0.5, 2, 3}) &&
            same(knr->methods, {"predict", "kneighbors", "score"}),
        "kneighbors: distances, then indices; ties by index");
  check(same(uniform->methods, {"predict", "predict_proba", "kneighbors", "score"}),
        "a KNeighborsClassifier has kneighbors");
  const std::string nnOut = "{\"task\": \"neighbors\", \"methods\": [\"kneighbors\"]}";
  auto nn = pipeline(2,
                     "[{\"type\": \"NearestNeighbors\", \"points\": [[0, 0], [3, 4], [1, 1], [-1, -1]], "
                     "\"metric\": \"euclidean\", \"n_neighbors\": 3, \"radius\": 1.5}]",
                     nnOut);
  check(nn->task == Task::Neighbors && same(nn->methods, {"kneighbors", "radius_neighbors"}) &&
            !supports(*nn, Method::Predict) && outputWidth(*nn, Method::KNeighbors) == 6 &&
            outputWidth(*nn, Method::RadiusNeighbors) == 9,
        "NearestNeighbors: task neighbors, kneighbors and radius_neighbors");
  // radius_neighbors: [count, distances nearest first (ties by index),
  // indices], zeros to the width; packed, each row at its own length.
  const double r2 = std::sqrt(2.0);
  check(sameValues(runRows(*nn, Method::RadiusNeighbors, {0, 0, 10, 10}),
                   {3, 0, r2, r2, 0, 2, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}),
        "radius_neighbors: count, distances, indices; none in range is a count of 0");
  const std::vector<double> rows2 = {0, 0, 10, 10};
  check(sameValues(runRagged(*nn, Method::RadiusNeighbors, rows2.data(), 2), {3, 0, r2, r2, 0, 2, 3, 0}),
        "runRagged: each row at its own length");
  throwsWith([&] { runRagged(*nn, Method::KNeighbors, rows2.data(), 2); }, "kneighbors has rows of one width",
             "runRagged: only ragged methods");
  {
    std::vector<double> actual = runRows(*nn, Method::RadiusNeighbors, {0, 0});
    const std::vector<double> swapped = {3, 0, r2, r2, 0, 3, 2, 0, 0};
    nn->estimator->alignOutput(Method::RadiusNeighbors, rows2.data(), swapped.data(), actual.data());
    check(sameValues(actual, swapped), "radius_neighbors: tied points in another order agree");
  }
  {
    // From (1.5, 0), the point (0, 0) is on the radius: scikit-learn may
    // leave it out. A point inside it it may not.
    const std::vector<double> x = {1.5, 0};
    const auto radiusAligned = [&](const std::vector<double>& expected) {
      std::vector<double> actual = runRows(*nn, Method::RadiusNeighbors, x);
      std::vector<double> padded = expected;
      padded.resize(actual.size(), 0.0);
      nn->estimator->alignOutput(Method::RadiusNeighbors, x.data(), padded.data(), actual.data());
      return sameValues(actual, padded);
    };
    const double d2 = std::sqrt(1.25);
    check(radiusAligned({2, d2, 1.5, 2, 0}) && radiusAligned({1, d2, 2}) && !radiusAligned({1, 1.5, 0}),
          "radius_neighbors: counts may differ by points on the radius, and only by those");
  }
  check(sameValues(runRows(*nn, Method::KNeighbors, {0, 0}), {0, std::sqrt(2.0), std::sqrt(2.0), 0, 2, 3}),
        "NearestNeighbors: kneighbors");
  // alignOutput: scikit-learn's indices of points as near as ours, and its
  // BLAS distances, are the same answer; anything else isn't.
  const auto aligned = [&](const std::vector<double>& expected, std::vector<double> x = {0, 0}) {
    std::vector<double> actual = runRows(*nn, Method::KNeighbors, x);
    nn->estimator->alignOutput(Method::KNeighbors, x.data(), expected.data(), actual.data());
    return sameValues(actual, expected);
  };
  check(aligned({0, std::sqrt(2.0), std::sqrt(2.0), 0, 3, 2}), "kneighbors: tied points in another order agree");
  // At (3, 4), from the point (3, 4): |x|^2 + |y|^2 = 50, so BLAS's squared
  // distance may be off by 16 DBL_EPSILON 50 (a distance of about 4e-7).
  check(aligned({1e-7, std::sqrt(13.0), 5, 1, 2, 0}, {3, 4}) && !aligned({1e-6, std::sqrt(13.0), 5, 1, 2, 0}, {3, 4}) &&
            !aligned({1e-8, std::sqrt(2.0), std::sqrt(2.0), 0, 2, 3}),
        "kneighbors: a distance off as BLAS can be agrees; more doesn't");
  check(!aligned({0, std::sqrt(2.0), std::sqrt(2.0), 0, 2, 1}), "kneighbors: a farther point doesn't agree");
  const std::string nnDoc = doc(kHeader, "[{\"name\": \"a\", \"type\": \"number\"}]",
                                "[{\"type\": \"NearestNeighbors\", \"points\": [[0], [1]], \"metric\": "
                                "\"manhattan\", \"n_neighbors\": 2, \"radius\": 1}]",
                                nnOut);
  check(inspectModel(nnDoc.data(), nnDoc.size()).methods == load(nnDoc)->methods &&
            inspectModel(nnDoc.data(), nnDoc.size()).task == "neighbors",
        "inspectModel: NearestNeighbors as loading has it");
  throwsWith([&] { pipeline(1, "[{\"type\": \"NearestNeighbors\", " + targets + ", \"n_neighbors\": 2}]", reg); },
             "step 0 (NearestNeighbors) is for neighbors", "NearestNeighbors needs task neighbors");
  throwsWith([&] { pipeline(1, "[{\"type\": \"NearestNeighbors\", " + targets + ", \"n_neighbors\": 5}]", nnOut); },
             "steps[0].n_neighbors", "NearestNeighbors: n_neighbors past the points");
  throwsWith([&] { pipeline(1, "[{\"type\": \"NearestNeighbors\", " + targets + ", \"n_neighbors\": 1}]", nnOut); },
             "missing 'steps[0].radius'", "NearestNeighbors: a radius");
  throwsWith(
      [&] {
        pipeline(1, "[{\"type\": \"NearestNeighbors\", " + targets + ", \"n_neighbors\": 1, \"radius\": -1}]", nnOut);
      },
      "'steps[0].radius' must be a finite number of at least 0", "NearestNeighbors: a radius of at least 0");
  throwsWith(
      [&] {
        pipeline(1,
                 "[{\"type\": \"KNeighborsRegressor\", " + targets + ", \"weights\": \"uniform\", \"n_neighbors\": 2}]",
                 nnOut);
      },
      "is for regression", "task neighbors needs NearestNeighbors");

  auto rnr = pipeline(1,
                      "[{\"type\": \"RadiusNeighborsRegressor\", " + targets +
                          ", \"weights\": \"uniform\", "
                          "\"radius\": 1}]",
                      reg);
  check(sameValues(runRows(*rnr, Method::Predict, {0}), {1.5}), "the radius includes points on it");
  check(std::isnan(runRows(*rnr, Method::Predict, {50})[0]), "no point within the radius: NaN");
  check(rnr->estimator->unsettled(std::vector<double>{4}.data()), "a point on the radius is unsettled");

  const auto rnc = [&](const std::string& outlier) {
    return pipeline(1,
                    "[{\"type\": \"RadiusNeighborsClassifier\", " + line +
                        ", \"weights\": \"uniform\", \"radius\": 1.5, \"outlier_class\": " + outlier + "}]",
                    two);
  };
  auto withOutlier = rnc("1");
  check(sameValues(runRows(*withOutlier, Method::Predict, {0.5, 50}), {0, 1}), "an outlier gets outlier_class");
  check(sameValues(runRows(*withOutlier, Method::PredictProba, {50}), {0, 1}), "an outlier's probabilities");
  auto noOutlier = rnc("null");
  throwsWith([&] { runRows(*noOutlier, Method::Predict, {0, 50}); },
             "no training point lies within radius 1.5 of this row, and step 0 (RadiusNeighborsClassifier) "
             "has no outlier_label",
             "no neighbours and no outlier label");

  const auto bad = [&](const std::string& fields, const std::string& message, const std::string& what) {
    throwsWith([&] { knc(fields); }, message, what);
  };
  bad("\"labels\": [0], \"metric\": \"euclidean\", \"weights\": \"uniform\", \"n_neighbors\": 1", "steps[0].points",
      "no points");
  bad("\"points\": [], \"labels\": [], \"metric\": \"euclidean\", \"weights\": \"uniform\", \"n_neighbors\": 1",
      "'steps[0].points' must be a non-empty array", "empty points");
  bad("\"points\": [[0, 1]], \"labels\": [0], \"metric\": \"euclidean\", \"weights\": \"uniform\", \"n_neighbors\": 1",
      "steps[0].points", "points of the wrong width");
  bad("\"points\": [[null]], \"labels\": [0], \"metric\": \"euclidean\", \"weights\": \"uniform\", \"n_neighbors\": 1",
      "'steps[0].points' must hold finite numbers", "a missing point value");
  bad(line + ", \"weights\": \"uniform\", \"n_neighbors\": 5", "steps[0].n_neighbors", "more neighbours than points");
  bad(line + ", \"weights\": \"uniform\", \"n_neighbors\": 0", "steps[0].n_neighbors", "no neighbours");
  bad("\"points\": [[0]], \"labels\": [2], \"metric\": \"euclidean\", \"weights\": \"uniform\", \"n_neighbors\": 1",
      "steps[0].labels", "a label past the classes");
  bad("\"points\": [[0], [1]], \"labels\": [0], \"metric\": \"euclidean\", \"weights\": \"uniform\","
      " \"n_neighbors\": 1",
      "steps[0].labels", "too few labels");
  bad("\"points\": [[0]], \"labels\": [0], \"metric\": \"kulsinski\", \"weights\": \"uniform\", \"n_neighbors\": 1",
      "'steps[0].metric' must be 'euclidean', 'manhattan', 'chebyshev', 'minkowski', 'cosine', 'seuclidean', "
      "'mahalanobis', 'haversine', 'sqeuclidean', 'nan_euclidean', 'correlation', 'braycurtis', 'canberra', "
      "'hamming', 'jaccard', 'dice', 'rogerstanimoto', 'russellrao', 'sokalmichener', 'sokalsneath', 'yule' or "
      "'precomputed' (got 'kulsinski')",
      "an unknown metric");
  // 0.22's metrics: their parameters and shapes.
  bad("\"points\": [[0]], \"labels\": [0], \"metric\": \"haversine\", \"weights\": \"uniform\", \"n_neighbors\": 1",
      "'steps[0].metric' haversine needs 2 columns", "haversine on one column");
  bad("\"points\": [[0]], \"labels\": [0], \"metric\": \"seuclidean\", \"V\": [0], \"weights\": \"uniform\", "
      "\"n_neighbors\": 1",
      "'steps[0].V' must hold positive finite numbers", "seuclidean with a zero variance");
  bad("\"points\": [[0]], \"labels\": [0], \"metric\": \"seuclidean\", \"weights\": \"uniform\", \"n_neighbors\": 1",
      "'steps[0].V'", "seuclidean without V");
  bad("\"points\": [[0]], \"labels\": [0], \"metric\": \"mahalanobis\", \"VI\": [[1, 0]], \"weights\": \"uniform\", "
      "\"n_neighbors\": 1",
      "'steps[0].VI[0]' has 2 values", "mahalanobis with a VI of the wrong shape");
  bad("\"points\": [[0]], \"labels\": [0], \"metric\": \"minkowski\", \"p\": 0, \"weights\": \"uniform\","
      " \"n_neighbors\": 1",
      "'steps[0].p' must be a finite number above 0", "p of 0");
  bad("\"points\": [[0]], \"labels\": [0], \"metric\": \"minkowski\", \"p\": 3, \"w\": [-1], "
      "\"weights\": \"uniform\", \"n_neighbors\": 1",
      "'steps[0].w' must hold finite numbers of at least 0", "a negative Minkowski weight");
  bad("\"points\": [[0]], \"labels\": [0], \"metric\": \"minkowski\", \"p\": 3, \"w\": [1, 2], "
      "\"weights\": \"uniform\", \"n_neighbors\": 1",
      "'steps[0].w'", "Minkowski weights of the wrong length");
  bad("\"points\": [[null]], \"labels\": [0], \"metric\": \"euclidean\", \"weights\": \"uniform\", "
      "\"n_neighbors\": 1",
      "'steps[0].points' must hold finite numbers", "a missing point without nan_euclidean");
  {
    // 0.22's other metrics, by hand: the distances kneighbors gives.
    const auto nn = [&](const std::string& metric, const std::string& points, size_t width) {
      return pipeline(width,
                      "[{\"type\": \"NearestNeighbors\", " + points + "\"metric\": \"" + metric +
                          "\", \"n_neighbors\": 2, \"radius\": 1}]",
                      "{\"task\": \"neighbors\", \"methods\": [\"kneighbors\"]}");
    };
    const std::string two = "\"points\": [[1, 0], [-1, 3]], ";
    const auto first = [&](const std::string& metric, std::vector<double> row) {
      auto m = nn(metric, two, 2);
      return runRows(*m, Method::KNeighbors, row);
    };
    // To [1, 0] and [-1, 3] from [2, 0]:
    check(sameValues(first("braycurtis", {2, 0}), {1.0 / 3, 6.0 / 6, 0, 1}), "braycurtis (|x| + |y|)");
    check(sameValues(first("canberra", {2, 0}), {1.0 / 3, 3.0 / 3 + 1, 0, 1}), "canberra");
    check(sameValues(first("sqeuclidean", {2, 0}), {1, 18, 0, 1}), "sqeuclidean");
    check(sameValues(first("hamming", {1, 3}), {0.5, 0.5, 0, 1}), "hamming");
    check(sameValues(first("jaccard", {0, 5}), {1.0 / 2, 1, 1, 0}), "jaccard (nonzero is true)");
    check(sameValues(first("russellrao", {2, 0}), {0.5, 0.5, 0, 1}), "russellrao");
    check(sameValues(first("dice", {2, 0}), {0, 1.0 / 3, 0, 1}), "dice");
    auto nan = nn("nan_euclidean", "\"points\": [[1, null], [4, 4]], ", 2);
    check(sameValues(runRows(*nan, Method::KNeighbors, {1, 0}), {0, 5, 0, 1}), "nan_euclidean skips a missing value");
    check(nan->estimator->unsettled(std::vector<double>{NAN, 0}.data()), "nan_euclidean with no column in common");
    auto pre = nn("precomputed", "", 3);
    check(sameValues(runRows(*pre, Method::KNeighbors, {3, 1, 2}), {1, 2, 1, 2}), "precomputed distances");
    throwsWith([&] { runRows(*pre, Method::KNeighbors, {3, -1, 2}); }, "'x1' is negative", "a negative distance");
    auto w = nn("minkowski", two + "\"p\": 1, \"w\": [2, 0.5], ", 2);
    check(sameValues(runRows(*w, Method::KNeighbors, {2, 0}), {2, 7.5, 0, 1}), "weighted Minkowski");
  }
  bad("\"points\": [[0]], \"labels\": [0], \"metric\": \"euclidean\", \"weights\": \"gaussian\", \"n_neighbors\": 1",
      "'steps[0].weights' must be 'uniform' or 'distance' (got 'gaussian')", "unknown weights");
  throwsWith([&] { rnc("2"); }, "steps[0].outlier_class", "an outlier class past the classes");
  // outlier_zeros, outlier_value (0.22): an ensemble member's outlier label
  // outside the classes.
  auto zeros = rnc("null, \"outlier_zeros\": true");
  check(sameValues(runRows(*zeros, Method::PredictProba, {-0.5, 50}), {1, 0, 0, 0}), "outlier_zeros: a row of zeros");
  throwsWith([&] { runRows(*zeros, Method::Predict, {50}); }, "outlier_label isn't one of the classes it predicts",
             "outlier_zeros: predict refuses an outlier");
  auto value = rnc("null, \"outlier_zeros\": true, \"outlier_value\": -1");
  check(sameValues(runRows(*value, Method::Predict, {0.5, 50}), {0, -1}), "outlier_value: predict gives it");
  throwsWith([&] { rnc("1, \"outlier_zeros\": true"); }, "'steps[0].outlier_zeros' is only for a null",
             "outlier_zeros with an outlier class");
  throwsWith([&] { rnc("null, \"outlier_zeros\": 1"); }, "'steps[0].outlier_zeros' must be true or false",
             "outlier_zeros not a boolean");
  throwsWith([&] { rnc("null, \"outlier_value\": -1"); }, "'steps[0].outlier_value' needs 'outlier_zeros'",
             "outlier_value without outlier_zeros");
  throwsWith(
      [&] {
        pipeline(1,
                 "[{\"type\": \"RadiusNeighborsRegressor\", " + targets +
                     ", \"weights\": \"uniform\", "
                     "\"radius\": -1}]",
                 reg);
      },
      "'steps[0].radius' must be a finite number of at least 0", "a negative radius");
  throwsWith(
      [&] {
        pipeline(1,
                 "[{\"type\": \"KNeighborsRegressor\", \"points\": [[0]], \"targets\": [null], \"metric\": "
                 "\"euclidean\", \"weights\": \"uniform\", \"n_neighbors\": 1}]",
                 reg);
      },
      "'steps[0].targets' must hold finite numbers", "a missing target");
}

void testLocalOutlierFactor() {
  std::printf("local outlier factor\n");
  const std::string out =
      "{\"task\": \"anomaly_detection\", \"methods\": [\"predict\", \"decision_function\", "
      "\"score_samples\"]}";
  const auto lof = [&](const std::string& extra) {
    return pipeline(1,
                    "[{\"type\": \"LocalOutlierFactor\", \"points\": [[0], [1], [2], [4]], \"metric\": "
                    "\"euclidean\", \"n_neighbors\": 2, " +
                        extra + "}]",
                    out);
  };
  const std::string fitted =
      "\"k_distance\": [2, 1, 2, 3], \"lrd\": [0.6666666666222222, 0.499999999975, 0.6666666666222222, "
      "0.399999999984], \"offset\": -1.5";
  auto m = lof(fitted);
  // scikit-learn 1.10 on these points: score_samples([[1.5], [20]]), predict.
  const auto scores = runRows(*m, Method::ScoreSamples, {1.5, 20});
  check(closeEnough(-0.87500000000625, scores[0], 1) && closeEnough(-9.06666666620622, scores[1], 1),
        "LocalOutlierFactor score_samples");
  check(sameValues(runRows(*m, Method::DecisionFunction, {1.5}), {scores[0] + 1.5}), "decision_function");
  check(sameValues(runRows(*m, Method::Predict, {1.5, 20}), {1, -1}), "LocalOutlierFactor predict");
  throwsWith([&] { lof("\"k_distance\": [2, 1, 2], \"lrd\": [1, 1, 1, 1], \"offset\": -1.5"); }, "steps[0].k_distance",
             "too few k-distances");
  throwsWith([&] { lof("\"k_distance\": [2, 1, 2, -3], \"lrd\": [1, 1, 1, 1], \"offset\": -1.5"); },
             "'steps[0].k_distance' must hold finite numbers of at least 0", "a negative k-distance");
  throwsWith([&] { lof("\"k_distance\": [2, 1, 2, 3], \"lrd\": [1, null, 1, 1], \"offset\": -1.5"); },
             "'steps[0].lrd' must hold finite numbers of at least 0", "a missing lrd");
  throwsWith([&] { lof("\"k_distance\": [2, 1, 2, 3], \"lrd\": [1, 1, 1, 1], \"offset\": null"); },
             "'steps[0].offset' must be a finite number", "a missing offset");
}

}  // namespace lktest

// Tree estimators built by hand.

#include "TestSupport.h"

namespace lktest {

namespace {

// A tree in the file's form: x0 <= 0.5 goes to leaf 1, else leaf 2; NaN goes
// where `missingLeft` says. `values` holds the three nodes' values.
std::string stump(const std::string& values, int missingLeft = 0, const std::string& threshold = "0.5") {
  return "{\"children_left\": [1, -1, -1], \"children_right\": [2, -1, -1], \"feature\": [0, -2, -2], "
         "\"threshold\": [" +
         threshold + ", -2, -2], \"missing_go_to_left\": [" + std::to_string(missingLeft) + ", 0, 0], \"value\": [" +
         values + "]}";
}

}  // namespace

void testTrees() {
  std::printf("trees\n");
  const std::string flags = "\"accepts_missing\": true, \"accepts_infinite\": false";
  const std::string reg = "{\"task\": \"regression\", \"methods\": [\"predict\", \"apply\"]}";
  auto forest = pipeline(1,
                         "[{\"type\": \"RandomForestRegressor\", " + flags + ", \"trees\": [" + stump("0, 1, 2") +
                             ", " + stump("0, 10, 20", 1) + "]}]",
                         reg);
  check(sameValues(runRows(*forest, Method::Predict, {0, 1, nan}), {5.5, 11, 6}),
        "forest mean; NaN follows missing_go_to_left");
  check(sameValues(runRows(*forest, Method::Apply, {0, nan}), {1, 1, 2, 1}), "apply gives sklearn's node ids");

  // decision_path: each tree's path from node 0 in a slot of its depth + 1,
  // padded with -1. The second tree is deeper on its right.
  const std::string uneven =
      "{\"children_left\": [1, -1, 3, -1, -1], \"children_right\": [2, -1, 4, -1, -1], "
      "\"feature\": [0, -2, 0, -2, -2], \"threshold\": [0.5, -2, 1.5, -2, -2], "
      "\"missing_go_to_left\": [0, 0, 0, 0, 0], \"value\": [0, 1, 2, 3, 4]}";
  auto paths = pipeline(
      1,
      "[{\"type\": \"RandomForestRegressor\", " + flags + ", \"trees\": [" + stump("0, 1, 2") + ", " + uneven + "]}]",
      reg);
  check(supports(*paths, Method::DecisionPath) && outputWidth(*paths, Method::DecisionPath) == 5 &&
            same(paths->methods, {"predict", "apply", "decision_path", "score"}),
        "decision_path: offered for a forest, one slot per tree");
  check(sameValues(runRows(*paths, Method::DecisionPath, {0, 2, nan}), {0, 1, 0, 1, -1, 0, 2, 0, 2, 4, 0, 2, 0, 2, 4}),
        "decision_path: root to leaf, padded with -1; NaN as predict sends it");
  const std::string pathsDoc =
      doc(kHeader, "[{\"name\": \"x\", \"type\": \"number\"}]",
          "[{\"type\": \"DecisionTreeRegressor\", " + flags + ", \"trees\": [" + uneven + "]}]", reg);
  check(inspectModel(pathsDoc.data(), pathsDoc.size()).methods == load(pathsDoc)->methods,
        "inspectModel lists decision_path as loading does");
  // Two parents share their children: the slot is the longest walk's.
  const std::string shared =
      "{\"children_left\": [1, 3, 3, -1, -1], \"children_right\": [2, 4, 4, -1, -1], "
      "\"feature\": [0, 0, 0, -2, -2], \"threshold\": [0.5, 0.5, 0.5, -2, -2], "
      "\"missing_go_to_left\": [0, 0, 0, 0, 0], \"value\": [0, 0, 0, 3, 4]}";
  auto dag = pipeline(1, "[{\"type\": \"DecisionTreeRegressor\", " + flags + ", \"trees\": [" + shared + "]}]", reg);
  check(outputWidth(*dag, Method::DecisionPath) == 3 &&
            sameValues(runRows(*dag, Method::DecisionPath, {0, 1}), {0, 1, 3, 0, 2, 4}),
        "decision_path: a node with two parents fits its slot");
  auto boosted = pipeline(1,
                          "[{\"type\": \"GradientBoostingRegressor\", \"init\": [0], \"learning_rate\": 1, " + flags +
                              ", \"trees\": [[" + stump("0, 1, 2") + "]]}]",
                          reg);
  check(!supports(*boosted, Method::DecisionPath), "gradient boosting has no decision_path, as in scikit-learn");
  // 0.5000000001 rounds to the float32 0.5, so it goes left, as in sklearn.
  check(sameValues(runRows(*forest, Method::Predict, {0.5000000001}), {5.5}), "input rounded to float32");
  throwsWith([&] { runRows(*forest, Method::Predict, {INFINITY}); }, "'x0' is infinite; step 0 (RandomForestRegressor)",
             "trees refuse infinity unless sklearn accepts it");
  throwsWith([&] { runRows(*forest, Method::Predict, {-1e39}); }, "'x0' is too large for float32", "float32 overflow");

  auto inf = pipeline(1,
                      "[{\"type\": \"DecisionTreeRegressor\", \"accepts_missing\": true, \"accepts_infinite\": true, "
                      "\"trees\": [" +
                          stump("0, 1, 2", 0, "\"inf\"") + "]}]",
                      reg);
  check(sameValues(runRows(*inf, Method::Predict, {1e300, INFINITY, nan}), {1, 1, 2}),
        "threshold \"inf\": every non-missing value goes left");

  const std::string three =
      "{\"task\": \"classification\", \"classes\": [\"a\", \"b\", \"c\"], \"methods\": "
      "[\"predict\", \"predict_proba\", \"decision_function\"]}";
  auto hgb =
      pipeline(1,
               "[{\"type\": \"HistGradientBoostingClassifier\", \"accepts_missing\": true, \"accepts_infinite\": "
               "true, \"baseline\": [0, 0, 0], \"proba\": \"softmax\", \"trees\": [[" +
                   stump("0, 1, 0") + ", " + stump("0, 0, 1") + ", " + stump("0, 0, 0") + "]]}]",
               three);
  check(sameValues(runRows(*hgb, Method::DecisionFunction, {0, 1}), {1, 0, 0, 0, 1, 0}), "boosting raw scores");
  // One class would load as a binary model and write two probabilities into
  // a row of one (found by fuzzing, 0.23).
  throwsWith(
      [&] {
        pipeline(1,
                 "[{\"type\": \"HistGradientBoostingClassifier\", \"accepts_missing\": true, \"accepts_infinite\": "
                 "true, \"baseline\": [0], \"proba\": \"logistic\", \"trees\": [[" +
                     stump("0, 1, 0") + "]]}]",
                 "{\"task\": \"classification\", \"classes\": [\"a\"], \"methods\": [\"predict\", \"predict_proba\"]}");
      },
      "needs at least two classes", "boosting with one class");
  check(sameValues(runRows(*hgb, Method::Predict, {0, 1}), {0, 1}), "boosting argmax");
  check(!supports(*hgb, Method::Apply), "HistGradientBoosting has no apply");

  auto gb = pipeline(1,
                     "[{\"type\": \"GradientBoostingRegressor\", " + flags +
                         ", \"init\": [3], \"learning_rate\": 0.5, \"trees\": [[" + stump("0, 2, 4") + "], [" +
                         stump("0, 2, 4") + "]]}]",
                     reg);
  check(sameValues(runRows(*gb, Method::Predict, {0, 1}), {5, 7}), "init + learning_rate * stages");
  check(sameValues(runRows(*gb, Method::Apply, {0, 1}), {1, 1, 2, 2}), "GradientBoosting apply");

  auto iso = pipeline(1,
                      "[{\"type\": \"IsolationForest\", \"accepts_missing\": true, \"accepts_infinite\": true, "
                      "\"trees\": [" +
                          stump("0, 1, 3") +
                          "], \"features\": null, \"denominator\": 2, \"offset\": "
                          "-0.5}]",
                      "{\"task\": \"anomaly_detection\", \"methods\": [\"predict\", \"decision_function\", "
                      "\"score_samples\"]}");
  check(sameValues(runRows(*iso, Method::ScoreSamples, {0, 1}), {-std::pow(2.0, -0.5), -std::pow(2.0, -1.5)}),
        "IsolationForest score_samples");
  check(sameValues(runRows(*iso, Method::Predict, {0, 1}), {-1, 1}), "IsolationForest predict");

  throwsWith(
      [&] {
        pipeline(1,
                 "[{\"type\": \"DecisionTreeRegressor\", " + flags + ", \"trees\": [" +
                     "{\"children_left\": [0, -1, -1], \"children_right\": [2, -1, -1], \"feature\": [0, -2, -2], "
                     "\"threshold\": [0, -2, -2], \"missing_go_to_left\": [0, 0, 0], \"value\": [0, 0, 0]}]}]",
                 reg);
      },
      "node 0 must split on a feature into two later nodes", "a tree that loops");
  throwsWith(
      [&] {
        pipeline(1,
                 "[{\"type\": \"DecisionTreeRegressor\", " + flags + ", \"trees\": [" + stump("0, 1, 2", 0, "\"big\"") +
                     "]}]",
                 reg);
      },
      "'steps[0].trees[0].threshold[0]' must be a number, \"inf\" or \"-inf\"", "bad threshold");
  throwsWith(
      [&] {
        pipeline(1, "[{\"type\": \"DecisionTreeRegressor\", " + flags + ", \"trees\": [" + stump("0, 1") + "]}]", reg);
      },
      "'steps[0].trees[0].value' has 2 values; expected 3", "value width");
  throwsWith(
      [&] {
        pipeline(1, "[{\"type\": \"IsolationForest\", " + flags + ", \"trees\": [" + stump("0, 1, 2") + "]}]", reg);
      },
      "step 0 (IsolationForest) is for anomaly_detection but 'output.task' is regression", "task must match");
}

}  // namespace lktest

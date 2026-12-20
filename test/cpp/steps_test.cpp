// Steps built by hand: scalers, imputers, encoders, linear models, inverse_transform, string
// categories, run errors, multilabel and output-code classifiers, score.

#include "TestSupport.h"

namespace lktest {

// Each step against values worked out by hand from sklearn's formulas.
void testSteps() {
  std::printf("steps\n");
  auto standard = pipeline(2, "[{\"type\": \"StandardScaler\", \"mean\": [1, -2], \"scale\": [2, 4]}]", kTransform);
  check(sameValues(runRows(*standard, Method::Transform, {5, 2, nan, -2}), {2, 1, nan, 0}),
        "StandardScaler, NaN passes through");
  auto noMean = pipeline(1, "[{\"type\": \"StandardScaler\", \"mean\": null, \"scale\": [4]}]", kTransform);
  check(sameValues(runRows(*noMean, Method::Transform, {2}), {0.5}), "StandardScaler with_mean=False");

  auto minMax =
      pipeline(1, "[{\"type\": \"MinMaxScaler\", \"scale\": [0.5], \"min\": [-1], \"clip\": [-1, 1]}]", kTransform);
  check(sameValues(runRows(*minMax, Method::Transform, {2, 10, -4, nan}), {0, 1, -1, nan}), "MinMaxScaler with clip");
  auto maxAbs = pipeline(1, "[{\"type\": \"MaxAbsScaler\", \"scale\": [4], \"clip\": true}]", kTransform);
  check(sameValues(runRows(*maxAbs, Method::Transform, {2, -8, 9}), {0.5, -1, 1}), "MaxAbsScaler with clip");
  auto robust = pipeline(2, "[{\"type\": \"RobustScaler\", \"center\": null, \"scale\": [2, 10]}]", kTransform);
  check(sameValues(runRows(*robust, Method::Transform, {3, 5}), {1.5, 0.5}), "RobustScaler without centering");

  auto imputer = pipeline(3,
                          "[{\"type\": \"SimpleImputer\", \"missing_values\": null, \"statistics\": [1, null, 3],"
                          " \"keep_empty_features\": false, \"indicator\": [0, 1]}]",
                          kTransform);
  check(outputWidth(*imputer, Method::Transform) == 4, "imputer drops the empty column, adds indicators");
  check(sameValues(runRows(*imputer, Method::Transform, {nan, 5, nan, 7, nan, 8}), {1, 3, 1, 0, 7, 8, 0, 1}),
        "SimpleImputer fills, drops and indicates");
  auto keep = pipeline(2,
                       "[{\"type\": \"SimpleImputer\", \"missing_values\": null, \"statistics\": [0, 2],"
                       " \"keep_empty_features\": true, \"indicator\": null}]",
                       kTransform);
  check(sameValues(runRows(*keep, Method::Transform, {nan, nan}), {0, 2}), "keep_empty_features");
  auto sentinel = pipeline(1,
                           "[{\"type\": \"SimpleImputer\", \"missing_values\": -1, \"statistics\": [9],"
                           " \"keep_empty_features\": false, \"indicator\": null}]",
                           kTransform);
  check(sameValues(runRows(*sentinel, Method::Transform, {-1, 4}), {9, 4}), "numeric missing_values");
  throwsWith([&] { runRows(*sentinel, Method::Transform, {nan}); }, "doesn't accept missing values",
             "numeric missing_values rejects NaN");

  auto binarizer = pipeline(2, "[{\"type\": \"Binarizer\", \"threshold\": 0.5}]", kTransform);
  check(sameValues(runRows(*binarizer, Method::Transform, {0.5, 0.6, -1, 3}), {0, 1, 0, 1}),
        "Binarizer: 1 above the threshold, 0 at or below");
  throwsWith([&] { runRows(*binarizer, Method::Transform, {nan, 1}); }, "doesn't accept missing values",
             "Binarizer refuses NaN");
  auto l1 = pipeline(3, "[{\"type\": \"Normalizer\", \"norm\": \"l1\"}]", kTransform);
  check(sameValues(runRows(*l1, Method::Transform, {1, -2, 1, 0, 0, 0}), {0.25, -0.5, 0.25, 0, 0, 0}),
        "Normalizer l1; a zero row stays zero");
  auto l2 = pipeline(2, "[{\"type\": \"Normalizer\", \"norm\": \"l2\"}]", kTransform);
  check(sameValues(runRows(*l2, Method::Transform, {3, -4}), {0.6, -0.8}), "Normalizer l2");
  auto maxNorm = pipeline(2, "[{\"type\": \"Normalizer\", \"norm\": \"max\"}]", kTransform);
  check(sameValues(runRows(*maxNorm, Method::Transform, {2, -8, 1e-20, 0}), {0.25, -1, 1e-20, 0}),
        "Normalizer max; a norm under 10 * DBL_EPSILON counts as 1");
  throwsWith([&] { runRows(*maxNorm, Method::Transform, {INFINITY, 1}); }, "'x0' is infinite",
             "Normalizer refuses infinities");
  auto select = pipeline(4, "[{\"type\": \"SelectKBest\", \"support\": [1, 3], \"allow_nan\": false}]", kTransform);
  check(outputWidth(*select, Method::Transform) == 2, "selector output width");
  check(sameValues(runRows(*select, Method::Transform, {1, 2, 3, 4}), {2, 4}), "selector keeps its columns");
  throwsWith([&] { runRows(*select, Method::Transform, {1, nan, 3, 4}); }, "doesn't accept missing values",
             "selector without allow_nan refuses NaN");
  auto variance = pipeline(2, "[{\"type\": \"VarianceThreshold\", \"support\": [0], \"allow_nan\": true}]", kTransform);
  check(sameValues(runRows(*variance, Method::Transform, {nan, 1, INFINITY, 2}), {nan, INFINITY}),
        "selector with allow_nan passes NaN and infinities");

  auto kbins = pipeline(
      1,
      "[{\"type\": \"KBinsDiscretizer\", \"bin_edges\": [[0, 1, 2, 3]], \"encode\": \"ordinal\", \"float32\": false}]",
      kTransform);
  check(sameValues(runRows(*kbins, Method::Transform, {-5, 1, 2.5, 9}), {0, 1, 2, 2}),
        "KBinsDiscretizer: an edge belongs to the bin above it; outside values go to the end bins");
  auto kbinsHot = pipeline(
      1,
      "[{\"type\": \"KBinsDiscretizer\", \"bin_edges\": [[0, 1, 2, 3]], \"encode\": \"onehot\", \"float32\": false}]",
      kTransform);
  check(sameValues(runRows(*kbinsHot, Method::Transform, {1.5}), {0, 1, 0}), "KBinsDiscretizer one-hot");
  auto kbins32 = pipeline(
      1, "[{\"type\": \"KBinsDiscretizer\", \"bin_edges\": [[0, 0.1, 1]], \"encode\": \"ordinal\", \"float32\": true}]",
      kTransform);
  check(sameValues(runRows(*kbins32, Method::Transform, {0.1}), {1}),
        "KBinsDiscretizer float32: 0.1 rounds up past the edge 0.1");
  auto poly =
      pipeline(2,
               "[{\"type\": \"PolynomialFeatures\", \"terms\": [[-1, -1], [-1, 0], [-1, 1], [1, 0], [1, 1], [2, 1]], "
               "\"output\": [0, 1, 2, 3, 4, 5]}]",
               kTransform);
  check(sameValues(runRows(*poly, Method::Transform, {2, 3}), {1, 2, 3, 4, 6, 9}), "PolynomialFeatures degree 2");
  auto yeo = pipeline(1,
                      "[{\"type\": \"PowerTransformer\", \"method\": \"yeo-johnson\", \"lambdas\": [0], "
                      "\"mean\": null, \"scale\": null}]",
                      kTransform);
  const auto y = runRows(*yeo, Method::Transform, {std::expm1(1.0), nan});
  check(std::fabs(y[0] - 1) < 1e-15 && std::isnan(y[1]), "Yeo-Johnson with lambda 0 is log1p; NaN passes");
  auto boxCox = pipeline(1,
                         "[{\"type\": \"PowerTransformer\", \"method\": \"box-cox\", \"lambdas\": [1], "
                         "\"mean\": [1], \"scale\": [2]}]",
                         kTransform);
  check(std::fabs(runRows(*boxCox, Method::Transform, {5})[0] - 1.5) < 1e-14, "Box-Cox with lambda 1, standardized");
  throwsWith([&] { runRows(*boxCox, Method::Transform, {0}); }, "strictly positive", "Box-Cox refuses 0");
  auto target = pipeline(1,
                         "[{\"type\": \"TargetEncoder\", \"categories\": [[1, 2]], \"encodings\": [[[0.1, 0.9], "
                         "[0.3, 0.7]]], \"unknown\": [0.5, 0.5]}]",
                         kTransform);
  check(sameValues(runRows(*target, Method::Transform, {2, 7, nan}), {0.3, 0.7, 0.5, 0.5, 0.5, 0.5}),
        "TargetEncoder: a category's values, else the target mean");

  auto pca = pipeline(2,
                      "[{\"type\": \"PCA\", \"components\": [[1, 0], [0.5, 0.5]], \"offset\": [1, 2], "
                      "\"scale\": [2, 1]}]",
                      kTransform);
  check(sameValues(runRows(*pca, Method::Transform, {3, 5}), {1, 2}), "PCA: project, subtract the offset, whiten");
  check(!pca->transformers[0]->exact(), "PCA is held to the tolerance");
  const double row[] = {3, -5};
  check(pca->transformers[0]->magnitude(row) == 6,
        "PCA magnitude: the largest of (|1.5| + |2.5| + |2|) / 1 and (3 + 1) / 2");
  auto svd = pipeline(2, "[{\"type\": \"TruncatedSVD\", \"components\": [[2, -1]]}]", kTransform);
  check(sameValues(runRows(*svd, Method::Transform, {3, 4}), {2}), "TruncatedSVD");
  throwsWith([&] { runRows(*svd, Method::Transform, {nan, 4}); }, "doesn't accept missing values",
             "TruncatedSVD refuses NaN");

  auto kmeans =
      pipeline(2, "[{\"type\": \"KMeans\", \"centers\": [[0, 0], [3, 4], [0, 0]], \"center_norms\": [0, 25, 0]}]",
               "{\"task\": \"clustering\", \"methods\": [\"predict\", \"transform\"]}");
  check(sameValues(runRows(*kmeans, Method::Predict, {3, 4, 1, 1}), {1, 0}),
        "KMeans predict: the nearest centre, the first of two equal ones");
  check(sameValues(runRows(*kmeans, Method::Transform, {3, 4}), {5, 0, 5}), "KMeans transform: distances");
  check(transformNames(*kmeans).size() == 3 && transformNames(*kmeans)[1] == "distance1", "KMeans transform names");
  throwsWith([&] { runRows(*kmeans, Method::Predict, {nan, 1}); }, "doesn't accept missing values",
             "KMeans refuses NaN");

  // 0.20: the nearest centre without transform, Birch's labels, and
  // BisectingKMeans's tree.
  const std::string cl = "{\"task\": \"clustering\", \"methods\": [\"predict\"]}";
  auto meanShift =
      pipeline(2, "[{\"type\": \"MeanShift\", \"centers\": [[0, 0], [3, 4]], \"center_norms\": [0, 25]}]", cl);
  check(sameValues(runRows(*meanShift, Method::Predict, {3, 3, 0, 1}), {1, 0}) &&
            !supports(*meanShift, Method::Transform),
        "MeanShift: predict, no transform");
  auto birch = pipeline(2,
                        "[{\"type\": \"Birch\", \"centers\": [[0, 0], [3, 4], [1, 0]], \"center_norms\": [0, 25, 1], "
                        "\"labels\": [1, 0, 1]}]",
                        "{\"task\": \"clustering\", \"methods\": [\"predict\", \"transform\"]}");
  check(sameValues(runRows(*birch, Method::Predict, {3, 4, 1, 0, 0, 0}), {0, 1, 1}) &&
            sameValues(runRows(*birch, Method::Transform, {3, 4}), {5, 0, std::sqrt(20.0)}),
        "Birch: a subcluster's label, distances to subclusters");
  throwsWith(
      [&] {
        pipeline(2, "[{\"type\": \"Birch\", \"centers\": [[0, 0]], \"center_norms\": [0], \"labels\": [1]}]", cl);
      },
      "'steps[0].labels[0]' must be a whole number from 0 to 0", "Birch labels past its subclusters");
  // Root 0 splits into 1 ([0, 0], a leaf: cluster 2) and 2, which splits into
  // 3 ([4, 0], cluster 0) and 4 ([4, 4], cluster 1).
  const std::string tree =
      "\"centers\": [[4, 0], [4, 4], [0, 0]], \"center_norms\": [16, 32, 0], "
      "\"node_centers\": [[2, 1], [0, 0], [4, 2], [4, 0], [4, 4]], \"node_center_norms\": [5, 0, 20, 16, 32], ";
  auto bisect = [&](const std::string& nodes) {
    return pipeline(2, "[{\"type\": \"BisectingKMeans\", " + tree + nodes + "}]",
                    "{\"task\": \"clustering\", \"methods\": [\"predict\", \"transform\"]}");
  };
  auto bkm = bisect("\"left\": [1, -1, 3, -1, -1], \"right\": [2, -1, 4, -1, -1], \"label\": [-1, 2, -1, 0, 1]");
  check(sameValues(runRows(*bkm, Method::Predict, {0, 1, 5, 0, 4, 5}), {2, 0, 1}) &&
            sameValues(runRows(*bkm, Method::Transform, {4, 0}), {0, 4, 4}),
        "BisectingKMeans: down the tree; transform as KMeans");
  throwsWith(
      [&] { bisect("\"left\": [1, -1, 0, -1, -1], \"right\": [2, -1, 4, -1, -1], \"label\": [-1, 2, -1, 0, 1]"); },
      "must name nodes after node 2", "a tree that loops");
  throwsWith(
      [&] { bisect("\"left\": [1, -1, 3, -1, -1], \"right\": [2, -1, -1, -1, -1], \"label\": [-1, 2, -1, 0, 1]"); },
      "must both be -1 or neither", "a node with one child");
  throwsWith(
      [&] { bisect("\"left\": [1, -1, 3, -1, -1], \"right\": [2, -1, 4, -1, -1], \"label\": [-1, 2, 0, 0, 1]"); },
      "must be a cluster at a leaf, -1 elsewhere", "a label on an inner node");
  throwsWith(
      [&] { bisect("\"left\": [1, -1, 3, -1, -1], \"right\": [2, -1, 4, -1, -1], \"label\": [-1, 3, -1, 0, 1]"); },
      "'steps[0].label[1]' must be a whole number from -1 to 2", "a leaf's label past the clusters");

  // Ensembles: members are pipelines of their own.
  const std::string lin = "{\"type\": \"LinearRegression\", \"coef\": [";
  auto voting = pipeline(
      2,
      "[{\"type\": \"VotingRegressor\", \"weights\": [1, 3], \"estimators\": ["
      "{\"name\": \"a\", \"steps\": [" +
          lin +
          "1, 0], \"intercept\": 0}]},"
          "{\"name\": \"b\", \"steps\": [{\"type\": \"StandardScaler\", \"mean\": [1, 1], \"scale\": [2, 2]}, " +
          lin + "0, 1], \"intercept\": 4}]}]}]",
      "{\"task\": \"regression\", \"methods\": [\"predict\", \"transform\"]}");
  // a: 3; b: (5 - 1) / 2 + 4 = 6; (1 * 3 + 3 * 6) / 4 = 5.25
  check(sameValues(runRows(*voting, Method::Predict, {3, 5}), {5.25}), "VotingRegressor: weighted average");
  check(sameValues(runRows(*voting, Method::Transform, {3, 5}), {3, 6}), "VotingRegressor transform: each member");
  check(transformNames(*voting) == std::vector<std::string>{"votingregressor_a", "votingregressor_b"},
        "VotingRegressor transform names");
  throwsWith([&] { runRows(*voting, Method::Predict, {nan, 1}); },
             "step 0 (VotingRegressor), estimator 'a': step 0 (LinearRegression) doesn't accept missing values",
             "a member's step names itself in a value error");

  const std::string lr = "{\"type\": \"LogisticRegression\", \"proba\": \"logistic\", \"intercept\": [0], \"coef\": ";
  const std::string twoClasses = "{\"task\": \"classification\", \"classes\": [\"no\", \"yes\"], \"methods\": ";
  auto hard = pipeline(1,
                       "[{\"type\": \"VotingClassifier\", \"voting\": \"hard\", \"weights\": null, \"estimators\": ["
                       "{\"name\": \"up\", \"steps\": [" +
                           lr + "[[1]]}]}, {\"name\": \"down\", \"steps\": [" + lr + "[[-1]]}]}]}]",
                       twoClasses + "[\"predict\", \"transform\"]}");
  check(sameValues(runRows(*hard, Method::Predict, {2}), {0}), "hard voting: a tie goes to the first class");
  check(sameValues(runRows(*hard, Method::Transform, {2}), {1, 0}), "hard voting transform: each member's class");

  auto stack =
      pipeline(1,
               "[{\"type\": \"StackingClassifier\", \"stack_methods\": [\"predict_proba\", \"decision_function\"], "
               "\"passthrough\": true, \"estimators\": [{\"name\": \"p\", \"steps\": [" +
                   lr +
                   "[[1]]}]}, "
                   "{\"name\": \"d\", \"steps\": [" +
                   lr + "[[2]]}]}], \"final_estimator\": {\"steps\": [" + lr + "[[1, 1, 1]]}]}}]",
               twoClasses + "[\"predict\", \"decision_function\", \"transform\"]}");
  // p keeps its second probability, expit(0) = 0.5; d gives 2 * 0 = 0; then x.
  check(sameValues(runRows(*stack, Method::Transform, {0}), {0.5, 0, 0}), "stacking transform");
  check(sameValues(runRows(*stack, Method::DecisionFunction, {0}), {0.5}), "stacking: the final estimator");
  check(transformNames(*stack) == std::vector<std::string>{"stackingclassifier_p", "stackingclassifier_d", "x0"},
        "stacking transform names");

  // Errors name the member and the field.
  const std::string x = "[{\"name\": \"x\", \"type\": \"number\"}]";
  const std::string reg = "{\"task\": \"regression\", \"methods\": [\"predict\"]}";
  auto votingDoc = [&](const std::string& members, const std::string& weights = "null") {
    return doc(kHeader, x,
               "[{\"type\": \"VotingRegressor\", \"weights\": " + weights + ", \"estimators\": " + members + "}]", reg);
  };
  const std::string member = "{\"name\": \"a\", \"steps\": [" + lin + "2], \"intercept\": 1}]}";
  throwsWith([&] { load(votingDoc("[]")); }, "'steps[0].estimators' must not be empty", "no members");
  throwsWith([&] { load(votingDoc("[1]")); }, "'steps[0].estimators' must be an array of objects",
             "member not an object");
  throwsWith([&] { load(votingDoc("[" + member + "]", "[1, 2]")); },
             "'steps[0].weights' has 2 values but 'estimators' has 1", "weights per member");
  throwsWith([&] { load(votingDoc("[{\"name\": \"a\", \"steps\": [{\"type\": \"TSNE\"}]}]")); },
             "step 0 (VotingRegressor), estimator 'a': step 0 (TSNE) is not supported", "unsupported member step");
  throwsWith([&] { load(votingDoc("[{\"name\": \"a\", \"steps\": [" + lr + "[[1]]}]}]")); },
             "estimator 'a': step 0 (LogisticRegression) is for classification but VotingRegressor needs regression",
             "member for the wrong task");
  throwsWith(
      [&] {
        load(votingDoc(
            "[{\"name\": \"a\", \"steps\": [{\"type\": \"StandardScaler\", \"mean\": [0], \"scale\": [1]}]}]"));
      },
      "step 0 (VotingRegressor), estimator 'a' has no final estimator", "member without an estimator");
  throwsWith([&] { load(votingDoc("[{\"name\": \"a\", \"steps\": [" + lin + "1, 2], \"intercept\": 1}]}]")); },
             "'steps[0].estimators[0].steps[0].coef' has 2 values", "member step paths");
  throwsWith(
      [&] {
        load(doc(kHeader, x,
                 "[{\"type\": \"StackingRegressor\", \"stack_methods\": [\"predict_proba\"], \"passthrough\": false, "
                 "\"estimators\": [" +
                     member + "], \"final_estimator\": {\"steps\": [" + lin + "1], \"intercept\": 0}]}}]",
                 reg));
      },
      "estimator 'a' has no predict_proba", "stack method the member lacks");
  throwsWith(
      [&] {
        load(doc(kHeader, x,
                 "[{\"type\": \"StackingRegressor\", \"stack_methods\": [], \"passthrough\": false, \"estimators\": [" +
                     member + "], \"final_estimator\": {\"steps\": [" + lin + "1], \"intercept\": 0}]}}]",
                 reg));
      },
      "'steps[0].stack_methods' must have one entry per estimator (1)", "stack methods per member");
  throwsWith(
      [&] {
        load(doc(kHeader, x,
                 "[{\"type\": \"StackingRegressor\", \"stack_methods\": [\"predict\"], \"passthrough\": false, "
                 "\"estimators\": [" +
                     member + "], \"final_estimator\": {\"steps\": [" + lin + "1, 1], \"intercept\": 0}]}}]",
                 reg));
      },
      "'steps[0].final_estimator.steps[0].coef' has 2 values", "final estimator reads the members' outputs");
  throwsWith(
      [&] {
        load(doc(kHeader, "[{\"name\": \"c\", \"type\": \"category\"}]",
                 "[{\"type\": \"StackingRegressor\", \"stack_methods\": [\"predict\"], \"passthrough\": true, "
                 "\"estimators\": [{\"name\": \"a\", \"steps\": [{\"type\": \"OrdinalEncoder\", \"categories\": "
                 "[[\"p\"]], \"codes\": [[0]], \"unknown_error\": false, \"unknown_value\": -1}, " +
                     lin + "1], \"intercept\": 0}]}], \"final_estimator\": {\"steps\": [" + lin +
                     "1, 1], \"intercept\": 0}]}}]",
                 reg));
      },
      "passes its input through to the final estimator, but its column 'c' holds category strings",
      "passthrough refuses strings");

  // OneVsRestClassifier: a binary member per class.
  const std::string abc = "{\"task\": \"classification\", \"classes\": [\"a\", \"b\", \"c\"], \"methods\": ";
  auto ovr = pipeline(1,
                      "[{\"type\": \"OneVsRestClassifier\", \"response\": \"decision_function\", \"estimators\": ["
                      "{\"name\": \"a\", \"steps\": [" +
                          lr + "[[1]]}]}, {\"name\": \"b\", \"steps\": [" + lr +
                          "[[2]]}]}, "
                          "{\"name\": \"c\", \"steps\": [" +
                          lr + "[[2]]}]}]}]",
                      abc + "[\"predict\", \"predict_proba\", \"decision_function\"]}");
  check(sameValues(runRows(*ovr, Method::DecisionFunction, {1}), {1, 2, 2}), "OvR decision: each member");
  check(sameValues(runRows(*ovr, Method::Predict, {1}), {1}), "OvR predict: the first of two equal scores");
  const auto op = runRows(*ovr, Method::PredictProba, {0});
  check(op.size() == 3 && std::fabs(op[0] - 1.0 / 3) < 1e-15, "OvR proba: second probabilities, normalized");
  throwsWith(
      [&] {
        load(
            doc(kHeader, x,
                "[{\"type\": \"OneVsRestClassifier\", \"response\": \"decision_function\", \"estimators\": [{\"name\": "
                "\"a\", \"steps\": [" +
                    lr + "[[1]]}]}]}]",
                abc + "[\"predict\"]}"));
      },
      "'steps[0].estimators' must have 3 entries (one per class)", "OvR members per class");
  // scikit-learn before 1.8 takes the last of tied classes ("ties": "last"),
  // and before 1.7 divides a predict_proba row summing to 0 by 0.
  const auto ovrSame = [&](const std::string& fields) {
    return pipeline(1,
                    "[{\"type\": \"OneVsRestClassifier\", \"response\": \"predict_proba\"" + fields +
                        ", \"estimators\": [{\"name\": \"a\", \"steps\": [" + lr +
                        "[[1]]}]}, {\"name\": \"b\", \"steps\": [" + lr + "[[1]]}]}, {\"name\": \"c\", \"steps\": [" +
                        lr + "[[1]]}]}]}]",
                    abc + "[\"predict\", \"predict_proba\"]}");
  };
  auto old = ovrSame(", \"ties\": \"last\", \"zero_sum\": \"nan\"");
  auto current = ovrSame("");
  check(
      sameValues(runRows(*old, Method::Predict, {1}), {2}) && sameValues(runRows(*current, Method::Predict, {1}), {0}),
      "OvR ties: the last with \"ties\": \"last\", else the first");
  const auto zeroOld = runRows(*old, Method::PredictProba, {-1000});
  check(std::isnan(zeroOld[0]) && std::isnan(zeroOld[2]) &&
            sameValues(runRows(*current, Method::PredictProba, {-1000}), {0, 0, 0}),
        "OvR proba summing to 0: NaN with \"zero_sum\": \"nan\", else 0");
  throwsWith([&] { ovrSame(", \"ties\": \"middle\""); }, "'steps[0].ties' must be \"first\" or \"last\"",
             "OvR bad ties");
  throwsWith([&] { ovrSame(", \"zero_sum\": 0"); }, "'steps[0].zero_sum' must be \"zero\" or \"nan\"",
             "OvR bad zero_sum");

  // OneVsOneClassifier: pairs (a, b), (a, c), (b, c) with decisions 1, -2, 3.
  // Votes: b, a, c (one each). Sums: a = -1 + 2 = 1, b = 1 - 3 = -2,
  // c = -2 + 3 = 1. Decision: votes + sum / (3 * (|sum| + 1)).
  const auto ovoMember = [&](const char* name, const char* w) {
    return std::string("{\"name\": \"") + name + "\", \"steps\": [" + lr + "[[" + w + "]]}]}";
  };
  const std::string ovoSteps =
      "[{\"type\": \"OneVsOneClassifier\", \"response\": \"decision_function\", "
      "\"estimators\": [" +
      ovoMember("a vs b", "1") + ", " + ovoMember("a vs c", "-2") + ", " + ovoMember("b vs c", "3") + "]}]";
  auto ovo = pipeline(1, ovoSteps, abc + "[\"predict\", \"decision_function\"]}");
  const auto od = runRows(*ovo, Method::DecisionFunction, {1});
  check(od.size() == 3 && od[0] == 1 + 1.0 / (3 * 2.0) && od[1] == 1 + -2.0 / (3 * 3.0) && od[2] == od[0],
        "OvO decision: votes plus squashed confidence sums");
  check(sameValues(runRows(*ovo, Method::Predict, {1}), {0}), "OvO predict: the first of two equal decisions");
  throwsWith([&] { load(doc(kHeader, x, ovoSteps, abc + "[\"predict_proba\"]}")); }, "predict_proba",
             "OvO has no predict_proba");
  throwsWith(
      [&] {
        load(doc(kHeader, x,
                 "[{\"type\": \"OneVsOneClassifier\", \"response\": \"decision_function\", \"estimators\": [" +
                     ovoMember("a vs b", "1") + "]}]",
                 abc + "[\"predict\"]}"));
      },
      "'steps[0].estimators' must have 3 entries (one per pair of classes)", "OvO members per pair");

  // CalibratedClassifierCV: per fold, calibrators on the member's scores.
  auto calibrated = pipeline(
      1,
      "[{\"type\": \"CalibratedClassifierCV\", \"method\": \"isotonic\", \"calibrated\": [{\"steps\": [" + lr +
          "[[1]]}], \"response\": \"decision_function\", \"logit\": false, \"classes\": [0, 1], \"calibrators\": [{"
          "\"x\": [-1, 1], \"y\": [0.2, 0.6], \"low\": -1, \"high\": 1}]}]}]",
      twoClasses + "[\"predict\", \"predict_proba\"]}");
  // decision 0.5: 0.2 + 0.75 * 0.4 = 0.5; decision 3 clips to 1: 0.6.
  const auto cp = runRows(*calibrated, Method::PredictProba, {0.5, 3});
  check(std::fabs(cp[1] - 0.5) < 1e-15 && std::fabs(cp[0] - 0.5) < 1e-15 && std::fabs(cp[3] - 0.6) < 1e-15,
        "isotonic calibration: interpolated, clipped");
  auto sigmoid =
      pipeline(1,
               "[{\"type\": \"CalibratedClassifierCV\", \"method\": \"sigmoid\", \"calibrated\": [{\"steps\": [" + lr +
                   "[[1]]}], \"response\": \"predict_proba\", \"logit\": true, \"classes\": [0, 1], \"calibrators\": [{"
                   "\"a\": -1, \"b\": 0}]}]}]",
               twoClasses + "[\"predict_proba\"]}");
  // logit(expit(x)) = x, then expit(x): the member's probability back.
  const auto sp = runRows(*sigmoid, Method::PredictProba, {0.75});
  check(std::fabs(sp[1] - 1 / (1 + std::exp(-0.75))) < 1e-15, "sigmoid calibration of a logit");
  throwsWith(
      [&] {
        load(doc(kHeader, x,
                 "[{\"type\": \"CalibratedClassifierCV\", \"method\": \"isotonic\", \"calibrated\": [{\"steps\": [" +
                     lr +
                     "[[1]]}], \"response\": \"decision_function\", \"logit\": false, \"classes\": [0, 1], "
                     "\"calibrators\": [{\"x\": [1, 1], \"y\": [0, 1], \"low\": 1, \"high\": 1}]}]}]",
                 twoClasses + "[\"predict\"]}"));
      },
      "'steps[0].calibrated[0].calibrators[0].x' must be increasing", "isotonic thresholds increase");
  throwsWith(
      [&] {
        load(doc(kHeader, x,
                 "[{\"type\": \"CalibratedClassifierCV\", \"method\": \"sigmoid\", \"calibrated\": [{\"steps\": [" +
                     lr +
                     "[[1]]}], \"response\": \"decision_function\", \"logit\": false, \"classes\": [0, 5], "
                     "\"calibrators\": [{\"a\": 1, \"b\": 0}]}]}]",
                 twoClasses + "[\"predict\"]}"));
      },
      "'steps[0].calibrated[0].classes", "calibrated classes in range");

  // TransformedTargetRegressor: the regressor, then the inverse operations.
  auto ttr =
      pipeline(1,
               "[{\"type\": \"TransformedTargetRegressor\", \"regressor\": {\"steps\": [" + lin +
                   "2], \"intercept\": 1}]}, \"inverse\": [{\"op\": \"multiply\", \"value\": 3}, {\"op\": \"add\", "
                   "\"value\": -1}, {\"op\": \"expm1\"}]}]",
               reg);
  check(sameValues(runRows(*ttr, Method::Predict, {0}), {std::expm1(2.0)}), "target: (2 * 0 + 1) * 3 - 1, expm1");
  throwsWith(
      [&] {
        load(doc(kHeader, x,
                 "[{\"type\": \"TransformedTargetRegressor\", \"regressor\": {\"steps\": [" + lin +
                     "2], \"intercept\": 1}]}, \"inverse\": [{\"op\": \"tanh\"}]}]",
                 reg));
      },
      "'steps[0].inverse[0].op' must be add, subtract", "unknown inverse operation");
  throwsWith(
      [&] {
        load(doc(kHeader, x,
                 "[{\"type\": \"TransformedTargetRegressor\", \"regressor\": {\"steps\": [" + lin +
                     "2], \"intercept\": 1}]}, \"inverse\": [{\"op\": \"divide\", \"value\": 0}]}]",
                 reg));
      },
      "'steps[0].inverse[0].value' must not be 0", "division by zero");
  // "transformer" (0.22): steps on the target, inverted last first.
  const auto ttrSteps = [&](const std::string& steps) {
    return pipeline(1,
                    "[{\"type\": \"TransformedTargetRegressor\", \"regressor\": {\"steps\": [" + lin +
                        "2], \"intercept\": 1}]}, \"transformer\": " + steps + "}]",
                    reg);
  };
  auto scaled = ttrSteps(
      "[{\"type\": \"StandardScaler\", \"mean\": [10], \"scale\": [4]}, {\"type\": \"MaxAbsScaler\", "
      "\"scale\": [0.5], \"clip\": false}]");
  check(sameValues(runRows(*scaled, Method::Predict, {1}), {(3 * 0.5) * 4 + 10}),
        "target steps: MaxAbsScaler's inverse, then StandardScaler's");
  throwsWith([&] { ttrSteps("[]"); }, "transformer' must be a non-empty array", "target steps: none");
  throwsWith([&] { ttrSteps("[{\"type\": \"Normalizer\", \"norm\": \"l2\"}]"); },
             "the target's step 0 (Normalizer) has no inverse_transform", "target steps: no inverse");

  // Multi-output regression: output.targets values per row.
  const std::string twoTargets = "{\"task\": \"regression\", \"targets\": 2, \"methods\": [\"predict\"]}";
  const std::string perTarget =
      "[{\"type\": \"MultiOutputRegressor\", \"estimators\": [{\"name\": \"0\", \"steps\": [" + lin +
      "2], \"intercept\": 1}]}, {\"name\": \"1\", \"steps\": [" + lin + "-1], \"intercept\": 0}]}]}]";
  auto multi = load(doc(kHeader, x, perTarget, twoTargets));
  check(multi->targets == 2 && sameValues(runRows(*multi, Method::Predict, {3, 0}), {7, -3, 1, 0}),
        "MultiOutputRegressor: one value per target, per row");
  throwsWith([&] { load(doc(kHeader, x, perTarget, reg)); }, "'output.targets' is 1 but the model predicts 2",
             "targets must match the model");
  throwsWith([&] { load(doc(kHeader, x, "[" + lin + "2], \"intercept\": 1}]", twoTargets)); },
             "'output.targets' is 2 but the model predicts 1", "a single-target model");
  throwsWith(
      [&] {
        load(doc(kHeader, x, "[" + lin + "2], \"intercept\": 1}]",
                 "{\"task\": \"regression\", \"targets\": 0, \"methods\": [\"predict\"]}"));
      },
      "'output.targets' must be a whole number from 1", "targets range");
  throwsWith(
      [&] {
        load(doc(kHeader, x, "[" + lr + "[[1]]}]",
                 "{\"task\": \"classification\", \"classes\": [0, 1], \"targets\": 2, \"methods\": [\"predict\"]}"));
      },
      "'output.targets' can be more than 1 only when output.task is regression", "targets on a classifier");

  const std::string binary =
      "{\"task\": \"classification\", \"classes\": [\"no\", \"yes\"], \"methods\": "
      "[\"predict\", \"predict_proba\", \"decision_function\"]}";
  auto logistic = pipeline(2,
                           "[{\"type\": \"LogisticRegression\", \"coef\": [[1, -1]], \"intercept\": [0.5], \"proba\": "
                           "\"logistic\"}]",
                           binary);
  check(sameValues(runRows(*logistic, Method::DecisionFunction, {2, 1, 0, 3}), {1.5, -2.5}), "binary decision");
  check(sameValues(runRows(*logistic, Method::Predict, {2, 1, 0, 3}), {1, 0}), "binary predict");
  const auto p = runRows(*logistic, Method::PredictProba, {0, 0.5});
  check(p.size() == 2 && p[0] == 0.5 && p[1] == 0.5, "expit(0) = 0.5");

  auto multinomialBinary = pipeline(1,
                                    "[{\"type\": \"LogisticRegression\", \"coef\": [[1]], \"intercept\": [0], "
                                    "\"proba\": \"softmax\"}]",
                                    binary);
  const auto mb = runRows(*multinomialBinary, Method::PredictProba, {1});
  check(std::fabs(mb[1] - 1 / (1 + std::exp(-2.0))) < 1e-15, "softmax of [-d, d] for a binary multinomial model");

  const std::string three =
      "{\"task\": \"classification\", \"classes\": [\"a\", \"b\", \"c\"], \"methods\": "
      "[\"predict\", \"predict_proba\", \"decision_function\"]}";
  auto softmax = pipeline(1,
                          "[{\"type\": \"LogisticRegression\", \"coef\": [[1], [0], [-1]], \"intercept\": [0, 0, 0],"
                          " \"proba\": \"softmax\"}]",
                          three);
  const auto sm = runRows(*softmax, Method::PredictProba, {0});
  check(sm.size() == 3 && sm[0] == sm[1] && sm[1] == sm[2] && std::fabs(sm[0] - 1.0 / 3) < 1e-16,
        "softmax of equal scores is uniform");
  check(sameValues(runRows(*softmax, Method::Predict, {2, -2}), {0, 2}), "multiclass argmax");

  auto huber = pipeline(1,
                        "[{\"type\": \"SGDClassifier\", \"coef\": [[1], [0], [-1]], \"intercept\": [-5, -5, -5],"
                        " \"proba\": \"modified_huber\"}]",
                        three);
  check(sameValues(runRows(*huber, Method::PredictProba, {0}), {1.0 / 3, 1.0 / 3, 1.0 / 3}),
        "modified_huber: all-zero row becomes uniform");
  auto svc = pipeline(1, "[{\"type\": \"LinearSVC\", \"coef\": [[1], [0], [-1]], \"intercept\": [0, 0, 0]}]",
                      "{\"task\": \"classification\", \"classes\": [1, 2, 3], \"methods\": [\"predict\"]}");
  check(sameValues(runRows(*svc, Method::Predict, {0}), {0}), "argmax takes the first of tied classes");
  check(!supports(*svc, Method::PredictProba) && supports(*svc, Method::DecisionFunction), "LinearSVC methods");
}

// inverse_transform: each step's inverse, last step first; what each refuses;
// and the models that don't have one.
void testInverse() {
  std::printf("inverse_transform\n");
  const double nan = std::nan("");
  const Method inv = Method::InverseTransform;
  auto scaled = pipeline(2,
                         "[{\"type\": \"StandardScaler\", \"mean\": [1, 2], \"scale\": [2, 4]},"
                         " {\"type\": \"MaxAbsScaler\", \"scale\": [0.5, 2], \"clip\": false}]",
                         kTransform);
  check(supports(*scaled, inv) && inputWidth(*scaled, inv) == 2 && outputWidth(*scaled, inv) == 2 &&
            same(scaled->methods, {"transform", "inverse_transform"}),
        "a pipeline of scalers has inverse_transform");
  check(sameValues(runRows(*scaled, inv, {2, 1, nan, 0}), {3, 10, nan, 2}),
        "inverse_transform runs the last step's inverse first; the scalers pass NaN");
  check(sameValues(runRows(*scaled, inv, runRows(*scaled, Method::Transform, {3, 10})), {3, 10}),
        "inverse_transform undoes transform");
  throwsWith([&] { runRows(*scaled, inv, {1, 1, INFINITY, 0}); },
             "row 1: 'x0' is infinite, and step 1 (MaxAbsScaler)'s inverse_transform takes no infinite values",
             "the scalers refuse infinities");
  check(inspectModel(doc(kHeader, "[{\"name\": \"x\", \"type\": \"number\"}]",
                         "[{\"type\": \"MaxAbsScaler\", \"scale\": [2], \"clip\": false}]", kTransform)
                         .c_str(),
                     doc(kHeader, "[{\"name\": \"x\", \"type\": \"number\"}]",
                         "[{\"type\": \"MaxAbsScaler\", \"scale\": [2], \"clip\": false}]", kTransform)
                         .size())
                .methods == std::vector<std::string>{"transform"},
        "inspectModel leaves inverse_transform out");

  auto withEstimator = pipeline(1,
                                "[{\"type\": \"MaxAbsScaler\", \"scale\": [2], \"clip\": false},"
                                " {\"type\": \"LinearRegression\", \"coef\": [2], \"intercept\": 1}]",
                                "{\"task\": \"regression\", \"methods\": [\"predict\"]}");
  check(!supports(*withEstimator, inv), "a pipeline ending in an estimator has no inverse_transform");
  throwsWith([&] { runRows(*withEstimator, inv, {1}); },
             "this model has no inverse_transform (it supports: predict, score)",
             "inverse_transform where there is none");

  auto kbins = pipeline(1,
                        "[{\"type\": \"KBinsDiscretizer\", \"bin_edges\": [[0, 1, 3]], \"encode\": \"ordinal\","
                        " \"float32\": false}]",
                        kTransform);
  check(sameValues(runRows(*kbins, inv, {0, 1, 1.9}), {0.5, 2, 2}), "KBinsDiscretizer: bin centres, bins truncated");
  throwsWith([&] { runRows(*kbins, inv, {2}); }, "'x0' has bin 2 but step 0 (KBinsDiscretizer) has bins 0 to 1",
             "KBinsDiscretizer: a bin out of range");
  throwsWith([&] { runRows(*kbins, inv, {nan}); },
             "'x0' is missing (NaN), and step 0 (KBinsDiscretizer)'s inverse_transform needs finite values",
             "KBinsDiscretizer refuses NaN");
  auto kbinsHot = pipeline(1,
                           "[{\"type\": \"KBinsDiscretizer\", \"bin_edges\": [[0, 1, 3]], \"encode\": \"onehot\","
                           " \"float32\": false}]",
                           kTransform);
  check(sameValues(runRows(*kbinsHot, inv, {0, 1, 0.3, 0.2}), {2, 0.5}), "KBinsDiscretizer onehot: the largest");
  throwsWith([&] { runRows(*kbinsHot, inv, {0, 0}); }, "one-hot block of step 0 (KBinsDiscretizer) is all zeros",
             "KBinsDiscretizer onehot: an empty block");

  auto imputer = pipeline(3,
                          "[{\"type\": \"SimpleImputer\", \"missing_values\": null, \"statistics\": [1, null, 3],"
                          " \"keep_empty_features\": false, \"indicator\": [0, 1]}]",
                          kTransform);
  check(sameValues(runRows(*imputer, inv, {1, 3, 1, 0, 7, 8, 0, 1}), {nan, 0, 3, 7, nan, 8}),
        "SimpleImputer: values back in their columns, flagged ones missing");
  auto noIndicator = pipeline(1,
                              "[{\"type\": \"SimpleImputer\", \"missing_values\": null, \"statistics\": [1],"
                              " \"keep_empty_features\": false, \"indicator\": null}]",
                              kTransform);
  check(!supports(*noIndicator, inv), "SimpleImputer without add_indicator has no inverse_transform");

  auto pca = pipeline(2,
                      "[{\"type\": \"PCA\", \"components\": [[0.6, 0.8]], \"offset\": [0], \"scale\": null,"
                      " \"mean\": [1, 2], \"inverse_scale\": null}]",
                      kTransform);
  check(sameValues(runRows(*pca, inv, {5}), {4, 6}), "PCA: x @ components + mean");
  throwsWith([&] { runRows(*pca, inv, {nan}); }, "'pca0' is missing (NaN), and step 0 (PCA)'s inverse_transform",
             "PCA refuses NaN");
  auto oldPca =
      pipeline(2, "[{\"type\": \"PCA\", \"components\": [[0.6, 0.8]], \"offset\": [0], \"scale\": null}]", kTransform);
  check(!supports(*oldPca, inv), "a PCA from a file before 0.11 (no mean) has no inverse_transform");
  throwsWith(
      [&] {
        pipeline(2,
                 "[{\"type\": \"PCA\", \"components\": [[0.6, 0.8]], \"offset\": [0], \"scale\": [2],"
                 " \"mean\": [1, 2]}]",
                 kTransform);
      },
      "inverse_scale' is needed with 'mean' and 'scale'", "a whitened PCA with a mean needs inverse_scale");

  auto selector = pipeline(3, "[{\"type\": \"SelectKBest\", \"support\": [0, 2], \"allow_nan\": false}]", kTransform);
  check(sameValues(runRows(*selector, inv, {4, 5}), {4, 0, 5}), "a selector: zeros in the dropped columns");

  const std::string ordinal =
      "[{\"type\": \"OrdinalEncoder\", \"categories\": [[\"free\", \"pro\", null]], \"codes\": [[0, 1, -1]],"
      " \"unknown_error\": false, \"unknown_value\": 9}]";
  auto ord = withFeatures({{"plan", "category"}}, ordinal, kTransform);
  const double free = ord->categoryValue("free"), pro = ord->categoryValue("pro");
  check(sameValues(runRows(*ord, inv, {1, 0, -1, 9, 0.7}), {pro, free, nan, nan, free}),
        "OrdinalEncoder: categories, the missing one's code, unknown_value (missing), codes truncated");
  throwsWith([&] { runRows(*ord, inv, {3}); }, "'plan' has code 3, which no category of step 0 (OrdinalEncoder) has",
             "OrdinalEncoder: a code out of range");

  auto dropFirst = withFeatures({{"plan", "category"}},
                                "[{\"type\": \"OneHotEncoder\", \"categories\": [[\"free\", \"pro\", \"team\"]],"
                                " \"widths\": [2], \"columns\": [[null, 0, 1]], \"unknown\": [null],"
                                " \"unknown_error\": true}]",
                                kTransform);
  const double team = dropFirst->categoryValue("team");
  check(sameValues(runRows(*dropFirst, inv, {1, 0, 0, 1, 0, 0, 0.2, 0.7}),
                   {dropFirst->categoryValue("pro"), team, dropFirst->categoryValue("free"), team}),
        "OneHotEncoder: the largest column's category; an empty block is the dropped one");
  const std::string strict =
      "[{\"type\": \"OneHotEncoder\", \"categories\": [[\"free\", \"pro\"]], \"widths\": [2], \"columns\": [[0, 1]],"
      " \"unknown\": [null], \"unknown_error\": ";
  throwsWith([&] { runRows(*withFeatures({{"plan", "category"}}, strict + "true}]", kTransform), inv, {0, 0}); },
             "'plan' can't be inverted: its one-hot block of step 0 (OneHotEncoder) is all zeros, and its "
             "handle_unknown is 'error'",
             "OneHotEncoder: an empty block with handle_unknown='error'");
  const auto ignore = withFeatures({{"plan", "category"}}, strict + "false}]", kTransform);
  check(sameValues(runRows(*ignore, inv, {0, 0}), {nan}), "OneHotEncoder: an empty block is missing with 'ignore'");
  auto infrequent = withFeatures({{"plan", "category"}},
                                 "[{\"type\": \"OneHotEncoder\", \"categories\": [[\"free\", \"pro\", \"team\"]],"
                                 " \"widths\": [2], \"columns\": [[0, 1, 1]], \"unknown\": [null],"
                                 " \"unknown_error\": false}]",
                                 kTransform);
  check(!supports(*infrequent, inv), "OneHotEncoder with infrequent categories has no inverse_transform");
  auto strings = withFeatures({{"plan", "category"}},
                              "[{\"type\": \"SimpleImputer\", \"missing_values\": null, \"statistics\": [\"free\"],"
                              " \"keep_empty_features\": false, \"indicator\": [0]}]",
                              kTransform);
  check(!supports(*strings, inv), "no inverse_transform for a transform that writes strings");
}

void testCategories() {
  std::printf("categories\n");
  const std::string onehot =
      "{\"type\": \"OneHotEncoder\", \"categories\": [[\"free\", \"pro\", null], [1, 2]], \"widths\": [2, 2],"
      " \"columns\": [[0, 1, null], [0, 1]], \"unknown\": [null, 1], \"unknown_error\": false}";
  auto ohe = withFeatures({{"plan", "category"}, {"tier", "number"}}, "[" + onehot + "]", kTransform);
  const double free = ohe->categoryValue("free"), pro = ohe->categoryValue("pro");
  check(ohe->categoryValue("gold") == kUnknownString, "unknown strings read as kUnknownString");
  check(sameValues(runRows(*ohe, Method::Transform, {pro, 1, free, 2, nan, 1, ohe->categoryValue("gold"), 7}),
                   {0, 1, 1, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 1}),
        "OneHotEncoder: categories, the dropped missing category, unknown strings and numbers");
  check(same(ohe->transformers[0]->outputNames().toVector(), {"plan_free", "plan_pro", "tier_1", "tier_2"}),
        "OneHotEncoder output names");

  RowStrings rowStrings(ohe->strings);
  const double gold = rowStrings.id("gold");
  check(rowStrings.id("free") == free && gold == static_cast<double>(ohe->strings.size()) &&
            rowStrings.id("gold") == gold && *rowStrings.text(gold) == "gold" && *rowStrings.text(free) == "free" &&
            rowStrings.text(kUnknownString) == nullptr,
        "RowStrings: known strings keep their ids, others get new ones per call");
  check(sameValues(runRows(*ohe, Method::Transform, {gold, 1}), {0, 0, 1, 0}),
        "a per-call id is an unknown category to the encoder");

  auto picked = load(doc(kHeader,
                         "[{\"name\": \"plan\", \"type\": \"category\", \"categories\": [\"free\", \"pro\"]},"
                         " {\"name\": \"tier\", \"type\": \"number\"}]",
                         "[" + onehot + "]", kTransform));
  check(same(picked->features[0].categories, {"free", "pro"}) && picked->features[1].categories.empty(),
        "feature categories");
  throwsWith([&] { load(doc(kHeader, "[{\"name\": \"n\", \"type\": \"number\", \"categories\": [\"a\"]}]")); },
             "'input.features[0].categories' is only for a category feature", "categories on a number feature");
  throwsWith([&] { load(doc(kHeader, "[{\"name\": \"c\", \"type\": \"category\", \"categories\": [1]}]")); },
             "'input.features[0].categories' must be an array of strings", "categories that are not strings");

  auto strict = withFeatures({{"plan", "category"}},
                             "[{\"type\": \"OneHotEncoder\", \"categories\": [[\"free\", \"pro\"]], \"widths\": [2],"
                             " \"columns\": [[0, 1]], \"unknown\": [null], \"unknown_error\": true}]",
                             kTransform);
  throwsWith([&] { runRows(*strict, Method::Transform, {strict->categoryValue("free"), kUnknownString}); },
             "row 1: 'plan' has a category that step 0 (OneHotEncoder) didn't see in fitting, and its handle_unknown "
             "is 'error'",
             "handle_unknown='error' names row, column and step");
  throwsCode([&] { runRows(*strict, Method::Transform, {strict->categoryValue("free"), kUnknownString}); },
             ErrorPhase::Call, "value_error", "code: a value scikit-learn refuses keeps its code with the row added");
  throwsWith([&] { runRows(*strict, Method::Transform, {nan}); },
             "row 0: 'plan' is missing (null or NaN), which step 0 (OneHotEncoder) didn't see in fitting",
             "a missing value the encoder didn't see");

  // A block wider than its categories use would let a few bytes claim a
  // million output columns.
  throwsWith(
      [&] {
        withFeatures({{"plan", "category"}},
                     "[{\"type\": \"OneHotEncoder\", \"categories\": [[\"free\", \"pro\"]], \"widths\": [1048576],"
                     " \"columns\": [[0, 1]], \"unknown\": [null], \"unknown_error\": false}]",
                     kTransform);
      },
      "'steps[0].widths[0]' is 1048576 but column 2 of the block is set by no category and not by unknown values",
      "a one-hot block wider than its categories");
  auto infrequentUnknown = withFeatures({{"plan", "category"}},
                                        "[{\"type\": \"OneHotEncoder\", \"categories\": [[\"free\", \"pro\"]],"
                                        " \"widths\": [3], \"columns\": [[0, 1]], \"unknown\": [2],"
                                        " \"unknown_error\": false}]",
                                        kTransform);
  check(infrequentUnknown->transformers[0]->outputNames().size() == 3,
        "a one-hot column set only by unknown values is allowed");

  auto ordinal = withFeatures({{"plan", "category"}},
                              "[{\"type\": \"OrdinalEncoder\", \"categories\": [[\"a\", \"b\", null]],"
                              " \"codes\": [[0, 1, null]], \"unknown_error\": false, \"unknown_value\": -1}]",
                              kTransform);
  check(sameValues(runRows(*ordinal, Method::Transform, {ordinal->categoryValue("b"), nan, kUnknownString}),
                   {1, nan, -1}),
        "OrdinalEncoder: codes, encoded_missing_value, unknown_value");

  auto imputer = withFeatures({{"plan", "category"}, {"n", "number"}},
                              "[{\"type\": \"SimpleImputer\", \"missing_values\": null, \"statistics\": [\"free\", 3],"
                              " \"keep_empty_features\": false, \"indicator\": [0]}]",
                              kTransform);
  check(sameValues(runRows(*imputer, Method::Transform, {nan, nan, kUnknownString, 1}),
                   {imputer->categoryValue("free"), 3, 1, kUnknownString, 1, 0}),
        "SimpleImputer fills a string column with its string statistic");
  check(imputer->transformers[0]->outputKinds()[0] == ColumnKind::String, "string columns stay strings");

  const std::string ct =
      "[{\"type\": \"ColumnTransformer\", \"transformers\": ["
      "{\"name\": \"cat\", \"columns\": [1], \"steps\": [" +
      std::string(
          "{\"type\": \"OneHotEncoder\", \"categories\": [[\"x\", \"y\"]], \"widths\": [2],"
          " \"columns\": [[0, 1]], \"unknown\": [null], \"unknown_error\": false}") +
      "]}, {\"name\": \"num\", \"columns\": [2, 0], \"steps\": [{\"type\": \"StandardScaler\", \"mean\": [1, 0],"
      " \"scale\": [2, 1]}]}, {\"name\": \"keep\", \"columns\": [0], \"steps\": []}]},"
      " {\"type\": \"LinearRegression\", \"coef\": [1, 10, 100, 1000, 10000], \"intercept\": 0}]";
  const std::string reg = "{\"task\": \"regression\", \"methods\": [\"predict\"]}";
  auto composite = withFeatures({{"a", "number"}, {"c", "category"}, {"b", "number"}}, ct, reg);
  // cat: [0, 1]; num: [(5 - 1) / 2, 7]; keep: [7].
  check(sameValues(runRows(*composite, Method::Predict, {7, composite->categoryValue("y"), 5}),
                   {0 + 10 + 200 + 7000 + 70000}),
        "ColumnTransformer: branches side by side, in their order");
  check(same(composite->estimator->inputNames().toVector(), {"cat__c_x", "cat__c_y", "num__b", "num__a", "keep__a"}),
        "ColumnTransformer output names");
  throwsWith([&] { runRows(*composite, Method::Predict, {INFINITY, kUnknownString, 0}); },
             "row 0: 'a' is infinite; step 0 (ColumnTransformer), 'num' step 0 (StandardScaler) needs finite values",
             "an inner step's error names its place");
  throwsWith([&] { withFeatures({{"a", "unused"}}, ct, reg); },
             "'input.features[0].type' must be 'number', 'category', 'text' or 'hashed'", "no other feature type");

  // A model that encodes its own categories carries the encoder as
  // "preprocessor", run as part of its step.
  const std::string encoded =
      "[{\"type\": \"DecisionTreeRegressor\", \"accepts_missing\": true, \"accepts_infinite\": false,"
      " \"preprocessor\": {\"type\": \"ColumnTransformer\", \"transformers\": [{\"name\": \"categorical\","
      " \"columns\": [1], \"steps\": [{\"type\": \"OrdinalEncoder\", \"categories\": [[\"x\", \"y\"]],"
      " \"codes\": [[0, 1]], \"unknown_error\": true, \"unknown_value\": null}]},"
      " {\"name\": \"numerical\", \"columns\": [0], \"steps\": []}]},"
      " \"trees\": [{\"children_left\": [1, -1, -1], \"children_right\": [2, -1, -1], \"feature\": [0, -2, -2],"
      " \"threshold\": [0, -2, -2], \"missing_go_to_left\": [0, 0, 0], \"value\": [0, 1, 2],"
      " \"categories\": [[1], null, null]}]}]";
  auto withPre = withFeatures({{"n", "number"}, {"c", "category"}}, encoded, reg);
  check(withPre->steps.size() == 1 && withPre->transformers.size() == 1,
        "the preprocessor is part of the model's step");
  check(sameValues(runRows(*withPre, Method::Predict, {0, withPre->categoryValue("y"), 0, withPre->categoryValue("x")}),
                   {1, 2}),
        "preprocessor codes reach the tree");
  throwsWith(
      [&] { runRows(*withPre, Method::Predict, {0, kUnknownString}); },
      "row 0: 'c' has a category that step 0 (DecisionTreeRegressor), categorical encoding, 'categorical' step 0 "
      "(OrdinalEncoder) didn't see in fitting",
      "preprocessor errors name the model's step");
  throwsWith(
      [&] {
        withFeatures({{"plan", "category"}},
                     "[{\"type\": \"ColumnTransformer\", \"transformers\": [{\"name\": \"s\", \"columns\": [0],"
                     " \"steps\": [{\"type\": \"StandardScaler\", \"mean\": [0], \"scale\": [1]}]}]}]",
                     kTransform);
      },
      "step 0 (ColumnTransformer), 's' step 0 (StandardScaler) needs numbers, but its column 'plan' holds category "
      "strings",
      "a scaler on a string column");
  throwsWith(
      [&] {
        withFeatures({{"n", "number"}},
                     "[{\"type\": \"OneHotEncoder\", \"categories\": [[\"a\"]], \"widths\": [1], \"columns\": [[0]],"
                     " \"unknown\": [null], \"unknown_error\": false}]",
                     kTransform);
      },
      "'steps[0].categories[0][0]' is a string but column 'n' holds numbers", "string categories on a number column");

  const std::string three =
      "{\"task\": \"classification\", \"classes\": [\"a\", \"b\", \"c\"], \"methods\": [\"predict\", "
      "\"predict_proba\"]}";
  auto gnb = pipeline(2,
                      "[{\"type\": \"GaussianNB\", \"class_log_prior\": [-1, -1, -1], \"norm\": [0, 0, 0],"
                      " \"theta\": [[0, 0], [5, 5], [10, 10]], \"var\": [[1, 1], [1, 1], [1, 1]]}]",
                      three);
  check(sameValues(runRows(*gnb, Method::Predict, {1, 0, 6, 4, 9, 30}), {0, 1, 2}), "GaussianNB predict");
  const auto gp = runRows(*gnb, Method::PredictProba, {5, 5});
  check(std::fabs(gp[0] - gp[2]) < 1e-15 && gp[1] > 0.99 && std::fabs(gp[0] + gp[1] + gp[2] - 1) < 1e-15,
        "GaussianNB probabilities");
  check(numpySum(std::vector<double>{1, 1e100, 1, -1e100}.data(), 4) == 0, "numpySum adds left to right below 8");

  auto bnb = pipeline(2,
                      "[{\"type\": \"BernoulliNB\", \"coef\": [[1, 0], [0, 1], [0, 0]], \"intercept\": [0, 0, 0.5],"
                      " \"binarize\": 2}]",
                      three);
  check(sameValues(runRows(*bnb, Method::Predict, {3, 0, 0, 2.5, 2, 2}), {0, 1, 2}), "BernoulliNB binarizes");

  // Categorical splits: codes 1 and 3 go left; for HistGradientBoosting, code 2
  // was never seen, so it goes where missing values go (left here).
  const std::string catTree =
      "{\"children_left\": [1, -1, -1], \"children_right\": [2, -1, -1], \"feature\": [0, -2, -2],"
      " \"threshold\": [0, -2, -2], \"missing_go_to_left\": [1, 0, 0], \"value\": [0, 1, 2],"
      " \"categories\": [[1, 3], null, null]}";
  const std::string flags = "\"accepts_missing\": true, \"accepts_infinite\": true";
  const std::string treeOut = "{\"task\": \"regression\", \"methods\": [\"predict\"]}";
  auto dt =
      pipeline(1, "[{\"type\": \"DecisionTreeRegressor\", " + flags + ", \"trees\": [" + catTree + "]}]", treeOut);
  check(sameValues(runRows(*dt, Method::Predict, {1, 3, 0, 2, nan, 300}), {1, 1, 2, 2, 1, 2}),
        "categorical bitset split");
  auto hgb = pipeline(1,
                      "[{\"type\": \"HistGradientBoostingRegressor\", " + flags +
                          ", \"baseline\": [0], \"link\": \"identity\", \"known_categories\": [[0, 1, 3]],"
                          " \"trees\": [[" +
                          catTree + "]]}]",
                      treeOut);
  check(sameValues(runRows(*hgb, Method::Predict, {1, 0, 2, nan}), {1, 2, 1, 1}),
        "HistGradientBoosting: a category it never saw goes the missing way");
  const std::string hashTree =
      "{\"children_left\": [1, -1, -1], \"children_right\": [2, -1, -1], \"feature\": [0, -2, -2],"
      " \"threshold\": [0, -2, -2], \"missing_go_to_left\": [0, 0, 0], \"value\": [0, 1, 2],"
      " \"categories\": [{\"hash_seed\": 12345}, null, null]}";
  auto hashed =
      pipeline(1, "[{\"type\": \"DecisionTreeRegressor\", " + flags + ", \"trees\": [" + hashTree + "]}]", treeOut);
  std::vector<double> expected;
  for (uint32_t code = 0; code < 6; ++code) {
    uint32_t h = 12345u ^ code;  // sklearn.tree._utils.mix_uint32
    h ^= h >> 16;
    h *= 0x7feb352du;
    h ^= h >> 15;
    h *= 0x846ca68bu;
    h ^= h >> 16;
    expected.push_back((h & 1u) ? 1 : 2);
  }
  check(sameValues(runRows(*hashed, Method::Predict, {0, 1, 2, 3, 4, 5}), expected), "categorical hash split");
}

void testRunErrors() {
  std::printf("run errors\n");
  auto m = pipeline(2,
                    "[{\"type\": \"StandardScaler\", \"mean\": [0, 0], \"scale\": [1, 1]},"
                    " {\"type\": \"Ridge\", \"coef\": [1, 1], \"intercept\": 0}]",
                    "{\"task\": \"regression\", \"methods\": [\"predict\"]}");
  throwsWith([&] { runRows(*m, Method::Predict, {1, 2, 3, nan}); },
             "row 1: 'x1' is missing (null or NaN), and step 1 (Ridge) doesn't accept missing values",
             "NaN reaching a linear model names row, feature and step");
  throwsWith([&] { runRows(*m, Method::Predict, {INFINITY, 0}); }, "row 0: 'x0' is infinite; step 0 (StandardScaler)",
             "infinity");
  throwsWith([&] { runRows(*m, Method::PredictProba, {1, 2}); },
             "this model has no predict_proba (it supports: predict, score)", "unsupported method");

  // Split over threads: the error is still the first failing row's.
  check(threadsFor(0, 4) == 1 && threadsFor(1999, 4) == 1 && threadsFor(2000, 4) == 2 && threadsFor(100000, 4) == 4 &&
            threadsFor(100000, 0) == 1,
        "threadsFor");
  WorkerPool pool(4);
  WorkerPool none(0);
  check(pool.size() == 4 && none.size() == 0, "WorkerPool size");
  const size_t rows = 4 * kMinRowsPerThread;
  std::vector<double> X(rows * 2, 1.0);
  X[2500 * 2 + 1] = nan;   // in the third range
  X[3500 * 2] = INFINITY;  // in the fourth
  std::vector<double> out(rows);
  throwsWith([&] { runParallel(*m, Method::Predict, X.data(), rows, out.data(), pool); }, "row 2500: 'x1' is missing",
             "runParallel throws the first failing row's error");
  X[2500 * 2 + 1] = 1.0;
  throwsWith([&] { runParallel(*m, Method::Predict, X.data(), rows, out.data(), pool); }, "row 3500: 'x0' is infinite",
             "runParallel names the row by its index in the batch");
  throwsWith([&] { runParallel(*m, Method::PredictProba, X.data(), rows, out.data(), none); },
             "this model has no predict_proba", "runParallel: unsupported method");

  // Calls from several threads at once share the pool's workers.
  X[3500 * 2] = 2.0;
  std::vector<double> want(rows);
  run(*m, Method::Predict, X.data(), rows, want.data());
  std::vector<std::vector<double>> got(6, std::vector<double>(rows));
  std::vector<std::thread> callers;
  for (size_t c = 0; c < got.size(); ++c) {
    callers.emplace_back([&, c] { runParallel(*m, Method::Predict, X.data(), rows, got[c].data(), pool); });
  }
  for (auto& t : callers) t.join();
  bool same = true;
  for (const auto& g : got) same = same && sameBits(g, want);
  check(same, "concurrent runParallel calls on one pool are bit-identical");
  runParallel(*m, Method::Predict, X.data(), rows, out.data(), none);
  check(sameBits(out, want), "a pool with no workers runs on the calling thread");
}

void testPreprocessing16() {
  std::printf("v0.16 preprocessing\n");
  // MissingIndicator: a 0/1 column per listed column.
  const std::string indicator =
      "[{\"type\": \"MissingIndicator\", \"missing_values\": null, \"features\": [1], \"error_on_new\": false}]";
  auto mi = pipeline(2, indicator, kTransform);
  check(sameValues(runRows(*mi, Method::Transform, {1, nan, nan, 2}), {1, 0}), "MissingIndicator flags its columns");
  auto strict = pipeline(
      2, "[{\"type\": \"MissingIndicator\", \"missing_values\": -1, \"features\": [0], \"error_on_new\": true}]",
      kTransform);
  check(sameValues(runRows(*strict, Method::Transform, {-1, 3, 2, 3}), {1, 0}), "MissingIndicator, a number");
  throwsWith([&] { runRows(*strict, Method::Transform, {2, -1}); }, "saw no missing values there in training",
             "MissingIndicator error_on_new");
  throwsWith(
      [&] {
        pipeline(2,
                 "[{\"type\": \"MissingIndicator\", \"missing_values\": null, \"features\": [2], "
                 "\"error_on_new\": false}]",
                 kTransform);
      },
      "features", "MissingIndicator column out of range");
  throwsWith(
      [&] {
        pipeline(2,
                 "[{\"type\": \"MissingIndicator\", \"missing_values\": null, \"features\": [], "
                 "\"error_on_new\": false}]",
                 kTransform);
      },
      "must list at least one column", "MissingIndicator with no columns");

  // DictVectorizer: a key's number, or 1 where it holds a string.
  const std::string dictFeatures =
      "[{\"name\": \"city\", \"type\": \"category\", \"optional\": true}, "
      "{\"name\": \"age\", \"type\": \"number\", \"optional\": true}]";
  const std::string dictSteps =
      "[{\"type\": \"DictVectorizer\", \"separator\": \"=\", \"columns\": [{\"feature\": 1, \"value\": null}, "
      "{\"feature\": 0, \"value\": \"paris\"}, {\"feature\": 0, \"value\": \"rome\"}]}]";
  auto dv = load(doc(kHeader, dictFeatures, dictSteps, kTransform));
  check(dv->features[0].optional && absentValue(dv->features[0]) == kUnknownString && absentValue(dv->features[1]) == 0,
        "optional features and their absent values");
  const double rome = dv->categoryValue("rome");
  check(sameValues(runRows(*dv, Method::Transform, {rome, 3, kUnknownString, nan, 12345, 0}),
                   {3, 0, 1, nan, 0, 0, 0, 0, 0}),
        "DictVectorizer: numbers, strings, NaN and unknown strings");
  check(transformNames(*dv) == std::vector<std::string>{"age", "city=paris", "city=rome"},
        "DictVectorizer output names");
  const auto dictFails = [&](const std::string& columns, const char* want, const char* what) {
    throwsWith(
        [&] {
          load(doc(kHeader, dictFeatures,
                   "[{\"type\": \"DictVectorizer\", \"separator\": \"=\", \"columns\": " + columns + "}]", kTransform));
        },
        want, what);
  };
  dictFails("[]", "must not be empty", "DictVectorizer with no columns");
  dictFails("[{\"feature\": 2, \"value\": null}]", "feature", "DictVectorizer column out of range");
  dictFails("[{\"feature\": 0, \"value\": null}]", "holds category strings", "a number column on a category key");
  dictFails("[{\"feature\": 1, \"value\": \"a\"}]", "holds numbers", "a string column on a number key");
  dictFails("[{\"feature\": 0, \"value\": \"a\"}, {\"feature\": 0, \"value\": \"a\"}]", "twice", "a repeated column");
  dictFails("[{\"feature\": 0, \"value\": 3}]", "must be a string or null", "a number value");
  // A key that holds lists of strings (0.22): an optional hashed feature,
  // each string counted; absent or missing, nothing.
  auto tags = load(doc(kHeader, "[{\"name\": \"tags\", \"type\": \"hashed\", \"optional\": true}]",
                       "[{\"type\": \"DictVectorizer\", \"separator\": \"=\", \"columns\": [{\"feature\": 0, "
                       "\"value\": \"new\"}, {\"feature\": 0, \"value\": \"sale\"}]}]",
                       kTransform));
  const double sales = tags->strings.intern("[\"sale\",\"x\",\"sale\"]");
  check(sameValues(runRows(*tags, Method::Transform, {sales, kUnknownString, nan}), {0, 2, 0, 0, 0, 0}),
        "DictVectorizer: a list's strings counted, absent and missing lists");
  check(transformNames(*tags) == std::vector<std::string>{"tags=new", "tags=sale"}, "DictVectorizer list names");
  const double object = tags->strings.intern("{\"sale\":1}");
  throwsWith([&] { runRows(*tags, Method::Transform, {object}); }, "must be a list of strings",
             "DictVectorizer: an object for a list key");
  const double mixed = tags->strings.intern("[\"sale\",3]");
  throwsWith([&] { runRows(*tags, Method::Transform, {mixed}); }, "item 1 isn't one",
             "DictVectorizer: a number in a list");
  throwsWith(
      [&] { load(doc(kHeader, "[{\"name\": \"t\", \"type\": \"text\", \"optional\": true}]", dictSteps, kTransform)); },
      "only for a number, category or hashed feature", "an optional text feature");
  throwsWith(
      [&] { load(doc(kHeader, "[{\"name\": \"t\", \"type\": \"number\", \"optional\": 1}]", dictSteps, kTransform)); },
      "must be true or false", "optional must be a boolean");

  // FunctionTransformer: numpy functions by name, each way.
  auto square = pipeline(1, "[{\"type\": \"FunctionTransformer\", \"func\": \"square\", \"inverse_func\": \"sqrt\"}]",
                         kTransform);
  check(sameValues(runRows(*square, Method::Transform, {3, nan}), {9, nan}), "FunctionTransformer square");
  check(sameValues(runRows(*square, Method::InverseTransform, {16}), {4}), "FunctionTransformer inverse sqrt");
  auto identity =
      pipeline(1, "[{\"type\": \"FunctionTransformer\", \"func\": null, \"inverse_func\": null}]", kTransform);
  check(sameValues(runRows(*identity, Method::InverseTransform, {-2.5}), {-2.5}), "FunctionTransformer identity");
  throwsWith(
      [&] {
        pipeline(1, "[{\"type\": \"FunctionTransformer\", \"func\": \"eval\", \"inverse_func\": null}]", kTransform);
      },
      "'steps[0].func' must be null or one of exp", "FunctionTransformer unknown function");

  // QuantileTransformer: interp both ways, 0 and 1 at the ends.
  const std::string quantile =
      "[{\"type\": \"QuantileTransformer\", \"output_distribution\": \"uniform\", \"references\": [0, 0.5, 1], "
      "\"quantiles\": [[0, 2, 2]]}]";
  auto qt = pipeline(1, quantile, kTransform);
  check(sameValues(runRows(*qt, Method::Transform, {1, -5, 2, 9, nan}), {0.25, 0, 1, 1, nan}),
        "QuantileTransformer uniform: repeated quantiles, ends, NaN");
  check(sameValues(runRows(*qt, Method::InverseTransform, {0.25, 1}), {1, 2}), "QuantileTransformer inverse");
  auto qn = pipeline(1,
                     "[{\"type\": \"QuantileTransformer\", \"output_distribution\": \"normal\", \"references\": "
                     "[0, 1], \"quantiles\": [[0, 1]]}]",
                     kTransform);
  const auto z = runRows(*qn, Method::Transform, {0.5, 100});
  check(z[0] == 0 && z[1] > 5.19 && z[1] < 5.2, "QuantileTransformer normal: the median at 0, clipped above");
  throwsWith(
      [&] {
        pipeline(1,
                 "[{\"type\": \"QuantileTransformer\", \"output_distribution\": \"uniform\", "
                 "\"references\": [0, 1], \"quantiles\": [[1, 0]]}]",
                 kTransform);
      },
      "must be finite numbers in rising order", "QuantileTransformer quantiles out of order");
  throwsWith(
      [&] {
        pipeline(1,
                 "[{\"type\": \"QuantileTransformer\", \"output_distribution\": \"uniform\", "
                 "\"references\": [0, 0.5, 1], \"quantiles\": [[0, 1]]}]",
                 kTransform);
      },
      "references has 3", "QuantileTransformer quantiles per reference");
  throwsWith(
      [&] {
        pipeline(1,
                 "[{\"type\": \"QuantileTransformer\", \"output_distribution\": \"gamma\", "
                 "\"references\": [0, 1], \"quantiles\": [[0, 1]]}]",
                 kTransform);
      },
      "output_distribution", "QuantileTransformer distribution");

  // KNNImputer: the nearest stored rows that have the column.
  const std::string knn =
      "[{\"type\": \"KNNImputer\", \"missing_values\": null, \"n_neighbors\": 2, \"weights\": \"uniform\", "
      "\"fit_X\": [[0, 10], [1, 20], [5, null], [9, 40]], \"means\": [3.75, 23.333333333333332], "
      "\"keep_empty_features\": false, \"indicator\": [1]}]";
  auto ki = pipeline(2, knn, kTransform);
  check(sameValues(runRows(*ki, Method::Transform, {0.4, nan, nan, 20, 7, 3}), {0.4, 15, 1, 0.5, 20, 0, 7, 3, 0}),
        "KNNImputer: nearest donors that have the column, then the indicator");
  check(sameValues(runRows(*ki, Method::Transform, {nan, nan}), {3.75, 23.333333333333332, 1}),
        "KNNImputer: no shared column, the training mean");
  throwsWith(
      [&] {
        pipeline(2,
                 "[{\"type\": \"KNNImputer\", \"missing_values\": null, \"n_neighbors\": 5, "
                 "\"weights\": \"uniform\", \"fit_X\": [[0, 1]], \"means\": [0, 1], "
                 "\"keep_empty_features\": false, \"indicator\": null}]",
                 kTransform);
      },
      "n_neighbors", "KNNImputer: more neighbours than stored rows");
  throwsWith(
      [&] {
        pipeline(2,
                 "[{\"type\": \"KNNImputer\", \"missing_values\": null, \"n_neighbors\": 1, "
                 "\"weights\": \"uniform\", \"fit_X\": [[0, 1, 2]], \"means\": [0, 1], "
                 "\"keep_empty_features\": false, \"indicator\": null}]",
                 kTransform);
      },
      "fit_X", "KNNImputer: rows of the wrong width");

  // IterativeImputer: the initial imputation, then each estimator in order.
  const std::string iterative =
      "[{\"type\": \"IterativeImputer\", \"missing_values\": null, \"initial\": {\"type\": \"SimpleImputer\", "
      "\"missing_values\": null, \"statistics\": [1, 2], \"keep_empty_features\": false, \"indicator\": null}, "
      "\"empty\": [], \"keep_empty_features\": false, \"min_value\": [null, null], \"max_value\": [null, 5], "
      "\"sequence\": [{\"feature\": 1, \"neighbors\": [0], \"steps\": [{\"type\": \"LinearRegression\", "
      "\"coef\": [3], \"intercept\": 0}]}, {\"feature\": 0, \"neighbors\": [1], \"steps\": "
      "[{\"type\": \"LinearRegression\", \"coef\": [0.5], \"intercept\": 1}]}], \"indicator\": [0]}]";
  auto it = pipeline(2, iterative, kTransform);
  check(sameValues(runRows(*it, Method::Transform, {1.5, nan, nan, 1, nan, nan}), {1.5, 4.5, 0, 1.5, 1, 1, 1, 2, 1}),
        "IterativeImputer: estimators in order, clipped; a row with nothing present keeps the initial imputation");
  check(sameValues(runRows(*it, Method::Transform, {2, nan}), {2, 5, 0}), "IterativeImputer: max_value clips");
  throwsWith(
      [&] {
        pipeline(2,
                 "[{\"type\": \"IterativeImputer\", \"missing_values\": null, \"initial\": "
                 "{\"type\": \"SimpleImputer\", \"missing_values\": null, \"statistics\": [1, 2], "
                 "\"keep_empty_features\": false, \"indicator\": null}, \"empty\": [1], "
                 "\"keep_empty_features\": false, \"min_value\": [null], \"max_value\": [null], "
                 "\"sequence\": [], \"indicator\": null}]",
                 kTransform);
      },
      "'steps[0].initial' outputs 2 columns but the step keeps 1", "IterativeImputer initial width");

  // SplineTransformer: degree-1 B-splines on knots 0, 1, 2 are hat functions.
  const std::string spline =
      "[{\"type\": \"SplineTransformer\", \"degree\": 1, \"n_splines\": 3, \"extrapolation\": \"error\", "
      "\"include_bias\": true, \"handle_missing\": \"error\", \"splines\": [{\"knots\": [-1, 0, 1, 2, 3], "
      "\"coef\": [[1, 0, 0], [0, 1, 0], [0, 0, 1]], \"flat\": false}]}]";
  auto st = pipeline(1, spline, kTransform);
  check(sameValues(runRows(*st, Method::Transform, {0.25, 2}), {0.75, 0.25, 0, 0, 0, 1}),
        "SplineTransformer: hat functions, the right end");
  throwsWith([&] { runRows(*st, Method::Transform, {2.5}); }, "beyond the limits of the knots",
             "SplineTransformer extrapolation error");
  throwsWith(
      [&] {
        pipeline(1,
                 "[{\"type\": \"SplineTransformer\", \"degree\": 1, \"n_splines\": 3, "
                 "\"extrapolation\": \"continue\", \"include_bias\": true, \"handle_missing\": "
                 "\"error\", \"splines\": [{\"knots\": [0, 1, 2], \"coef\": [[1, 0, 0]], "
                 "\"flat\": false}]}]",
                 kTransform);
      },
      "must have at least 4 knots", "SplineTransformer: too few knots");

  // A wrapper of regressors refuses a member that predicts several values.
  throwsWith(
      [&] {
        pipeline(1,
                 "[{\"type\": \"VotingRegressor\", \"weights\": null, \"estimators\": [{\"name\": "
                 "\"a\", \"steps\": [{\"type\": \"MultiOutputRegressor\", \"estimators\": "
                 "[{\"name\": \"0\", \"steps\": [{\"type\": \"LinearRegression\", \"coef\": [1], "
                 "\"intercept\": 0}]}, {\"name\": \"1\", \"steps\": [{\"type\": "
                 "\"LinearRegression\", \"coef\": [2], \"intercept\": 0}]}]}]}]}]",
                 "{\"task\": \"regression\", \"methods\": [\"predict\"]}");
      },
      "must predict one value per row", "a member of a regressor wrapper predicts one value");

  // A ColumnTransformer branch's weight; FeatureUnion reads every column.
  auto weighted = pipeline(2,
                           "[{\"type\": \"ColumnTransformer\", \"transformers\": [{\"name\": \"a\", \"columns\": [1], "
                           "\"steps\": [], \"weight\": -2}, {\"name\": \"b\", \"columns\": [0], \"steps\": []}]}]",
                           kTransform);
  check(sameValues(runRows(*weighted, Method::Transform, {3, 1.5}), {-3, 3}), "ColumnTransformer weight");
  auto onion = pipeline(2,
                        "[{\"type\": \"FeatureUnion\", \"transformers\": [{\"name\": \"a\", \"steps\": []}, "
                        "{\"name\": \"b\", \"steps\": [{\"type\": \"FunctionTransformer\", \"func\": "
                        "\"square\", \"inverse_func\": null}], \"weight\": 0.5}]}]",
                        kTransform);
  check(sameValues(runRows(*onion, Method::Transform, {3, -2}), {3, -2, 4.5, 2}),
        "FeatureUnion: every column, weighted");
  throwsWith(
      [&] {
        pipeline(1,
                 "[{\"type\": \"FeatureUnion\", \"transformers\": [{\"name\": \"a\", \"steps\": "
                 "[], \"weight\": \"x\"}]}]",
                 kTransform);
      },
      "weight", "FeatureUnion weight must be a number");

  // Multilabel RidgeClassifier: a decision per label, two labels included.
  const std::string v3 = "\"format\": \"learnkit\", \"schema_version\": 3";
  const std::string features = "[{\"name\": \"x0\", \"type\": \"number\"}]";
  const std::string labels =
      "{\"task\": \"classification\", \"classes\": [[0, 1], [0, 1]], \"methods\": [\"predict\", "
      "\"decision_function\"]}";
  auto ridge = load(
      doc(v3, features, "[{\"type\": \"RidgeClassifier\", \"coef\": [[1], [-1]], \"intercept\": [0, 0.5]}]", labels));
  check(sameValues(runRows(*ridge, Method::Predict, {1.0, -1.0}), {1, 0, 0, 1}), "multilabel ridge predict");
  check(sameValues(runRows(*ridge, Method::DecisionFunction, {1.0}), {1, -0.5}), "multilabel ridge decisions");
  throwsWith(
      [&] {
        load(doc(v3, features, "[{\"type\": \"RidgeClassifier\", \"coef\": [[1]], \"intercept\": [0]}]", labels));
      },
      "'steps[0].coef' must be an array of 2 rows", "multilabel ridge needs a row per label");
  throwsWith(
      [&] {
        load(doc(v3, features, "[{\"type\": \"LogisticRegression\", \"coef\": [[1], [-1]], \"intercept\": [0, 0]}]",
                 labels));
      },
      "only a final MultiOutputClassifier", "multilabel logistic regression refused");
}

void testMultilabel() {
  std::printf("multilabel\n");
  const std::string v3 = "\"format\": \"learnkit\", \"schema_version\": 3";
  const std::string features = "[{\"name\": \"x0\", \"type\": \"number\"}]";
  auto member = [](const char* name) {
    return std::string("{\"name\": \"") + name +
           "\", \"steps\": [{\"type\": \"LogisticRegression\", \"coef\": [[1]], \"intercept\": [0], \"proba\": "
           "\"logistic\"}]}";
  };
  const std::string ovr =
      "[{\"type\": \"OneVsRestClassifier\", \"response\": \"decision_function\", \"estimators\": [" + member("0") +
      ", " + member("1") + "]}]";
  const std::string two = "{\"task\": \"classification\", \"classes\": [[0, 1], [0, 1]], \"methods\": [\"predict\"]}";
  {
    auto m = load(doc(v3, features, ovr, two));
    const auto p = runRows(*m, Method::Predict, {1.0, -1.0});
    check(p.size() == 4 && p[0] == 1 && p[1] == 1 && p[2] == 0 && p[3] == 0,
          "multilabel one-vs-rest: 0 or 1 per label");
  }
  throwsWith(
      [&] {
        load(doc(v3, features, ovr,
                 "{\"task\": \"classification\", \"classes\": [[0, 1], [0, 1, 2]], \"methods\": [\"predict\"]}"));
      },
      "is multilabel, so 'output.classes[1]' must have two classes", "a multilabel label with three classes");
  throwsWith(
      [&] {
        load(doc(v3, features, ovr,
                 "{\"task\": \"classification\", \"classes\": [[0, 1], [0, 1], [0, 1]], \"methods\": [\"predict\"]}"));
      },
      "'steps[0].estimators' must have 3 entries", "a member per label");
  const std::string mlp =
      "[{\"type\": \"MLPClassifier\", \"activation\": \"relu\", \"out_activation\": \"logistic\", \"layers\": "
      "[{\"coef\": [[1, -1, 2]], \"intercept\": [0, 0, 0]}]}]";
  {
    auto m = load(doc(v3, features, ovr,
                      "{\"task\": \"classification\", \"classes\": [[0, 1], [0, 1]], \"names\": [\"red\", 7], "
                      "\"methods\": [\"predict\"]}"));
    check(m->outputNames.size() == 2 && m->outputNames[0].text == "red" && m->outputNames[1].number == 7,
          "output.names: a name per output");
  }
  throwsWith(
      [&] {
        load(doc(v3, features, ovr,
                 "{\"task\": \"classification\", \"classes\": [[0, 1], [0, 1]], \"names\": [\"red\"], "
                 "\"methods\": [\"predict\"]}"));
      },
      "'output.names' must name each of the 2 outputs", "a name per output");
  throwsWith(
      [&] {
        load(doc(kHeader, features, "[{\"type\": \"LinearRegression\", \"coef\": [2], \"intercept\": 1}]",
                 "{\"task\": \"regression\", \"names\": [\"y\"], \"methods\": [\"predict\"]}"));
      },
      "'output.names' is only allowed for a model with several outputs", "names for one output");
  throwsWith([&] { load(doc(v3, features, mlp, two)); }, "a multilabel model needs a logistic unit per label (2)",
             "multilabel MLP units");
  {
    auto m =
        load(doc(v3, features, mlp,
                 "{\"task\": \"classification\", \"classes\": [[0, 1], [0, 1], [0, 1]], \"methods\": [\"predict\", "
                 "\"predict_proba\"]}"));
    const auto p = runRows(*m, Method::Predict, {1.0});
    check(p.size() == 3 && p[0] == 1 && p[1] == 0 && p[2] == 1, "multilabel MLP: a unit per label");
  }
}

void testOutputCode() {
  std::printf("output codes\n");
  const std::string cls =
      "{\"task\": \"classification\", \"classes\": [\"a\", \"b\", \"c\"], \"methods\": [\"predict\"]}";
  auto member = [](const char* name, const char* coef) {
    return std::string("{\"name\": \"") + name + "\", \"steps\": [{\"type\": \"LogisticRegression\", \"coef\": [[" +
           coef + "]], \"intercept\": [0], \"proba\": \"logistic\"}]}";
  };
  auto step = [&](const std::string& book) {
    return "[{\"type\": \"OutputCodeClassifier\", \"response\": \"decision_function\", \"estimators\": [" +
           member("0", "1") + ", " + member("1", "-1") + "], \"code_book\": " + book + "}]";
  };
  {
    auto m = pipeline(1, step("[[1, -1], [-1, 1], [1, 1]]"), cls);
    const auto p = runRows(*m, Method::Predict, {3.0, -3.0, 0.0});
    // Scores (3, -3) are nearest a; (-3, 3) nearest b; (0, 0) ties all three: the first.
    check(p.size() == 3 && p[0] == 0 && p[1] == 1 && p[2] == 0, "output code: the nearest code-book row");
  }
  throwsWith([&] { pipeline(1, step("[[1, -1], [-1, 1]]"), cls); },
             "'steps[0].code_book' must have one row per class (3)", "a code-book row per class");
  throwsWith([&] { pipeline(1, step("[[1, -1], [-1, 1], [1]]"), cls); }, "steps[0].code_book[2]",
             "a code per estimator");
  throwsWith([&] { pipeline(1, step("[[1, -1], [-1, 1], [1, null]]"), cls); },
             "'steps[0].code_book[2][1]' must be a finite number", "a finite code");
}

void testV014Steps() {
  std::printf("v0.14 steps\n");
  const std::string cls = "{\"task\": \"classification\", \"classes\": [0, 1], \"methods\": [\"predict\"]}";
  const std::string reg = "{\"task\": \"regression\", \"methods\": [\"predict\"]}";
  const std::string lr =
      "{\"type\": \"LogisticRegression\", \"coef\": [[1]], \"intercept\": [0], \"proba\": \"logistic\"}";
  const std::string member = "{\"name\": \"0\", \"steps\": [" + lr + "]}";
  const std::string ridge = "{\"name\": \"0\", \"steps\": [{\"type\": \"Ridge\", \"coef\": [1], \"intercept\": 0}]}";

  // AdaBoost.
  throwsWith(
      [&] {
        pipeline(
            1,
            "[{\"type\": \"AdaBoostClassifier\", \"estimators\": [" + member + "], \"weights\": [1, 2], \"norm\": 3}]",
            cls);
      },
      "steps[0].weights", "AdaBoost weights per member");
  throwsWith(
      [&] {
        pipeline(
            1, "[{\"type\": \"AdaBoostClassifier\", \"estimators\": [" + member + "], \"weights\": [1], \"norm\": 0}]",
            cls);
      },
      "'steps[0].norm' must be a finite number other than 0", "AdaBoost norm");
  throwsWith(
      [&] {
        pipeline(1, "[{\"type\": \"AdaBoostRegressor\", \"estimators\": [" + ridge + "], \"weights\": [null]}]", reg);
      },
      "'steps[0].weights[0]' must be a finite number", "AdaBoost NaN weight");
  {
    // The weighted median: predictions 1, 2, 3 (x = 1) with weights 1, 1, 3
    // give 3; the first two members alone give 1 (the first reaching half).
    auto m = pipeline(1,
                      "[{\"type\": \"AdaBoostRegressor\", \"weights\": [1, 1, 3], \"estimators\": ["
                      "{\"name\": \"0\", \"steps\": [{\"type\": \"Ridge\", \"coef\": [1], \"intercept\": 0}]},"
                      "{\"name\": \"1\", \"steps\": [{\"type\": \"Ridge\", \"coef\": [2], \"intercept\": 0}]},"
                      "{\"name\": \"2\", \"steps\": [{\"type\": \"Ridge\", \"coef\": [3], \"intercept\": 0}]}]}]",
                      reg);
    check(runRows(*m, Method::Predict, {1}) == std::vector<double>{3} &&
              runRows(*m, Method::StagedPredict, {1}) == std::vector<double>({1, 1, 3}),
          "AdaBoostRegressor: the weighted median, and per stage");
  }

  // Bagging.
  const auto bag = [&](const std::string& fields) {
    return "[{\"type\": \"BaggingClassifier\", \"log_proba\": \"members\", \"estimators\": [{\"name\": \"0\", "
           "\"steps\": [" +
           lr + "]" + fields + "}]}]";
  };
  throwsWith([&] { pipeline(1, bag(", \"features\": [1], \"classes\": [0, 1]"), cls); },
             "steps[0].estimators[0].features", "bagging feature out of range");
  throwsWith([&] { pipeline(1, bag(", \"features\": [0], \"classes\": [1, 0]"), cls); },
             "'steps[0].estimators[0].classes' must be increasing", "bagging classes order");
  {
    const std::string proba =
        "{\"task\": \"classification\", \"classes\": [0, 1], \"methods\": [\"predict\", \"predict_proba\"]}";
    auto m = pipeline(1, bag(", \"features\": [0], \"classes\": [0, 1]"), proba);
    check(runRows(*m, Method::Predict, {2}) == std::vector<double>{1} && supports(*m, Method::PredictLogProba),
          "BaggingClassifier: a member's vote, and predict_log_proba from the members");
  }
  throwsWith(
      [&] {
        std::string steps = bag(", \"features\": [0], \"classes\": [0, 1]");
        steps.replace(steps.find("members"), 7, "logs");
        pipeline(1, steps, cls);
      },
      "'steps[0].log_proba' must be \"members\" or \"proba\"", "bagging log_proba");
  {
    // A regressor of several targets (0.22): the members' predictions
    // averaged per target.
    const auto member = [](double a, double b) {
      return "{\"name\": \"m\", \"features\": [0], \"steps\": [{\"type\": \"MultiOutputRegressor\", "
             "\"estimators\": [{\"name\": \"0\", \"steps\": [{\"type\": \"DummyRegressor\", \"constant\": " +
             std::to_string(a) +
             "}]}, {\"name\": \"1\", \"steps\": [{\"type\": \"DummyRegressor\", \"constant\": " +
             std::to_string(b) + "}]}]}]}";
    };
    const auto bagReg = [&](int targets, const std::string& output) {
      return pipeline(1,
                      "[{\"type\": \"BaggingRegressor\", \"targets\": " + std::to_string(targets) +
                          ", \"estimators\": [" + member(1, 2) + ", " + member(3, 6) + "]}]",
                      output);
    };
    auto m = bagReg(2, "{\"task\": \"regression\", \"targets\": 2, \"methods\": [\"predict\"]}");
    check(runRows(*m, Method::Predict, {0}) == std::vector<double>{2, 4}, "BaggingRegressor: several targets");
    throwsWith([&] { bagReg(3, "{\"task\": \"regression\", \"targets\": 3, \"methods\": [\"predict\"]}"); },
               "must predict 3 values per row", "a member predicting fewer targets than the bagging's");
  }

  // NearestCentroid.
  const auto nc = [&](const std::string& metric, const std::string& prior) {
    return "[{\"type\": \"NearestCentroid\", \"metric\": \"" + metric +
           "\", \"centroids\": [[0], [1]], \"std\": [1], " + "\"class_prior\": " + prior + ", \"uniform\": true}]";
  };
  throwsWith([&] { pipeline(1, nc("cosine", "[0.5, 0.5]"), cls); },
             "'steps[0].metric' must be 'euclidean' or 'manhattan' (got 'cosine')", "centroid metric");
  throwsWith([&] { pipeline(1, nc("euclidean", "[0, 1]"), cls); }, "'steps[0].class_prior' must hold numbers in (0, 1]",
             "centroid prior");
  {
    auto m = pipeline(1, nc("manhattan", "[0.5, 0.5]"), cls);
    check(!supports(*m, Method::PredictProba) && runRows(*m, Method::Predict, {0.8}) == std::vector<double>{1},
          "NearestCentroid: Manhattan predicts, without the scores' methods");
  }

  // CategoricalNB: the codes it takes.
  {
    auto m = pipeline(1,
                      "[{\"type\": \"CategoricalNB\", \"class_log_prior\": [-0.7, -0.7], "
                      "\"feature_log_prob\": [[[-0.1, -2.3, -3], [-2.3, -0.1, -3]]]}]",
                      "{\"task\": \"classification\", \"classes\": [0, 1], \"methods\": [\"predict\", "
                      "\"predict_proba\"]}");
    check(runRows(*m, Method::Predict, {1.9}) == std::vector<double>{1} &&
              runRows(*m, Method::PredictJointLogProba, {0}) == std::vector<double>({-0.1 + -0.7, -2.3 + -0.7}),
          "CategoricalNB truncates a code, and gives the joint log likelihood");
    throwsWith(
        [&] { runRows(*m, Method::Predict, {3}); },
        "row 0: 'x0' has category 3, which step 0 (CategoricalNB) doesn't know: it takes whole numbers from 0 to 2",
        "CategoricalNB code out of range");
    throwsWith([&] { runRows(*m, Method::Predict, {-1}); }, "has category -1", "CategoricalNB negative code");
  }
  throwsWith(
      [&] {
        pipeline(2,
                 "[{\"type\": \"CategoricalNB\", \"class_log_prior\": [-0.7, -0.7], "
                 "\"feature_log_prob\": [[[-0.1], [-0.1]]]}]",
                 cls);
      },
      "'steps[0].feature_log_prob' must have 2 entries", "CategoricalNB columns");

  // IsotonicRegression.
  const auto iso = [&](const std::string& x, const std::string& bounds) {
    return "[{\"type\": \"IsotonicRegression\", \"x\": " + x + ", \"y\": [0, 10], \"out_of_bounds\": \"" + bounds +
           "\", \"low\": 0, \"high\": 1}]";
  };
  throwsWith([&] { pipeline(1, iso("[1, 0]", "clip"), reg); }, "'steps[0].x' must be increasing", "isotonic order");
  throwsWith([&] { pipeline(1, iso("[0, 1]", "wrap"), reg); },
             "'steps[0].out_of_bounds' must be \"clip\", \"nan\" or \"raise\"", "isotonic bounds");
  throwsWith([&] { pipeline(2, iso("[0, 1]", "clip"), reg); }, "takes one column (got 2)", "isotonic width");
  {
    auto clip = pipeline(1, iso("[0, 1]", "clip"), reg);
    auto nanBounds = pipeline(1, iso("[0, 1]", "nan"), reg);
    auto raise = pipeline(1, iso("[0, 1]", "raise"), reg);
    check(runRows(*clip, Method::Predict, {0.25, 5}) == std::vector<double>({2.5, 10}) &&
              std::isnan(runRows(*nanBounds, Method::Predict, {5})[0]),
          "IsotonicRegression: interpolates, clips, or gives NaN outside");
    throwsWith([&] { runRows(*raise, Method::Predict, {5}); }, "row 0: 'x0' is 5, outside the range", "isotonic raise");
  }

  // RandomTreesEmbedding: one split on x0 at 0.5, leaves 1 and 2.
  const auto rte = [&](const std::string& leaves) {
    return "[{\"type\": \"RandomTreesEmbedding\", \"accepts_missing\": false, \"accepts_infinite\": false, "
           "\"trees\": [{\"children_left\": [1, -1, -1], \"children_right\": [2, -1, -1], \"feature\": [0, -2, -2], "
           "\"threshold\": [0.5, -2, -2], \"missing_go_to_left\": [0, 0, 0], \"value\": []}], \"leaves\": " +
           leaves + "}]";
  };
  const std::string transform = "{\"task\": \"transform\", \"methods\": [\"transform\"]}";
  throwsWith([&] { pipeline(1, rte("[[1, 3]]"), transform); },
             "'steps[0].leaves[0][1]' must be a whole number from 0 to 2", "embedding leaf out of range");
  throwsWith([&] { pipeline(1, rte("[[2, 1]]"), transform); }, "'steps[0].leaves[0]' must be increasing",
             "embedding leaf order");
  throwsWith([&] { pipeline(1, rte("[]"), transform); }, "'steps[0].leaves' must have one entry per tree",
             "embedding leaves per tree");
  {
    auto m = pipeline(1, rte("[[1, 2]]"), transform);
    check(runRows(*m, Method::Transform, {0.2, 0.9}) == std::vector<double>({1, 0, 0, 1}) &&
              transformNames(*m) == std::vector<std::string>({"randomtreesembedding_0_1", "randomtreesembedding_0_2"}),
          "RandomTreesEmbedding: one-hot leaves, named as scikit-learn names them");
    auto known = pipeline(1, rte("[[1]]"), transform);
    throwsWith([&] { runRows(*known, Method::Transform, {0.9}); }, "reaches leaf 2 of tree 0",
               "embedding refuses a leaf no training row reached");
  }
}

// score (0.20): each kind's formula, and its checks.
void testScore20() {
  std::printf("score\n");
  const double nan = std::nan("");
  const auto near = [](double a, double b) { return std::fabs(a - b) <= 1e-12 * (1 + std::fabs(b)); };
  auto lin = pipeline(1, "[{\"type\": \"LinearRegression\", \"coef\": [2], \"intercept\": 1}]",
                      "{\"task\": \"regression\", \"methods\": [\"predict\"]}");
  check(lin->score == ScoreKind::R2 && scoreTakesTargets(*lin) && scoreTakesWeights(*lin),
        "a regressor's score is R^2");
  const std::vector<double> X = {0, 1, 2}, y = {1, 3, 6};
  check(near(score(*lin, X.data(), 3, y.data(), nullptr), 1 - 9.0 / 114), "R^2: 1 - residuals / spread");
  const std::vector<double> w = {1, 1, 2};
  // Weighted mean 4, residuals 2, spread 9 + 1 + 8 = 18.
  check(near(score(*lin, X.data(), 3, y.data(), w.data()), 1 - 2.0 / 18), "R^2 with sample weights");
  check(std::isnan(score(*lin, X.data(), 1, y.data(), nullptr)), "R^2 of one row is NaN, as scikit-learn's");
  const std::vector<double> flat = {1, 1};
  check(score(*lin, std::vector<double>{0, 0}.data(), 2, flat.data(), nullptr) == 1,
        "R^2 of a perfect fit to a constant is 1");
  check(score(*lin, std::vector<double>{0, 1}.data(), 2, flat.data(), nullptr) == 0,
        "R^2 missing a constant is 0, not -inf");
  throwsWith([&] { score(*lin, X.data(), 3, nullptr, nullptr); }, "score needs y", "R^2 without y");
  throwsWith([&] { score(*lin, X.data(), 3, std::vector<double>{1, nan, 2}.data(), nullptr); },
             "y[1] must hold finite numbers", "a NaN target");
  throwsWith([&] { score(*lin, X.data(), 3, y.data(), std::vector<double>{1, -1, 0}.data()); },
             "sample weights sum to zero", "weights summing to zero");
  throwsWith([&] { score(*lin, X.data(), 0, y.data(), nullptr); }, "at least one row", "no rows");

  auto clf =
      pipeline(1, "[{\"type\": \"LogisticRegression\", \"coef\": [[1]], \"intercept\": [0], \"proba\": \"logistic\"}]",
               "{\"task\": \"classification\", \"classes\": [\"a\", \"b\"], \"methods\": [\"predict\"]}");
  const std::vector<double> labels = {1, 0, -1};  // b, a, a label it doesn't know
  check(clf->score == ScoreKind::Accuracy &&
            near(score(*clf, std::vector<double>{1, -1, 1}.data(), 3, labels.data(), nullptr), 2.0 / 3) &&
            near(score(*clf, std::vector<double>{1, -1, 1}.data(), 3, labels.data(), w.data()), 0.5),
        "accuracy, plain and weighted; an unknown label is wrong");
  auto cv = pipeline(
      1, "[{\"type\": \"LogisticRegressionCV\", \"coef\": [[1]], \"intercept\": [0], \"scoring\": \"roc_auc\"}]",
      "{\"task\": \"classification\", \"classes\": [\"a\", \"b\"], \"methods\": [\"predict\"]}");
  check(cv->score == ScoreKind::None && std::find(cv->methods.begin(), cv->methods.end(), "score") == cv->methods.end(),
        "LogisticRegressionCV with its own scoring: no score");
  throwsWith([&] { score(*cv, X.data(), 1, y.data(), nullptr); }, "this model has no score",
             "score where there is none");

  auto km = pipeline(2, "[{\"type\": \"KMeans\", \"centers\": [[0, 0], [3, 4]], \"center_norms\": [0, 25]}]",
                     "{\"task\": \"clustering\", \"methods\": [\"predict\", \"transform\"]}");
  const std::vector<double> pts = {3, 3, 0, 1};
  check(km->score == ScoreKind::NegInertia && !scoreTakesTargets(*km) &&
            score(*km, pts.data(), 2, nullptr, nullptr) == -2 &&
            score(*km, pts.data(), 2, nullptr, std::vector<double>{2, 1}.data()) == -3,
        "KMeans: -inertia, weighted");
  auto ms = pipeline(2, "[{\"type\": \"MeanShift\", \"centers\": [[0, 0]], \"center_norms\": [0]}]",
                     "{\"task\": \"clustering\", \"methods\": [\"predict\"]}");
  check(ms->score == ScoreKind::None, "MeanShift has no score");

  auto poisson = pipeline(
      1, "[{\"type\": \"PoissonRegressor\", \"coef\": [0], \"intercept\": 0, \"link\": \"log\", \"power\": 1}]",
      "{\"task\": \"regression\", \"methods\": [\"predict\"]}");
  // Predicting 1 for y = 0 and 2: deviance (1 + (1 - 2 * 0)) / 2 + constant (0 + 2 log 2 - 2) / 2 against
  // the null model's, which predicts the mean 1: the same. D^2 = 0.
  check(poisson->score == ScoreKind::Deviance &&
            near(score(*poisson, std::vector<double>{0, 0}.data(), 2, std::vector<double>{0, 2}.data(), nullptr), 0),
        "PoissonRegressor: D^2 of the null model is 0");
  throwsWith([&] { score(*poisson, std::vector<double>{0}.data(), 1, std::vector<double>{-1}.data(), nullptr); },
             "y[0] is out of this model's range: it must be at least 0", "a negative count");
  auto oldGlm = pipeline(1, "[{\"type\": \"PoissonRegressor\", \"coef\": [0], \"intercept\": 0, \"link\": \"log\"}]",
                         "{\"task\": \"regression\", \"methods\": [\"predict\"]}");
  check(oldGlm->score == ScoreKind::None, "a GLM from before 0.20 (no power): no score");
  throwsWith(
      [&] {
        pipeline(
            1, "[{\"type\": \"TweedieRegressor\", \"coef\": [0], \"intercept\": 0, \"link\": \"log\", \"power\": 0.5}]",
            "{\"task\": \"regression\", \"methods\": [\"predict\"]}");
      },
      "'steps[0].power' must be a finite number, at most 0 or at least 1", "a Tweedie power between 0 and 1");
  auto scaler = pipeline(1, "[{\"type\": \"StandardScaler\", \"mean\": [0], \"scale\": [1]}]",
                         "{\"task\": \"transform\", \"methods\": [\"transform\"]}");
  check(scaler->score == ScoreKind::None, "a transformer has no score");
}

}  // namespace lktest

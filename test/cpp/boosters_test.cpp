// XGBoost, LightGBM and CatBoost models, and their own files.

#include "TestSupport.h"

namespace lktest {

namespace {

// A hand-written XGBoost model: one feature, tree 0 splits at x < 0.5, tree 1
// is a single leaf. `extra` is spliced into learner_model_param.
std::string xgbBooster(const std::string& objective, const std::string& baseScore, const std::string& tree0 = "",
                       const std::string& numFeature = "\"1\"") {
  const std::string t0 = tree0.empty() ? R"({"left_children": [1, -1, -1], "right_children": [2, -1, -1],
      "split_indices": [0, 0, 0], "split_conditions": [0.5, 0.1, 0.2], "default_left": [1, 0, 0]})"
                                       : tree0;
  return R"({"learner": {"learner_model_param": {"num_feature": )" + numFeature +
         R"(, "num_class": "0", "base_score": ")" + baseScore + R"("}, "objective": {"name": ")" + objective +
         R"("}, "gradient_booster": {"name": "gbtree", "model": {"trees": [)" + t0 +
         R"(, {"left_children": [-1], "right_children": [-1], "split_indices": [0], "split_conditions": [0.3],
      "default_left": [0]}], "tree_info": [0, 0]}}}})";
}

std::string lgbmText(const std::string& objective, const std::string& decisionType, const std::string& extra = "") {
  return "tree\nversion=v4\nnum_class=1\nnum_tree_per_iteration=1\nmax_feature_idx=0\nobjective=" + objective +
         "\n\nTree=0\nnum_leaves=2\nnum_cat=0\nsplit_feature=0\nthreshold=0.5\ndecision_type=" + decisionType +
         "\nleft_child=-1\nright_child=-2\nleaf_value=1 2\n" + extra + "\nend of trees\n";
}

std::string jsonString(const std::string& text) {
  std::string out = "\"";
  for (char c : text) {
    if (c == '\n') {
      out += "\\n";
    } else if (c == '"') {
      out += "\\\"";
    } else {
      out += c;
    }
  }
  return out + "\"";
}

}  // namespace

void testBoosters() {
  std::printf("boosters\n");
  const std::string reg = "{\"task\": \"regression\", \"methods\": [\"predict\"]}";
  const std::string two =
      "{\"task\": \"classification\", \"classes\": [0, 1], \"methods\": [\"predict\", \"predict_proba\"]}";
  const auto xgb = [&](const std::string& type, const std::string& booster, const std::string& out) {
    return pipeline(1, "[{\"type\": \"" + type + "\", \"booster\": " + booster + "}]", out);
  };

  // XGBoost: float32 throughout. 0.1f + 0.3f in float32, from the margin of
  // base_score 0.5 (-log(1/0.5 - 1) = 0).
  auto cls = xgb("XGBClassifier", xgbBooster("binary:logistic", "[5E-1]"), two);
  float m = -std::log(1.0f / 0.5f - 1.0f);
  m += 0.1f;
  m += 0.3f;
  const float p = 1.0f / (1.0f + std::exp(-m));
  check(sameValues(runRows(*cls, Method::PredictProba, {0}), {static_cast<double>(1.0f - p), static_cast<double>(p)}),
        "XGBClassifier: float32 sum and sigmoid, [1 - p, p] in float32");
  check(sameValues(runRows(*cls, Method::Predict, {0}), {1}), "XGBClassifier: class 1 when p > 0.5");
  // 0.49999999999 is 0.5 in float32, so x < 0.5 fails: the right leaf.
  auto regr = xgb("XGBRegressor", xgbBooster("reg:squarederror", "5E-1"), reg);
  float right = 0.5f;
  right += 0.2f;
  right += 0.3f;
  float left = 0.5f;
  left += 0.1f;
  left += 0.3f;
  check(sameValues(runRows(*regr, Method::Predict, {0.49999999999, 0.25}),
                   {static_cast<double>(right), static_cast<double>(left)}),
        "XGBoost compares the feature rounded to float32 (and reads base_score as XGBoost 1.x writes it)");
  check(sameValues(runRows(*regr, Method::Predict, {nan}), {static_cast<double>(left)}),
        "XGBoost: a missing value follows default_left");
  auto regrAll =
      pipeline(1, "[{\"type\": \"XGBRegressor\", \"booster\": " + xgbBooster("reg:squarederror", "5E-1") + "}]",
               "{\"task\": \"regression\", \"methods\": [\"predict\", \"apply\"]}");
  check(sameValues(runRows(*regrAll, Method::Apply, {0.25, 0.75}), {1, 0, 2, 0}),
        "XGBoost apply: each tree's leaf as XGBoost numbers its nodes");
  auto clsRaw =
      pipeline(1, "[{\"type\": \"XGBClassifier\", \"booster\": " + xgbBooster("binary:logistic", "[5E-1]") + "}]",
               "{\"task\": \"classification\", \"classes\": [0, 1], \"methods\": [\"decision_function\"]}");
  check(sameValues(runRows(*clsRaw, Method::DecisionFunction, {0}), {static_cast<double>(m)}),
        "XGBoost decision_function: the float32 margin before the sigmoid");
  check(sameValues(runRows(*regr, Method::Predict, {INFINITY, -INFINITY}),
                   {static_cast<double>(right), static_cast<double>(left)}),
        "XGBoost takes infinities");

  // LightGBM: double, x <= threshold.
  auto lgbm =
      pipeline(1, "[{\"type\": \"LGBMRegressor\", \"booster\": " + jsonString(lgbmText("regression", "2")) + "}]", reg);
  check(sameValues(runRows(*lgbm, Method::Predict, {0.5, 0.75, nan, INFINITY}), {1, 2, 1, 2}),
        "LightGBM: x <= threshold, NaN counts as 0 without a missing type");
  auto lgbmLeaves =
      pipeline(1, "[{\"type\": \"LGBMRegressor\", \"booster\": " + jsonString(lgbmText("regression", "2")) + "}]",
               "{\"task\": \"regression\", \"methods\": [\"apply\"]}");
  check(sameValues(runRows(*lgbmLeaves, Method::Apply, {0.5, 0.75}), {0, 1}),
        "LightGBM apply: the leaf's own number (pred_leaf)");
  auto lgbmNaN =
      pipeline(1, "[{\"type\": \"LGBMRegressor\", \"booster\": " + jsonString(lgbmText("regression", "8")) + "}]", reg);
  check(sameValues(runRows(*lgbmNaN, Method::Predict, {nan, -1}), {2, 1}),
        "LightGBM: missing type NaN sends NaN the default way (right here)");
  auto lgbmZero =
      pipeline(1, "[{\"type\": \"LGBMRegressor\", \"booster\": " + jsonString(lgbmText("regression", "4")) + "}]", reg);
  check(sameValues(runRows(*lgbmZero, Method::Predict, {0, 1e-36, -1}), {2, 2, 1}),
        "LightGBM: zero as missing (|x| <= 1e-35) goes the default way");
  auto lgbmCls = pipeline(
      1, "[{\"type\": \"LGBMClassifier\", \"booster\": " + jsonString(lgbmText("binary sigmoid:1", "2")) + "}]", two);
  const double q = 1.0 / (1.0 + std::exp(-2.0));
  check(sameValues(runRows(*lgbmCls, Method::PredictProba, {1}), {1.0 - q, q}), "LGBMClassifier: [1 - p, p] in double");

  const auto bad = [&](const std::string& type, const std::string& booster, const std::string& out,
                       const std::string& message, const std::string& what) {
    throwsWith([&] { pipeline(1, "[{\"type\": \"" + type + "\", \"booster\": " + booster + "}]", out); }, message,
               what);
  };
  bad("XGBRegressor", "{}", reg, "the XGBoost model has no 'steps[0].booster.learner'", "no learner");
  bad("XGBRegressor", xgbBooster("reg:squarederror", "5E-1", "", "\"2\""), reg,
      "the XGBoost model takes 2 columns, but the step receives 1", "a column count that disagrees");
  bad("XGBRegressor", xgbBooster("reg:made_up", "5E-1"), reg, "XGBoost objective 'reg:made_up' isn't supported",
      "an unsupported objective");
  bad("XGBClassifier", xgbBooster("reg:squarederror", "5E-1"), two, "objective 'reg:squarederror' doesn't give classes",
      "a classifier with a regression objective");
  bad("XGBRegressor", xgbBooster("binary:logistic", "[2]"), reg, "must be between 0 and 1 for binary:logistic",
      "a logistic base_score out of range");
  bad("XGBRegressor",
      xgbBooster("reg:squarederror", "5E-1",
                 R"({"left_children": [7, -1, -1], "right_children": [2, -1, -1], "split_indices": [0, 0, 0],
                     "split_conditions": [0.5, 0.1, 0.2], "default_left": [1, 0, 0]})"),
      reg, "node 0 left_children must be a whole number from 1 to 2", "a child out of range");
  bad("XGBRegressor",
      xgbBooster("reg:squarederror", "5E-1",
                 R"({"left_children": [1, 1, -1], "right_children": [2, 2, -1], "split_indices": [0, 0, 0],
                     "split_conditions": [0.5, 0.1, 0.2], "default_left": [1, 0, 0]})"),
      reg, "has a cycle", "a node reached twice");
  bad("XGBRegressor",
      xgbBooster("reg:squarederror", "5E-1",
                 R"({"left_children": [1, -1, -1], "right_children": [2, -1, -1], "split_indices": [3, 0, 0],
                     "split_conditions": [0.5, 0.1, 0.2], "default_left": [1, 0, 0]})"),
      reg, "splits on column 3, but the step receives 1", "a split on a column the step doesn't have");
  bad("XGBRegressor",
      xgbBooster("reg:squarederror", "5E-1",
                 R"({"left_children": [1, -1, -1], "right_children": [2, -1, -1], "split_indices": [0, 0, 0],
                     "split_conditions": [0.5, 0.1, 0.2], "default_left": [1, 0, 0], "split_type": [1, 0, 0],
                     "categories": [1], "categories_nodes": [0], "categories_segments": [1],
                     "categories_sizes": [1]})"),
      reg, "categories_sizes must be a whole number from 0 to 0", "a category segment past the list");
  bad("XGBRegressor",
      xgbBooster("reg:squarederror", "5E-1",
                 R"({"left_children": [1, -1, -1], "right_children": [2, -1], "split_indices": [0, 0, 0],
                     "split_conditions": [0.5, 0.1, 0.2], "default_left": [1, 0, 0]})"),
      reg, "has node arrays of different lengths", "node arrays of different lengths");
  bad("LGBMRegressor", "{}", reg, "'steps[0].booster' must be the LightGBM model text", "LightGBM text not a string");
  bad("LGBMRegressor", jsonString(lgbmText("custom", "2")), reg, "LightGBM objective 'custom' isn't supported",
      "an unsupported LightGBM objective");
  bad("LGBMRegressor",
      jsonString(
          lgbmText("regression", "2").replace(lgbmText("regression", "2").find("leaf_value=1 2"), 14, "leaf_value=1")),
      reg, "num_leaves must be a whole number from 1 to 1", "a leaf count the values don't back");
  bad("LGBMRegressor",
      jsonString(lgbmText("regression", "2")
                     .replace(lgbmText("regression", "2").find("right_child=-2"), 14, "right_child=-9")),
      reg, "right_child must be a whole number from -2 to 0", "a LightGBM child out of range");
  bad("LGBMRegressor",
      jsonString(lgbmText("regression", "3", "num_cat=1\ncat_boundaries=0 1\ncat_threshold=6")
                     .replace(lgbmText("regression", "3").find("num_cat=0"), 10, "")),
      reg, "categorical threshold must be a whole number from 0 to 0", "a categorical split past cat_boundaries");
  testBoosters20();
}

namespace {

// 0.20: XGBoost's several targets (multi-output trees) and multilabel
// classifiers, LightGBM's linear trees.
std::string xgbTargets(const std::string& objective, const std::string& trees, const std::string& treeInfo) {
  return R"({"learner": {"learner_model_param": {"num_feature": "1", "num_class": "0", "num_target": "2",
      "base_score": "[5E-1,5E-1]"}, "objective": {"name": ")" +
         objective + R"("}, "gradient_booster": {"name": "gbtree", "model": {"trees": [)" + trees +
         R"(], "tree_info": [)" + treeInfo + "]}}}}";
}

// A CatBoost model as CatBoost's JSON: one float feature (border 0.5) and one
// categorical feature tested one-hot for "x"; two symmetric trees and a bias
// of 10. `edit` replaces text in it.
std::string catboostJson(const std::string& from = "", const std::string& to = "", const std::string& loss = "RMSE") {
  std::string text = R"({"model_info": {"params": {"loss_function": {"type": ")" + loss +
                     R"("}}, "catboost_version_info": "Branch: tags/v1.2.10\n"},
    "features_info": {
      "float_features": [{"feature_index": 0, "flat_feature_index": 0, "feature_id": "size", "borders": [0.5],
                          "has_nans": false, "nan_value_treatment": "AsIs"}],
      "categorical_features": [{"feature_index": 0, "flat_feature_index": 1, "feature_id": "", "values": [-784473192]}]},
    "oblivious_trees": [
      {"splits": [{"split_type": "FloatFeature", "float_feature_index": 0, "border": 0.5, "split_index": 0},
                  {"split_type": "OneHotFeature", "cat_feature_index": 0, "value": -784473192, "split_index": 1}],
       "leaf_values": [1, 2, 3, 4], "leaf_weights": [1, 1, 1, 1]},
      {"splits": [], "leaf_values": [0.25]}],
    "scale_and_bias": [1, [10]]})";
  if (!from.empty()) {
    const size_t at = text.find(from);
    check(at != std::string::npos, "catboostJson: '" + from + "' is in the model");
    if (at != std::string::npos) text.replace(at, from.size(), to);
  }
  return text;
}

}  // namespace

void testCatBoost() {
  std::printf("catboost\n");
  const double nan = std::nan("");
  auto m = load(catboostJson());
  check(m->task == Task::Regression && m->features.size() == 2 && m->features[0].name == "size" &&
            m->features[0].type == FeatureType::Number && m->features[1].name == "1" &&
            m->features[1].type == FeatureType::Category &&
            m->methods == std::vector<std::string>{"predict", "decision_function", "apply", "score"} &&
            m->metadata.find("\"library_version\":\"1.2.10\"") != std::string::npos,
        "CatBoost's JSON loads with its features, a categorical one as a category");
  // CityHash64("x") & 0xffffffff is -784473192 as a signed number: the
  // one-hot test's value.
  const double x = m->strings.intern("x"), y = m->strings.intern("y");
  check(sameValues(runRows(*m, Method::Predict, {0.25, y, 0.75, y, 0.25, x, 0.75, x, nan, x, 0.5, y}),
                   {11.25, 12.25, 13.25, 14.25, 13.25, 11.25}),
        "CatBoost: x > border, a one-hot test on the category's hash, the bias");
  check(sameValues(runRows(*m, Method::Apply, {0.75, x}), {3, 0}), "CatBoost apply: each tree's leaf");
  check(sameValues(runRows(*m, Method::Predict, {0.75, kUnknownString}), {12.25}),
        "CatBoost: a category whose text is unknown matches no value");
  throwsWith([&] { runRows(*m, Method::Predict, {0.25, nan}); },
             "'1' is missing: it is a categorical feature of step 0 (CatBoostRegressor)",
             "CatBoost: a missing category");
  auto nanAbove = load(catboostJson("\"has_nans\": false, \"nan_value_treatment\": \"AsIs\"",
                                    "\"has_nans\": true, \"nan_value_treatment\": \"AsTrue\""));
  check(sameValues(runRows(*nanAbove, Method::Predict, {nan, kUnknownString}), {12.25}),
        "CatBoost: NaN above every border with nan_mode Max");

  // iterationRange, as CatBoost's ntree_start and ntree_end: the bias only
  // from the first tree.
  auto first = load(catboostJson());
  keepIterations(*first, 0, 1);
  auto second = load(catboostJson());
  keepIterations(*second, 1, 2);
  check(sameValues(runRows(*first, Method::Predict, {0.75, kUnknownString}), {12}) &&
            sameValues(runRows(*second, Method::Predict, {0.75, kUnknownString}), {0.25}),
        "CatBoost keepIterations: the trees asked for, the bias only from the first");

  // A classifier: the second class's probability from one score.
  auto cls = load(catboostJson("\"scale_and_bias\": [1, [10]]", "\"scale_and_bias\": [1, [-2.5]]", "Logloss"));
  const double p = 1. / (1. + std::exp(-(1 + 0.25 - 2.5)));
  check(
      cls->task == Task::Classification && cls->classes.size() == 2 &&
          sameValues(runRows(*cls, Method::PredictProba, {0.25, kUnknownString}), {1. - p, p}) &&
          sameValues(runRows(*cls, Method::Predict, {0.25, kUnknownString, 0.75, cls->strings.intern("x")}), {0, 1}) &&
          sameValues(runRows(*cls, Method::PredictLogProba, {0.25, kUnknownString}),
                     {-std::log(1. + std::exp(-1.25)), -std::log(1. + std::exp(1.25))}),
      "CatBoost Logloss: probabilities, labels and CatBoost's own log probabilities");

  // set_probability_threshold (0.22): CatBoost's own file keeps it in
  // model_info as text; predict compares the score with its logit. Rows
  // score -1.25 and 1.75; logit(0.2) is -1.39 and logit(0.9) is 2.20.
  std::string lowText = catboostJson("\"scale_and_bias\": [1, [10]]", "\"scale_and_bias\": [1, [-2.5]]", "Logloss");
  lowText.replace(lowText.find("\"catboost_version_info\""), 0, "\"binclass_probability_threshold\": \"0.2\", ");
  std::string highText = lowText;
  highText.replace(highText.find("\"0.2\""), 5, "\"0.9\"");
  auto low = load(lowText);
  auto high = load(highText);
  const double xs = low->strings.intern("x");
  check(sameValues(runRows(*low, Method::Predict, {0.25, kUnknownString, 0.75, xs}), {1, 1}) &&
            sameValues(runRows(*high, Method::Predict, {0.25, kUnknownString, 0.75, high->strings.intern("x")}),
                       {0, 0}) &&
            sameValues(runRows(*low, Method::PredictProba, {0.25, kUnknownString}),
                       runRows(*cls, Method::PredictProba, {0.25, kUnknownString})),
        "CatBoost: predict compares the score with the threshold's logit; probabilities don't change");
  const std::string thresholdStep = "[{\"type\": \"CatBoostClassifier\", \"loss\": \"Logloss\", "
                                    "\"probability_threshold\": 1, \"model\": " +
                                    catboostJson("", "", "Logloss") + "}]";
  const std::string predictOut = R"({"task": "classification", "classes": [0, 1], "methods": ["predict"]})";
  throwsWith([&] { pipeline(2, thresholdStep, predictOut); },
             "'steps[0].probability_threshold' must be between 0 and 1", "CatBoost: a threshold of 1");
  std::string badText = lowText;
  badText.replace(badText.find("\"0.2\""), 5, "\"most\"");
  throwsWith([&] { load(badText); }, "binclass_probability_threshold must be a number",
             "CatBoost: a threshold that isn't a number");

  // RMSEWithUncertainty (0.22): [mean, exp(2 * raw)], and no score.
  std::string twoText = catboostJson("[1, 2, 3, 4]", "[1, 0.5, 2, 0.5, 3, 0.5, 4, 0.5]", "RMSEWithUncertainty");
  twoText.replace(twoText.find("[0.25]"), 6, "[0.25, 0.25]");
  twoText.replace(twoText.find("[1, [10]]"), 9, "[1, [10, 0.5]]");
  auto two = load(twoText);
  check(two->methods == std::vector<std::string>{"predict", "decision_function", "apply"} &&
            sameValues(runRows(*two, Method::Predict, {0.25, kUnknownString}), {11.25, std::exp(2 * 1.25)}) &&
            sameValues(runRows(*two, Method::DecisionFunction, {0.25, kUnknownString}), {11.25, 1.25}),
        "CatBoost RMSEWithUncertainty: the mean and the variance, exp(2 * raw); no score");
  throwsWith([] { load(catboostJson("", "", "RMSEWithUncertainty")); },
             "has 1 output with loss 'RMSEWithUncertainty', which has 2", "CatBoost: RMSEWithUncertainty, one output");

  // A whole number in a categorical column is hashed as its digits.
  const std::string numberStep = "[{\"type\": \"CatBoostRegressor\", \"loss\": \"RMSE\", \"model\": " +
                                 catboostJson("-784473192]", std::to_string(-784473192) + "]") + "}]";
  auto number = pipeline(2, numberStep, "{\"task\": \"regression\", \"methods\": [\"predict\"]}");
  check(sameValues(runRows(*number, Method::Predict, {0.25, 7}), {11.25}),
        "CatBoost: a categorical feature in a number column");
  throwsWith([&] { runRows(*number, Method::Predict, {0.25, 1.5}); }, "'x1' must be a whole number",
             "CatBoost: a fraction as a category");

  throwsWith([] { load(catboostJson("\"split_index\": 1", "\"split_index\": 2")); },
             "split_index' must be a whole number from 0 to 1", "CatBoost: a split_index past the features' borders");
  throwsWith([] { load(catboostJson("\"border\": 0.5, \"split_index\": 0", "\"border\": 0.75, \"split_index\": 0")); },
             "isn't the feature and border its split_index stands for",
             "CatBoost: a split that isn't its split_index's");
  throwsWith([] { load(catboostJson("[1, 2, 3, 4]", "[1, 2, 3]")); }, "leaf_values' must hold 4 values",
             "CatBoost: too few leaf values");
  throwsWith([] { load(catboostJson("\"borders\": [0.5]", "\"borders\": [0.5, 0.25]")); }, "borders' must be ascending",
             "CatBoost: borders out of order");
  throwsWith([] { load(catboostJson("\"flat_feature_index\": 1", "\"flat_feature_index\": 0")); },
             "names column 0 a second time", "CatBoost: two features on one column");
  throwsWith([] { load(catboostJson("\"flat_feature_index\": 1", "\"flat_feature_index\": 5")); },
             "flat_feature_index' must be a whole number from 0 to 1", "CatBoost: a column past the features");
  // A ranking loss (0.22) loads as CatBoostRanker: the raw score, and no score method.
  auto ranker = load(catboostJson("", "", "YetiRank"));
  check(ranker->methods == std::vector<std::string>{"predict", "decision_function", "apply"} &&
            sameValues(runRows(*ranker, Method::Predict, {0.25, y}), {11.25}),
        "CatBoost: a ranking loss loads as a ranker, without score");
  throwsWith([] { load(catboostJson("", "", "YetiRankish")); },
             "loss' is 'YetiRankish', which isn't a regressor's loss this runtime knows", "CatBoost: an unknown loss");
  throwsWith([] { pipeline(1, "[{\"type\": \"CatBoostRanker\", \"loss\": \"RMSE\", \"model\": {}}]",
                        "{\"task\": \"regression\", \"methods\": [\"predict\"]}"); },
             "'steps[0].loss' is 'RMSE', which isn't a ranking loss this runtime knows (YetiRank,",
             "CatBoostRanker with a regressor's loss");
  throwsWith([] { load(catboostJson("\"params\"", "\"other\"")); }, "CatBoost model: can't tell its loss function",
             "CatBoost JSON without its parameters");
  throwsWith([] { load(catboostJson("\"scale_and_bias\": [1, [10]]", "\"scale_and_bias\": [1, 10]")); },
             "scale_and_bias' must be [scale, [a bias per output]]", "CatBoost: a bias that isn't a list");
  throwsWith(
      [] {
        load(catboostJson("\"categorical_features\"",
                          "\"ctrs\": [{\"ctr_type\": \"Borders\", \"elements\": [{\"combination_element\": "
                          "\"cat_feature_value\", \"cat_feature_index\": 0}], \"identifier\": \"k\", "
                          "\"prior_numerator\": 0, \"prior_denomerator\": 1, \"shift\": 0, \"scale\": 1, "
                          "\"target_border_idx\": 0, \"borders\": [0.5]}], \"categorical_features\""));
      },
      "ctr_data' must hold the tables of the model's CTRs", "CatBoost: CTRs without their tables");
  throwsWith(
      [] {
        load(catboostJson("\"float_features\"", "\"text_features\": [{\"feature_index\": 0}], \"float_features\""));
      },
      "CatBoost's text and embedding features aren't supported", "CatBoost: a text feature");
  // Non-symmetric trees: right when the test passes; no apply.
  auto grown = load(catboostJson(
      "\"oblivious_trees\": [",
      "\"trees\": [{\"split\": {\"split_type\": \"FloatFeature\", \"float_feature_index\": 0, \"border\": 0.5, "
      "\"split_index\": 0}, \"left\": {\"value\": 5, \"weight\": 1}, \"right\": {\"split\": {\"split_type\": "
      "\"OneHotFeature\", \"cat_feature_index\": 0, \"value\": -784473192, \"split_index\": 1}, \"left\": "
      "{\"value\": 6}, \"right\": {\"value\": 7}}}], \"unused\": ["));
  check(grown->methods == std::vector<std::string>{"predict", "decision_function", "score"} &&
            sameValues(
                runRows(*grown, Method::Predict,
                        {0.25, kUnknownString, 0.75, grown->strings.intern("y"), 0.75, grown->strings.intern("x")}),
                {15, 16, 17}),
        "CatBoost: non-symmetric trees");
}

void testBoosters20() {
  const std::string two = "{\"task\": \"regression\", \"targets\": 2, \"methods\": [\"predict\"]}";
  const std::string labels =
      "{\"task\": \"classification\", \"classes\": [[0, 1], [0, 1]], \"methods\": [\"predict\", "
      "\"predict_proba\"]}";
  // A multi-output tree: x < 0.5 goes to leaf vector 1, else 0.
  const std::string vectorTree = R"({"left_children": [1, -1, -1], "right_children": [2, 1, 0],
      "split_indices": [0, 0, 0], "split_conditions": [0.5, 0, 0], "default_left": [1, 0, 0],
      "leaf_weights": [0.25, -1, 2, 0.5], "tree_param": {"size_leaf_vector": "2"}})";
  const std::string singleTree = R"({"left_children": [-1], "right_children": [-1], "split_indices": [0],
      "split_conditions": [0.3], "default_left": [0]})";
  const auto step = [](const std::string& type, const std::string& booster) {
    return "[{\"type\": \"" + type + "\", \"booster\": " + booster + "}]";
  };
  // Classes per output need schema_version 3.
  const auto pipeline = [](size_t, const std::string& steps, const std::string& output) {
    return load(doc("\"format\": \"learnkit\", \"schema_version\": 3", "[{\"name\": \"x0\", \"type\": \"number\"}]",
                    steps, output));
  };
  auto reg =
      pipeline(1, step("XGBRegressor", xgbTargets("reg:squarederror", vectorTree + ", " + vectorTree, "0, 0")), two);
  const auto sum = [](float base, float leaf) {
    float v = base;
    v += leaf;
    v += leaf;
    return static_cast<double>(v);
  };
  check(sameValues(runRows(*reg, Method::Predict, {0.25, 0.75, nan}),
                   {sum(0.5f, 2), sum(0.5f, 0.5f), sum(0.5f, 0.25f), sum(0.5f, -1), sum(0.5f, 2), sum(0.5f, 0.5f)}),
        "XGBoost multi-output trees: each leaf's vector, one value per target");
  auto multilabel = pipeline(1, step("XGBClassifier", xgbTargets("binary:logistic", vectorTree, "0")), labels);
  const auto sigmoid = [](float leaf) {
    float m = 0;
    m += leaf;
    return static_cast<double>(1.0f / (1.0f + std::exp(-m)));
  };
  check(sameValues(runRows(*multilabel, Method::PredictProba, {0.75}), {sigmoid(0.25f), sigmoid(-1)}),
        "XGBClassifier multilabel: each label's probability");
  check(sameValues(runRows(*multilabel, Method::Predict, {0.75, 0.25}), {1, 0, 1, 1}),
        "XGBClassifier multilabel: 1 where the probability is above 0.5");

  const auto bad = [&](const std::string& type, const std::string& booster, const std::string& out,
                       const std::string& message, const std::string& what) {
    throwsWith([&] { pipeline(1, step(type, booster), out); }, message, what);
  };
  std::string noWeights = vectorTree;
  const std::string weights = "\"leaf_weights\": [0.25, -1, 2, 0.5], ";
  noWeights.replace(noWeights.find(weights), weights.size(), "");
  bad("XGBRegressor", xgbTargets("reg:squarederror", noWeights + ", " + noWeights, "0, 0"), two,
      "is a multi-output tree without 'leaf_weights'", "a multi-output tree without its leaf vectors");
  std::string threeWide = vectorTree;
  threeWide.replace(threeWide.find("\"2\"}}"), 3, "\"3\"");
  bad("XGBRegressor", xgbTargets("reg:squarederror", threeWide, "0"), two,
      "has leaf vectors of 3.000000 values, but the model has 2 outputs", "leaf vectors of the wrong size");
  std::string pastEnd = vectorTree;
  pastEnd.replace(pastEnd.find("[2, 1, 0]"), 9, "[2, 1, 5]");
  bad("XGBRegressor", xgbTargets("reg:squarederror", pastEnd, "0"), two,
      "leaf index (right_children) must be a whole number from 0 to 1", "a leaf vector past leaf_weights");
  bad("XGBRegressor", xgbTargets("reg:squarederror", vectorTree + ", " + singleTree, "0, 1"), two,
      "mixes multi-output trees with single-output ones", "multi-output and single-output trees together");
  bad("XGBClassifier", xgbTargets("reg:squarederror", vectorTree, "0"), labels,
      "a multilabel model needs a logistic output per label (2)", "a multilabel classifier without a sigmoid");

  // LightGBM linear trees: leaf 0 is 1.5 + 2x, leaf 1 the constant 3; a row
  // with NaN in a leaf's features (NaN goes left here, as 0) gets the
  // leaf's plain value.
  const std::string reg1 = "{\"task\": \"regression\", \"methods\": [\"predict\"]}";
  const std::string linear = "is_linear=1\nleaf_const=1.5 3\nnum_features=1 0\nleaf_features=0 \nleaf_coeff=2 \n";
  auto lin = pipeline(1, step("LGBMRegressor", jsonString(lgbmText("regression", "2", linear))), reg1);
  check(sameValues(runRows(*lin, Method::Predict, {0.25, 0.75, nan}), {1.5 + 2 * 0.25, 3, 1}),
        "LightGBM linear trees: leaf_const plus the leaf's coefficients, its leaf_value on NaN");
  bad("LGBMRegressor",
      jsonString(lgbmText("regression", "2",
                          "is_linear=1\nleaf_const=1 3\nnum_features=1 0\nleaf_features=4 \nleaf_coeff=2 \n")),
      reg1, "leaf_features must be a whole number from 0 to 0", "a linear leaf on a column the step doesn't have");
  bad("LGBMRegressor",
      jsonString(lgbmText("regression", "2",
                          "is_linear=1\nleaf_const=1 3\nnum_features=1 1\nleaf_features=0 \nleaf_coeff=2 \n")),
      reg1, "leaf_features and leaf_coeff must hold num_features values per leaf", "too few linear coefficients");
  bad("LGBMRegressor", jsonString(lgbmText("regression", "2", "is_linear=1\nleaf_const=1\nnum_features=0 0\n")), reg1,
      "leaf_const and num_features must have num_leaves values", "a leaf_const per leaf missing");
}

// gblinear (0.22): two features, weights then the bias; and the wrapper's
// classifiers that predict classes.
void testXGBoostLinear() {
  std::printf("xgboost gblinear\n");
  const std::string kHeader6 = "\"format\": \"learnkit\", \"schema_version\": 6";
  const double nan = std::nan("");
  const auto linear = [](const std::string& weights, const std::string& numClass = "0",
                         const std::string& objective = "reg:squarederror") {
    return R"({"learner": {"learner_model_param": {"num_feature": "2", "num_class": ")" + numClass +
           R"(", "base_score": "[5E-1]"}, "objective": {"name": ")" + objective +
           R"("}, "gradient_booster": {"name": "gblinear", "model": {"weights": )" + weights + "}}}}";
  };
  auto m = load(linear("[0.1, 0.2, 0.3]"));
  check(m->methods == std::vector<std::string>{"predict", "decision_function", "score"},
        "gblinear: no apply, as it has no trees");
  float psum = 0.3f + 0.5f;  // bias + base margin
  psum += static_cast<float>(2.0) * 0.1f;
  psum += static_cast<float>(0.7) * 0.2f;
  check(sameValues(runRows(*m, Method::Predict, {2.0, 0.7}), {static_cast<double>(psum)}),
        "gblinear: bias + base margin, then x * w in float32, feature by feature");
  float skip = 0.3f + 0.5f;
  skip += static_cast<float>(0.7) * 0.2f;
  check(sameValues(runRows(*m, Method::Predict, {nan, 0.7}), {static_cast<double>(skip)}),
        "gblinear: a missing feature adds nothing");
  // Several quantiles: XGBoost puts them in rising order from 3.4, and gives
  // them as the model does before. The file's version decides, or a step's
  // "sorted_quantiles" in an exported document.
  const auto quantiles = [](const std::string& version) {
    return R"({"learner": {"learner_model_param": {"num_feature": "2", "num_class": "0", "num_target": "2",)"
           R"( "base_score": "[5E-1]"}, "objective": {"name": "reg:quantileerror"}, "gradient_booster":)"
           R"( {"name": "gblinear", "model": {"weights": [0, 0, 0, 0, 1, 0]}}})" +
           version + "}";
  };
  check(
      sameValues(runRows(*load(quantiles("")), Method::Predict, {2.0, 0.7}), {0.5, 1.5}) &&
          sameValues(runRows(*load(quantiles(R"(, "version": [3, 4, 0])")), Method::Predict, {2.0, 0.7}), {0.5, 1.5}) &&
          sameValues(runRows(*load(quantiles(R"(, "version": [4, 0, 0])")), Method::Predict, {2.0, 0.7}), {0.5, 1.5}),
      "quantiles: in rising order, as XGBoost 3.4 and later give them");
  check(sameValues(runRows(*load(quantiles(R"(, "version": [3, 3, 2])")), Method::Predict, {2.0, 0.7}), {1.5, 0.5}) &&
            sameValues(runRows(*load(quantiles(R"(, "version": [2, 1, 0])")), Method::Predict, {2.0, 0.7}), {1.5, 0.5}),
        "quantiles: as the model gives them for a file saved by XGBoost before 3.4");
  const auto exported = [&](const std::string& field) {
    return load(doc(kHeader6, R"([{"name": "a", "type": "number"}, {"name": "b", "type": "number"}])",
                    R"([{"type": "XGBRegressor", )" + field + R"("booster": )" + quantiles("") + "}]",
                    R"({"task": "regression", "methods": ["predict"], "targets": 2})"));
  };
  check(sameValues(runRows(*exported(R"("sorted_quantiles": false, )"), Method::Predict, {2.0, 0.7}), {1.5, 0.5}) &&
            sameValues(runRows(*exported(R"("sorted_quantiles": true, )"), Method::Predict, {2.0, 0.7}), {0.5, 1.5}) &&
            sameValues(runRows(*exported(""), Method::Predict, {2.0, 0.7}), {0.5, 1.5}),
        "quantiles: an exported model's sorted_quantiles");
  throwsWith([&] { exported(R"("sorted_quantiles": "no", )"); }, "sorted_quantiles' must be",
             "sorted_quantiles: not a boolean");
  throwsWith([&] { load(linear("[0.1, 0.2]")); }, "weights' must have (num_feature + 1) * 1 values; it has 2",
             "gblinear: too few weights");
  throwsWith([&] { load(linear("[0.1, 0.2, 0.3, 0.4, 0.5, 0.6]", "3", "multi:softprob")); },
             "weights' must have (num_feature + 1) * 3 values; it has 6", "gblinear: too few weights for the classes");
  throwsWith([&] { load(linear("[0.1, null, 0.3]")); }, "model.weights[1]' must be a number",
             "gblinear: a null weight");

  // The wrapper's predict_proba for binary:hinge: offered only with "probabilities".
  const std::string hinge = linear("[1, 0, -1]", "0", "binary:hinge");
  const std::string probaOut =
      "{\"task\": \"classification\", \"classes\": [0, 1], \"methods\": [\"predict\", \"predict_proba\"]}";
  auto wrapped =
      pipeline(2, "[{\"type\": \"XGBClassifier\", \"probabilities\": true, \"booster\": " + hinge + "}]", probaOut);
  check(sameValues(runRows(*wrapped, Method::PredictProba, {2, 0, 0, 0}), {0, 1, 1, 0}) &&
            sameValues(runRows(*wrapped, Method::Predict, {2, 0, 0, 0}), {1, 0}),
        "binary:hinge through XGBClassifier: predict_proba [1 - class, class]");
  throwsWith([&] { pipeline(2, "[{\"type\": \"XGBClassifier\", \"booster\": " + hinge + "}]", probaOut); },
             "lists 'predict_proba', which this version of react-native-learnkit can't compute",
             "binary:hinge without \"probabilities\" has no predict_proba");
  // "missing" (0.22): XGBoost's missing value other than NaN, compared in float32.
  const std::string regOut = "{\"task\": \"regression\", \"methods\": [\"predict\"]}";
  const std::string plain = linear("[0.1, 0.2, 0.3]");
  auto sentinel = pipeline(2, "[{\"type\": \"XGBRegressor\", \"missing\": -1.1, \"booster\": " + plain + "}]", regOut);
  check(sameValues(runRows(*sentinel, Method::Predict, {-1.1, 0.7}), runRows(*m, Method::Predict, {nan, 0.7})) &&
            sameValues(runRows(*sentinel, Method::Predict, {static_cast<float>(-1.1), 0.7}),
                       runRows(*m, Method::Predict, {nan, 0.7})) &&
            sameValues(runRows(*sentinel, Method::Predict, {nan, 0.7}), runRows(*m, Method::Predict, {nan, 0.7})) &&
            sameValues(runRows(*sentinel, Method::Predict, {2.0, 0.7}), runRows(*m, Method::Predict, {2.0, 0.7})),
        "XGBoost's missing: the value (in float32) and NaN are missing, others aren't");
  throwsWith([&] { pipeline(2, "[{\"type\": \"XGBRegressor\", \"missing\": \"x\", \"booster\": " + plain + "}]",
                            regOut); },
             "missing' must be a number", "XGBoost's missing: not a number");
  throwsWith([&] { pipeline(2, "[{\"type\": \"XGBRegressor\", \"missing\": [1], \"booster\": " + plain + "}]",
                            regOut); },
             "missing' must be a number", "XGBoost's missing: a list");
  auto own = load(hinge);
  check(own->methods == std::vector<std::string>{"predict", "decision_function", "score"} &&
            !supports(*own, Method::PredictProba),
        "XGBoost's own binary:hinge file predicts classes only");
}

void testNativeModels() {
  std::printf("native models\n");
  // XGBoost's JSON as XGBoost saves it: a classifier named f0, f1, ...
  auto xgb = load(xgbBooster("binary:logistic", "[5E-1]"));
  check(xgb->task == Task::Classification && xgb->classes.size() == 2 && xgb->features.size() == 1 &&
            xgb->features[0].name == "f0" &&
            xgb->methods == std::vector<std::string>{"predict", "predict_proba", "decision_function", "apply", "score"},
        "an XGBoost JSON model loads as a classifier with XGBoost's feature names");
  auto cls =
      pipeline(1, "[{\"type\": \"XGBClassifier\", \"booster\": " + xgbBooster("binary:logistic", "[5E-1]") + "}]",
               "{\"task\": \"classification\", \"classes\": [0, 1], \"methods\": [\"predict\", "
               "\"predict_proba\"]}");
  check(sameBits(runRows(*xgb, Method::PredictProba, {0, 1, nan}), runRows(*cls, Method::PredictProba, {0, 1, nan})),
        "an XGBoost JSON model predicts as its exported form");
  auto reg = load(xgbBooster("reg:squarederror", "5E-1"));
  check(reg->task == Task::Regression &&
            reg->methods == std::vector<std::string>{"predict", "decision_function", "apply", "score"},
        "an XGBoost regression objective loads as a regressor");
  auto lgbm = load(lgbmText("regression", "2"));
  check(lgbm->task == Task::Regression && lgbm->features.size() == 1 && lgbm->features[0].name == "Column_0",
        "LightGBM text loads with LightGBM's feature names");
  check(sameValues(runRows(*lgbm, Method::Predict, {0.5, 0.75}), {1, 2}), "LightGBM text predicts");
  auto named = load(lgbmText("binary sigmoid:1", "2", "").replace(0, 5, "tree\nfeature_names=height\n"));
  check(named->task == Task::Classification && named->features[0].name == "height",
        "LightGBM text: a binary objective is a classifier, named from feature_names");

  throwsWith([] { load("tree\nversion=v4\nmax_feature_idx=0\n\nTree=0\n"); },
             "LightGBM model: the LightGBM model has no objective line", "LightGBM text without an objective");
  throwsWith([] { load(lgbmText("regression", "2").replace(0, 5, "tree\nfeature_names=a b\n")); },
             "the LightGBM model has 2 feature_names for 1 features", "LightGBM names that disagree with the count");
  std::string wide = xgbBooster("reg:squarederror", "5E-1");
  wide.replace(wide.find("\"num_feature\": \"1\""), 18, "\"num_feature\": \"100000\"");
  throwsWith([&] { load(wide); }, "has 100000 features and no feature names; learnkit names at most 65536",
             "an XGBoost model with too many unnamed features");
  std::string badNames = xgbBooster("reg:squarederror", "5E-1");
  badNames.replace(badNames.find("\"learner_model_param\""), 0, "\"feature_names\": [\"a\", \"b\"], ");
  throwsWith([&] { load(badNames); }, "the XGBoost model has 2 feature_names for 1 features",
             "XGBoost names that disagree with the count");
  throwsWith([] { load("{\"learner\": {}}"); }, "XGBoost model: the XGBoost model has no",
             "an XGBoost JSON without a model");
  throwsWith([] { load("{\"steps\": []}"); }, "not a learnkit model file", "other JSON is still refused");

  // reg:linear, XGBoost 1.x's name for reg:squarederror.
  check(sameValues(runRows(*load(xgbBooster("reg:linear", "5E-1")), Method::Predict, {0.25}),
                   runRows(*load(xgbBooster("reg:squarederror", "5E-1")), Method::Predict, {0.25})),
        "reg:linear predicts as reg:squarederror");

  // iterationRange: rounds [begin, end) of a booster; tree 1 alone adds 0.3.
  auto two = load(xgbBooster("reg:squarederror", "5E-1"));
  keepIterations(*two, 1, 2);
  float one = 0.5f;
  one += 0.3f;
  check(sameValues(runRows(*two, Method::Predict, {0.25}), {static_cast<double>(one)}) &&
            runRows(*two, Method::Apply, {0.25}).size() == 1 && !two->hasSample,
        "keepIterations keeps the rounds asked for, base margin included");
  throwsWith([] { keepIterations(*load(xgbBooster("reg:squarederror", "5E-1")), 0, 3); },
             "iterationRange [0, 3] must be whole numbers [begin, end] with 0 <= begin < end <= 2",
             "an iteration range past the model's rounds");
  throwsWith([] { keepIterations(*load(xgbBooster("reg:squarederror", "5E-1")), 1, 1); }, "0 <= begin < end",
             "an empty iteration range");
  throwsWith(
      [] {
        keepIterations(*pipeline(1, "[{\"type\": \"LinearRegression\", \"coef\": [1], \"intercept\": 0}]",
                                 "{\"task\": \"regression\", \"methods\": [\"predict\"]}"),
                       0, 1);
      },
      "iterationRange is for a model whose final step is XGBoost, LightGBM or CatBoost (this one ends in "
      "LinearRegression)",
      "an iteration range on a linear model");

  // UBJSON: a hand-written `{"learner": ...}` cut short, and lengths that
  // claim more than the input holds.
  const auto ubj = [](std::initializer_list<int> bytes) {
    std::string out;
    for (int b : bytes) out += static_cast<char>(b);
    return out;
  };
  throwsWith([&] { load(ubj({'{', 'U', 7, 'l', 'e', 'a', 'r'})); }, "XGBoost UBJSON model: UBJSON parse error at byte",
             "UBJSON cut short");
  throwsWith([&] { load(ubj({'{', 'U', 1, 'a', '[', '$', 'Z', '#', 'l', 0x7f, 0xff, 0xff, 0xff})); },
             "a container typed with no-byte values", "a UBJSON array of a billion nulls");
  throwsWith([&] { load(ubj({'{', 'U', 1, 'a', '[', '$', 'd', '#', 'U', 200, 0, 0, 0, 0})); },
             "a length past the end of the input", "a UBJSON numeric array longer than the input");
  throwsWith([&] { load(ubj({'{', 'U', 1, 'a', 'S', 'L', 0, 0, 0, 0, 0, 0, 0, 9, 'x'})); },
             "a length past the end of the input", "a UBJSON string longer than the input");
  throwsWith([&] { load(ubj({'{', 'U', 1, 'a', 'Z', '}', 'x'})); }, "unexpected data after the document",
             "bytes after a UBJSON document");
}

}  // namespace lktest

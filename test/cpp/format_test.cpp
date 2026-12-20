// The JSON parser, the file's header and layout, integrity hashes, inspect, packed arrays and
// binary files, and the loader's errors.

#include "TestSupport.h"

namespace lktest {

void testJson() {
  std::printf("json\n");
  const std::string text = R"({"a": [1, 2.5, -3e2], "b": ["x", null, true], "c": {"d": NaN}, "e": "é"})";
  Value v = parseJson(text.data(), text.size());
  check(v["a"].type() == Value::Type::NumberArray && v["a"].size() == 3, "numeric arrays are compact");
  check(v["a"].numberAt(2) == -300, "exponent");
  check(v["b"].at(1).isNull() && v["b"].at(2).isNumber(), "mixed array");

  // Numbers read on the fast paths (Clinger, Eisel-Lemire) must have strtod's
  // bits: random numbers across the digit counts and exponents where they
  // decide, plus their edges (2^53, 10^22, -0, leading zeros, long fractions,
  // 19 and 20 digits, halfway cases).
  {
    std::vector<std::string> tokens = {"0",
                                       "-0",
                                       "0.0",
                                       "-0.0",
                                       "9007199254740992",
                                       "9007199254740993",
                                       "-9007199254740993",
                                       "1e22",
                                       "1e23",
                                       "1.5e-22",
                                       "1e-23",
                                       "0.000000000000000000000000001",
                                       "123456789012345678",
                                       "0.1",
                                       "0.30000000000000004",
                                       "1.7976931348623157e308",
                                       "5e-324",
                                       "1E+2",
                                       "2.5E-3",
                                       "100000000000000000000000",
                                       "0.00000000000000000000000000000000000000000000001"};
    // Integers exactly halfway between two doubles, (2^53 + odd) × 2^j: ties
    // round to even.
    for (int j = 0; j < 11; ++j) {
      for (uint64_t odd = 1; odd < 200; odd += 2) {
        const uint64_t v = ((uint64_t{1} << 53) + odd) << j;
        if (v < 10000000000000000000ULL) tokens.push_back(std::to_string(v));
      }
    }
    std::mt19937_64 rng(42);
    for (int i = 0; i < 200000; ++i) {
      const int digits = 1 + static_cast<int>(rng() % 19);
      std::string m;
      for (int d = 0; d < digits; ++d) m += static_cast<char>('0' + rng() % 10);
      while (m.size() > 1 && m[0] == '0') m.erase(0, 1);
      std::string t = (rng() % 2 ? "-" : "");
      const size_t point = rng() % (m.size() + 1);
      if (point == 0 || point == m.size()) {
        t += m;
      } else {
        t += m.substr(0, point) + "." + m.substr(point);
      }
      if (rng() % 3 == 0) t += "e" + std::to_string(static_cast<int>(rng() % 61) - 30);
      tokens.push_back(t);
    }
    size_t mismatches = 0;
    std::string first;
    for (const std::string& t : tokens) {
      const std::string doc = "[" + t + "]";
      const double got = parseJson(doc.data(), doc.size()).numberAt(0);
      const double want = std::strtod(t.c_str(), nullptr);
      if (std::memcmp(&got, &want, sizeof got) != 0) {
        if (!mismatches++) first = t;
      }
    }
    check(mismatches == 0,
          "numbers read with strtod's bits" + (first.empty() ? "" : " (first mismatch: " + first + ")"));
  }
  check(std::isnan(v["c"]["d"].number()), "NaN token");
  check(v["e"].string() == "\xc3\xa9", "unicode escape");
  const std::string asString = R"({"n": "5"})";
  throwsWith([&] { parseJson(asString.data(), asString.size())["n"].number(); }, "not a number",
             "strings are not numbers");
  const std::string bad = R"({"a": [1, 2})";
  throwsWith([&] { parseJson(bad.data(), bad.size()); }, "", "malformed JSON throws");

  // A locale with a decimal comma must not change how numbers read.
  const char* previous = std::setlocale(LC_NUMERIC, nullptr);
  const std::string saved = previous ? previous : "C";
  for (const char* name : {"de_DE.UTF-8", "de_DE", "fr_FR.UTF-8"}) {
    if (!std::setlocale(LC_NUMERIC, name)) continue;
    const std::string decimal = R"([0.5, 1.25e2])";
    Value d = parseJson(decimal.data(), decimal.size());
    check(d.numberAt(0) == 0.5 && d.numberAt(1) == 125, std::string("decimal point under ") + name);
    // Writing too: metadata and category names are JSON and text with '.'.
    check(toJson(parseJson(R"({"lr":0.1})", 10)) == R"({"lr":0.10000000000000001})" && formatDouble(1.5) == "1.5",
          std::string("numbers written under ") + name);
    char* end = nullptr;
    const char* lightgbm = "0.25 -1.5e-3 x";
    const double first = parseDouble(lightgbm, &end);
    const double second = parseDouble(end, &end);
    check(first == 0.25 && second == -1.5e-3 && std::string(end) == " x",
          std::string("numbers in a library's text read under ") + name);
    break;
  }
  std::setlocale(LC_NUMERIC, saved.c_str());
}

void testValidFiles(const std::string& dir) {
  std::printf("valid files\n");
  auto reg = load(readFile(dir + "/regression_minimal.lk.json"));
  check(reg->schemaVersion == 1, "schema_version");
  check(reg->sklearnVersion == "1.10.0" && reg->exporterVersion == "0.0.1", "versions");
  check(reg->task == Task::Regression, "regression task");
  check(reg->numFeatures() == 2 && reg->features[1].name == "monthly_spend", "features");
  check(reg->classes.empty() && !reg->hasSample, "no classes, no sample");
  check(reg->methods == std::vector<std::string>{"predict", "score"}, "methods: a regressor's score is derived");
  check(reg->steps.size() == 2 && reg->steps[0].type == "StandardScaler", "steps");
  // (18 - 12) / 6 * 0.5 + (60 - 40) / 20 * -1.25 + 3
  check(sameValues(runRows(*reg, Method::Predict, {18, 60}), {2.25}), "scaler + linear regression");

  auto clf = load(readFile(dir + "/classifier_with_sample.lk.json"));
  check(clf->task == Task::Classification, "classification task");
  check(clf->classes.size() == 2 && !clf->classes[0].isNumber && clf->classes[1].text == "churn", "string classes");
  check(clf->hasSample && clf->sample.rows == 3 && clf->sample.outputs.size() == 3, "sample");
  check(std::isnan(clf->sample.inputs[1]), "null sample input reads as NaN");
  const SelfTestResult st = selfTest(*clf);
  check(st.passed && st.rows == 3 && st.values == 3 + 6 + 3, "hand-computed sample passes selfTest");

  auto numeric = load(doc(kHeader, "[{\"name\": \"x\", \"type\": \"number\"}]",
                          "[{\"type\": \"LogisticRegression\", \"coef\": [[1], [2], [3]], \"intercept\": [0, 0, 0]}]",
                          "{\"task\": \"classification\", \"classes\": [0, 1, 2], \"methods\": [\"predict\"]}"));
  check(numeric->classes.size() == 3 && numeric->classes[2].isNumber && numeric->classes[2].number == 2,
        "numeric classes");
  check(!supports(*numeric, Method::PredictProba), "no proba kind, no predict_proba");
}

void testErrors() {
  std::printf("errors\n");
  const std::string x = "[{\"name\": \"x\", \"type\": \"number\"}]";
  const std::string lr = "[{\"type\": \"LinearRegression\", \"coef\": [2], \"intercept\": 1}]";
  throwsWith([] { load(""); }, "empty", "empty file");
  throwsWith([] { load("[1, 2]"); }, "JSON object", "not an object");
  throwsWith([] { load(doc("\"format\": \"onnx\", \"schema_version\": 1")); }, "not a learnkit model file",
             "wrong format");
  throwsWith([] { load(doc("\"format\": \"learnkit\", \"schema_version\": " + std::to_string(kSchemaVersion + 1))); },
             "upgrade react-native-learnkit", "newer schema");
  throwsWith([] { load(doc("\"format\": \"learnkit\", \"schema_version\": 1.5")); }, "positive integer",
             "fractional schema");
  throwsWith([] { load(doc("\"format\": \"learnkit\", \"schema_version\": 4294967295")); },
             "schema_version 4294967295 but this runtime reads up to", "a schema version past int's range");
  throwsWith([] { load(doc("\"format\": \"learnkit\"")); }, "missing 'schema_version'", "missing schema");
  throwsWith([] { load(doc(kHeader, "[]")); }, "must not be empty", "no features");
  throwsWith(
      [] { load(doc(kHeader, "[{\"name\": \"x\", \"type\": \"number\"}, {\"name\": \"x\", \"type\": \"number\"}]")); },
      "duplicate feature name 'x'", "duplicate feature");
  throwsWith([] { load(doc(kHeader, "[{\"name\": \"x\", \"type\": \"date\"}]")); }, "input.features[0].type",
             "bad feature type");
  throwsWith([] { load(doc(kHeader, "[{\"name\": \"x\", \"type\": \"text\"}]")); },
             "step 0 (LinearRegression) can't read text, but its column 'x' holds text",
             "text reaching a linear model");
  throwsWith([] { load(doc(kHeader, "[{\"name\": \"plan\", \"type\": \"category\"}]")); },
             "step 0 (LinearRegression) needs numbers, but its column 'plan' holds category strings",
             "category input straight into an estimator");
  throwsWith([&] { load(doc(kHeader, x, "[]")); }, "'steps' must not be empty", "no steps");
  throwsWith(
      [&] {
        load(doc(kHeader, x,
                 "[{\"type\": \"KBinsDiscretizer\", \"bin_edges\": [[0, 2, 1]], \"encode\": \"ordinal\", "
                 "\"float32\": false}]"));
      },
      "'steps[0].bin_edges[0]' must be in increasing order", "KBins edges out of order");
  throwsWith(
      [&] {
        load(doc(
            kHeader, x,
            "[{\"type\": \"KBinsDiscretizer\", \"bin_edges\": [[0]], \"encode\": \"ordinal\", \"float32\": false}]"));
      },
      "at least 2 edges", "KBins without a bin");
  throwsWith(
      [&] {
        load(doc(kHeader, x,
                 "[{\"type\": \"KBinsDiscretizer\", \"bin_edges\": [[0, 1]], \"encode\": \"sparse\", "
                 "\"float32\": false}]"));
      },
      "'steps[0].encode' must be 'ordinal' or 'onehot'", "KBins encode");
  throwsWith(
      [&] {
        load(doc(kHeader, x, "[{\"type\": \"PolynomialFeatures\", \"terms\": [[-1, 0], [1, 0]], \"output\": [0, 1]}]"));
      },
      "steps[0].terms[1][0]", "polynomial term from a later term");
  throwsWith(
      [&] { load(doc(kHeader, x, "[{\"type\": \"PolynomialFeatures\", \"terms\": [[-1, 0]], \"output\": [0, 1]}]")); },
      "steps[0].output[1]", "polynomial output past the terms");
  throwsWith(
      [&] {
        load(doc(kHeader, x,
                 "[{\"type\": \"PowerTransformer\", \"method\": \"log\", \"lambdas\": [1], \"mean\": null, "
                 "\"scale\": null}]"));
      },
      "'steps[0].method' must be 'yeo-johnson' or 'box-cox'", "power method");
  throwsWith(
      [&] {
        load(doc(kHeader, x,
                 "[{\"type\": \"PowerTransformer\", \"method\": \"box-cox\", \"lambdas\": [1], \"mean\": [0], "
                 "\"scale\": null}]"));
      },
      "both be null or both arrays", "power mean without scale");
  throwsWith(
      [&] {
        load(doc(kHeader, x,
                 "[{\"type\": \"TargetEncoder\", \"categories\": [[1]], \"encodings\": [[[0.1, 0.2]]], "
                 "\"unknown\": [0.5]}]"));
      },
      "'steps[0].encodings[0][0]' has 2 values", "target encoding width");
  throwsWith(
      [&] {
        load(doc(kHeader, x, "[{\"type\": \"KMeans\", \"centers\": [[1]], \"center_norms\": [1, 2]}]",
                 "{\"task\": \"clustering\", \"methods\": [\"predict\"]}"));
      },
      "'steps[0].center_norms' has 2 values", "KMeans norms width");
  throwsWith(
      [&] {
        load(doc(kHeader, x, "[{\"type\": \"KMeans\", \"centers\": [[1], [2]], \"center_norms\": [1, 4]}]",
                 "{\"task\": \"clustering\", \"methods\": [\"predict\"]}",
                 ", \"sample\": {\"inputs\": [{\"x\": 1}], \"outputs\": {\"predict\": [-1]}}"));
      },
      "'sample.outputs.predict[0]' must be a cluster number from 0 to 1", "sample cluster out of range");
  throwsWith([&] { load(doc(kHeader, x, "[{\"type\": \"KMeans\", \"centers\": [[1]], \"center_norms\": [1]}]")); },
             "is for clustering but 'output.task' is regression", "KMeans under another task");
  throwsWith([&] { load(doc(kHeader, x, "[{\"type\": \"TruncatedSVD\", \"components\": [[1, 2]]}]")); },
             "'steps[0].components[0]' has 2 values", "components wider than the input");
  throwsWith([&] { load(doc(kHeader, x, "[{\"type\": \"TruncatedSVD\", \"components\": []}]")); },
             "'steps[0].components' must not be empty", "no components");
  throwsWith(
      [&] {
        load(doc(kHeader, x, "[{\"type\": \"PCA\", \"components\": [[1]], \"offset\": [1, 2], \"scale\": null}]"));
      },
      "'steps[0].offset' has 2 values", "PCA offset width");
  throwsWith([&] { load(doc(kHeader, x, "[{\"type\": \"Normalizer\", \"norm\": \"l3\"}]")); },
             "'steps[0].norm' must be 'l1', 'l2' or 'max'", "Normalizer norm");
  throwsWith([&] { load(doc(kHeader, x, "[{\"type\": \"Binarizer\", \"threshold\": null}]")); },
             "'steps[0].threshold' must be a finite number", "Binarizer threshold");
  throwsWith([&] { load(doc(kHeader, x, "[{\"type\": \"RFE\", \"support\": [1], \"allow_nan\": false}]")); },
             "steps[0].support[0]", "selector column out of range");
  throwsWith([&] { load(doc(kHeader, x, "[{\"type\": \"RFE\", \"support\": [], \"allow_nan\": false}]")); },
             "must keep at least one column", "selector keeps nothing");
  throwsWith(
      [&] {
        load(doc(kHeader, "[{\"name\": \"a\", \"type\": \"number\"}, {\"name\": \"b\", \"type\": \"number\"}]",
                 "[{\"type\": \"RFE\", \"support\": [1, 0], \"allow_nan\": false}]"));
      },
      "increasing order", "selector columns out of order");
  throwsWith([&] { load(doc(kHeader, x, "[{\"type\": \"RFE\", \"support\": [0]}]")); }, "missing 'steps[0].allow_nan'",
             "selector without allow_nan");
  throwsWith([&] { load(doc(kHeader, x, "[{\"type\": \"TSNE\"}]")); }, "step 0 (TSNE) is not supported",
             "unsupported step");
  throwsWith([&] { load(doc(kHeader, x, "[{\"type\": \"StandardScaler\", \"mean\": [0, 1], \"scale\": null}]")); },
             "'steps[0].mean' has 2 values but the step receives columns: 1", "parameter width");
  throwsWith([&] { load(doc(kHeader, x, "[{\"type\": \"StandardScaler\", \"scale\": null}]")); },
             "missing 'steps[0].mean'", "missing parameter");
  throwsWith([&] { load(doc(kHeader, x, "[{\"type\": \"LinearRegression\", \"coef\": [\"2\"], \"intercept\": 1}]")); },
             "'steps[0].coef[0]' must be a number", "string parameter");
  throwsWith(
      [&] {
        load(doc(kHeader, x,
                 "[{\"type\": \"LinearRegression\", \"coef\": [2], \"intercept\": 1}, {\"type\": \"StandardScaler\", "
                 "\"mean\": null, \"scale\": null}]"));
      },
      "step 1 (StandardScaler) comes after the final estimator (LinearRegression)", "step after estimator");
  throwsWith(
      [&] { load(doc(kHeader, x, "[{\"type\": \"LogisticRegression\", \"coef\": [[1]], \"intercept\": [0]}]")); },
      "step 0 (LogisticRegression) is for classification but 'output.task' is regression", "task mismatch");
  throwsWith([&] { load(doc(kHeader, x, "[{\"type\": \"StandardScaler\", \"mean\": null, \"scale\": null}]")); },
             "'output.task' is regression but the pipeline has no final estimator", "no estimator");
  throwsWith(
      [&] {
        load(doc(kHeader, x, "[{\"type\": \"LogisticRegression\", \"coef\": [[1], [2]], \"intercept\": [0, 0]}]",
                 "{\"task\": \"classification\", \"classes\": [0, 1], \"methods\": [\"predict\"]}"));
      },
      "'steps[0].coef' must be an array of 1 rows for 2 classes", "binary coef rows");
  // One class with one row of coefficients would load as a binary model and
  // write two probabilities into a row of one (found by fuzzing, 0.23).
  throwsWith(
      [&] {
        load(doc(kHeader, x, "[{\"type\": \"LogisticRegression\", \"coef\": [[1]], \"intercept\": [0]}]",
                 "{\"task\": \"classification\", \"classes\": [0], \"methods\": [\"predict\", \"predict_proba\"]}"));
      },
      "needs at least two classes", "a linear classifier with one class");
  throwsWith(
      [&] {
        load(doc(kHeader, x,
                 "[{\"type\": \"LogisticRegression\", \"coef\": [[1]], \"intercept\": [0], "
                 "\"proba\": \"probit\"}]",
                 "{\"task\": \"classification\", \"classes\": [0, 1], \"methods\": [\"predict\"]}"));
      },
      "'steps[0].proba' must be logistic, softmax or modified_huber", "bad proba kind");
  throwsWith(
      [&] {
        load(doc(kHeader, x,
                 "[{\"type\": \"PoissonRegressor\", \"coef\": [1], \"intercept\": 0, \"link\": \"logit\"}]"));
      },
      "'steps[0].link' must be identity or log (got 'logit')", "bad link");
  throwsWith(
      [&] {
        load(doc(kHeader, x, "[{\"type\": \"DummyClassifier\", \"proba\": [0.5, 0.5], \"predict\": 2}]",
                 "{\"task\": \"classification\", \"classes\": [0, 1], \"methods\": [\"predict\"]}"));
      },
      "steps[0].predict", "dummy predict out of range");
  throwsWith(
      [&] {
        load(doc(kHeader, x, "[{\"type\": \"DummyClassifier\", \"proba\": [1], \"predict\": 0}]",
                 "{\"task\": \"classification\", \"classes\": [0, 1], \"methods\": [\"predict\"]}"));
      },
      "steps[0].proba", "dummy proba length");
  throwsWith(
      [&] {
        load(doc(kHeader, x, "[{\"type\": \"SGDOneClassSVM\", \"coef\": [1]}]",
                 "{\"task\": \"anomaly_detection\", \"methods\": [\"predict\"]}"));
      },
      "offset", "one-class offset missing");
  throwsWith(
      [&] {
        load(doc(kHeader, x,
                 "[{\"type\": \"FixedThresholdClassifier\", \"estimator\": {\"steps\": [{\"type\": "
                 "\"LogisticRegression\", \"coef\": [[1]], \"intercept\": [0], \"proba\": \"logistic\"}]}, "
                 "\"response\": \"predict\", \"threshold\": 0.5, \"pos_label\": 1}]",
                 "{\"task\": \"classification\", \"classes\": [0, 1], \"methods\": [\"predict\"]}"));
      },
      "'steps[0].response' must be \"decision_function\" or \"predict_proba\"", "threshold response");
  throwsWith(
      [&] {
        load(doc(kHeader, x,
                 "[{\"type\": \"FixedThresholdClassifier\", \"estimator\": {\"steps\": [{\"type\": "
                 "\"LogisticRegression\", \"coef\": [[1]], \"intercept\": [0], \"proba\": \"logistic\"}]}, "
                 "\"response\": \"predict_proba\", \"threshold\": 0.5, \"pos_label\": 2}]",
                 "{\"task\": \"classification\", \"classes\": [0, 1], \"methods\": [\"predict\"]}"));
      },
      "steps[0].pos_label", "threshold pos_label");
  throwsWith(
      [&] {
        load(doc(kHeader, x,
                 "[{\"type\": \"FixedThresholdClassifier\", \"estimator\": {\"steps\": [{\"type\": "
                 "\"LogisticRegression\", \"coef\": [[1]], \"intercept\": [0], \"proba\": \"logistic\"}]}, "
                 "\"response\": \"predict_proba\", \"threshold\": null, \"pos_label\": 1}]",
                 "{\"task\": \"classification\", \"classes\": [0, 1], \"methods\": [\"predict\"]}"));
      },
      "'steps[0].threshold' must be a finite number", "threshold NaN");
  throwsWith(
      [&] {
        load(doc(kHeader, x,
                 "[{\"type\": \"CalibratedClassifierCV\", \"method\": \"temperature\", \"calibrated\": "
                 "[{\"steps\": [{\"type\": \"LogisticRegression\", \"coef\": [[1]], \"intercept\": [0], "
                 "\"proba\": \"logistic\"}], \"response\": \"predict_proba\", \"logit\": false, \"classes\": [0, 1], "
                 "\"beta\": 1.5, \"proba_logits\": \"logit\"}]}]",
                 "{\"task\": \"classification\", \"classes\": [0, 1], \"methods\": [\"predict\"]}"));
      },
      "'steps[0].calibrated[0].proba_logits' must be \"log\" or \"multinomial\"", "temperature logits");
  throwsWith(
      [&] {
        load(doc(kHeader, x, "[{\"type\": \"LinearSVC\", \"coef\": [[1]], \"intercept\": [0]}]",
                 "{\"task\": \"classification\", \"classes\": [0, 1], \"methods\": [\"predict_proba\"]}"));
      },
      "lists 'predict_proba', which this version of react-native-learnkit can't compute", "undeclared method");
  throwsWith([&] { load(doc(kHeader, x, lr, "{\"task\": \"regression\", \"methods\": [\"apply\"]}")); },
             "lists 'apply'", "method from a later milestone");
  throwsWith(
      [&] { load(doc(kHeader, x, lr, "{\"task\": \"classification\", \"classes\": [], \"methods\": [\"predict\"]}")); },
      "must list the classifier's classes", "no classes");
  {
    // A classifier fitted on one class (0.22), written as a DummyClassifier.
    const auto one = load(doc(kHeader, x, "[{\"type\": \"DummyClassifier\", \"proba\": [1], \"predict\": 0}]",
                              "{\"task\": \"classification\", \"classes\": [\"a\"], \"methods\": [\"predict\", "
                              "\"predict_proba\"]}"));
    check(one->classes.size() == 1 && runRows(*one, Method::Predict, {3.0}) == std::vector<double>{0},
          "one class predicts it");
    check(runRows(*one, Method::PredictProba, {3.0}) == std::vector<double>{1}, "one class: predict_proba is 1");
  }
  {
    // Boolean class labels (0.22): schema_version 5, never mixed with others.
    const std::string dummy = "[{\"type\": \"DummyClassifier\", \"proba\": [0.25, 0.75], \"predict\": 1}]";
    const auto flags = [&](const std::string& header, const std::string& classes) {
      return load(doc(header, x, dummy,
                      "{\"task\": \"classification\", \"classes\": " + classes + ", \"methods\": [\"predict\"]}"));
    };
    const std::string v5 = "\"format\": \"learnkit\", \"schema_version\": 5";
    const auto booleans = flags(v5, "[false, true]");
    check(booleans->classes[1].isBool && !booleans->classes[1].isNumber && booleans->classes[1].number == 1,
          "boolean labels");
    throwsWith([&] { flags(kHeader, "[false, true]"); }, "is a boolean, which needs schema_version 5",
               "boolean labels before schema 5");
    throwsWith([&] { flags(v5, "[false, 1]"); }, "mixes booleans with other labels", "booleans mixed with numbers");
  }
  throwsWith(
      [&] { load(doc(kHeader, x, lr, "{\"task\": \"regression\", \"classes\": [1, 2], \"methods\": [\"predict\"]}")); },
      "only allowed when output.task is classification", "classes on a regressor");
  throwsWith([&] { load(doc(kHeader, x, lr, "{\"task\": \"regression\", \"methods\": [\"fit\"]}")); },
             "unknown method 'fit'", "unknown method");
  throwsWith([&] { load(doc(kHeader, x, lr, "{\"task\": \"ranking\", \"methods\": [\"predict\"]}")); },
             "'output.task' must be one of", "unknown task");

  const std::string regression = "{\"task\": \"regression\", \"methods\": [\"predict\"]}";
  throwsWith(
      [&] {
        load(doc(kHeader, x, lr, regression,
                 ", \"sample\": {\"inputs\": [{\"x\": 1}], \"outputs\": {\"predict\": [1, 2]}}"));
      },
      "one entry per sample input", "sample length");
  throwsWith(
      [&] { load(doc(kHeader, x, lr, regression, ", \"sample\": {\"inputs\": [{\"y\": 1}], \"outputs\": {}}")); },
      "'sample.inputs[0]' has no 'x'", "sample row without a feature");
  throwsWith(
      [&] {
        load(doc(kHeader, x, lr, regression,
                 ", \"sample\": {\"inputs\": [{\"x\": 1}], \"outputs\": {\"decision_function\": [1]}}"));
      },
      "'sample.outputs.decision_function' is not one of 'output.methods'", "sample method not declared");
  throwsWith(
      [&] {
        load(doc(kHeader, x, "[{\"type\": \"LogisticRegression\", \"coef\": [[1]], \"intercept\": [0]}]",
                 "{\"task\": \"classification\", \"classes\": [\"a\", \"b\"], \"methods\": [\"predict\"]}",
                 ", \"sample\": {\"inputs\": [{\"x\": 1}], \"outputs\": {\"predict\": [\"c\"]}}"));
      },
      "'sample.outputs.predict[0]' is not one of 'output.classes'", "sample label not a class");
  throwsWith([&] { selfTest(*load(doc())); }, "has no parity sample", "selfTest without a sample");

  // "fit_dtype" (0.22): a step fitted on float32 data holds the model's
  // sample to float32's precision. 2 * 1 + 1 = 3; sklearn's float32 gave
  // 3 + 2e-6, outside float64's tolerance and inside float32's.
  const auto withDtype = [](const std::string& dtype, const std::string& expected) {
    return doc("\"format\": \"learnkit\", \"schema_version\": 5", "[{\"name\": \"x\", \"type\": \"number\"}]",
               "[{\"type\": \"LinearRegression\", \"coef\": [2], \"intercept\": 1, \"fit_dtype\": " + dtype + "}]",
               "{\"task\": \"regression\", \"methods\": [\"predict\"]}",
               ", \"sample\": {\"inputs\": [{\"x\": 1}], \"outputs\": {\"predict\": [" + expected + "]}}");
  };
  const auto f32 = load(withDtype("\"float32\"", "3.000002"));
  check(f32->float32 && selfTest(*f32).passed, "fit_dtype float32: float32's tolerance");
  const auto f64 = load(withDtype("\"float64\"", "3.000002"));
  check(!f64->float32 && !selfTest(*f64).passed, "fit_dtype float64: float64's tolerance");
  check(!selfTest(*load(withDtype("\"float32\"", "3.0001"))).passed, "fit_dtype float32: still a tolerance");
  // Nested: a step inside a ColumnTransformer counts too.
  const auto nested =
      load(doc("\"format\": \"learnkit\", \"schema_version\": 5", "[{\"name\": \"x\", \"type\": \"number\"}]",
               "[{\"type\": \"ColumnTransformer\", \"transformers\": [{\"name\": \"s\", \"columns\": [0], \"steps\": "
               "[{\"type\": \"StandardScaler\", \"mean\": [0], \"scale\": [1], \"fit_dtype\": \"float32\"}]}]}, "
               "{\"type\": \"LinearRegression\", \"coef\": [2], \"intercept\": 1}]",
               "{\"task\": \"regression\", \"methods\": [\"predict\"]}"));
  check(nested->float32, "fit_dtype float32 in a nested step");
  throwsWith([&] { load(withDtype("\"float16\"", "3")); }, "'steps[0].fit_dtype' must be \"float32\" or \"float64\"",
             "fit_dtype float16");
  throwsWith([&] { load(withDtype("true", "3")); }, "'steps[0].fit_dtype' must be", "fit_dtype not a string");
}

// ---------------------------------------------------------------------------
// Parity fixtures
// ---------------------------------------------------------------------------

// SHA-256 against FIPS 180-4's examples and hashlib at the block edges, and
// the loaders' expected-hash check; the file's metadata.
void testIntegrity() {
  check(sha256Hex("", 0) == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855", "sha256 of nothing");
  check(sha256Hex("abc", 3) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad", "sha256 abc");
  const std::string two = "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
  check(sha256Hex(two.data(), two.size()) == "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1",
        "sha256 of two blocks");
  const std::string million(1000000, 'a');
  check(sha256Hex(million.data(), million.size()) == "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0",
        "sha256 of a million a");
  const std::pair<size_t, const char*> edges[] = {
      {55, "463eb28e72f82e0a96c0a4cc53690c571281131f672aa229e0d45ae59b598b59"},
      {56, "da2ae4d6b36748f2a318f23e7ab1dfdf45acdc9d049bd80e59de82a60895f562"},
      {63, "29af2686fd53374a36b0846694cc342177e428d1647515f078784d69cdb9e488"},
      {64, "fdeab9acf3710362bd2658cdc9a29e8f9c757fcf9811603a8c447cd1d9151108"},
      {65, "4bfd2c8b6f1eec7a2afeb48b934ee4b2694182027e6d0fc075074f2fabb31781"},
      {119, "da18797ed7c3a777f0847f429724a2d8cd5138e6ed2895c3fa1a6d39d18f7ec6"},
      {120, "f52b23db1fbb6ded89ef42a23ce0c8922c45f25c50b568a93bf1c075420bbb7c"},
      {128, "471fb943aa23c511f6f72f8d1652d9c880cfa392ad80503120547703e56a2be5"}};
  for (const auto& [n, hex] : edges) {
    std::string bytes(n, '\0');
    for (size_t i = 0; i < n; ++i) bytes[i] = static_cast<char>(i);
    check(sha256Hex(bytes.data(), n) == hex, "sha256 of " + std::to_string(n) + " bytes");
  }

  const std::string text = doc();
  const std::string hash = sha256Hex(text.data(), text.size());
  std::string upper = hash;
  for (char& c : upper) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
  check(loadModel(text.data(), text.size(), hash) != nullptr && loadModel(text.data(), text.size(), upper) != nullptr,
        "a file with the expected SHA-256 loads (either case)");
  const std::string changed = doc(kHeader, "[{\"name\": \"x\", \"type\": \"number\"}]",
                                  "[{\"type\": \"LinearRegression\", \"coef\": [3], \"intercept\": 1}]");
  throwsWith([&] { loadModel(changed.data(), changed.size(), hash); }, "isn't the file the app expects",
             "a changed file is refused");
  throwsWith([&] { loadModel(text.data(), text.size(), "abc"); }, "must be 64 hex digits", "a malformed hash");
  const std::string path = (std::filesystem::temp_directory_path() / "learnkit_integrity.lk.json").string();
  {
    std::ofstream out(path, std::ios::binary);
    out << text;
  }
  check(loadModelFile(path, hash) != nullptr, "loadModelFile checks the hash");
  throwsWith([&] { loadModelFile(path, std::string(64, '0')); }, "model file '" + path + "': the file's SHA-256 is",
             "loadModelFile names the file");

  // Error codes: what an app branches on, whatever the message says.
  const ErrorPhase L = ErrorPhase::Load, C = ErrorPhase::Call;
  throwsCode([&] { loadModel(changed.data(), changed.size(), hash); }, L, "hash_mismatch", "code: a changed file");
  throwsCode([&] { loadModelFile(path, std::string(64, '0')); }, L, "hash_mismatch", "code: kept with the path added");
  throwsCode([&] { loadModel(text.data(), text.size(), "abc"); }, L, "bad_input", "code: a malformed hash");
  throwsCode([&] { loadModelFile(path + ".missing"); }, L, "io", "code: a file that isn't there");
  throwsCode([&] { load("{\"format\": "); }, L, "bad_file", "code: cut-short JSON");
  throwsCode(
      [&] { load(doc(kHeader, "[{\"name\": \"x\", \"type\": \"number\"}]", "[{\"type\": \"LinearRegression\"}]")); }, L,
      "bad_file", "code: a missing field");
  throwsCode([&] { load(doc(kHeader, "[{\"name\": \"x\", \"type\": \"number\"}]", "[{\"type\": \"FutureStep\"}]")); },
             L, "unsupported", "code: a step this runtime doesn't know");
  throwsCode([&] { load(doc("\"format\": \"learnkit\", \"schema_version\": 99")); }, L, "unsupported",
             "code: a newer schema_version");
  throwsCode([&] { load(doc(kHeader, "[{\"name\": \"x\", \"type\": \"image\"}]")); }, L, "unsupported",
             "code: a feature type this runtime doesn't know");
  {
    auto m = load(text);
    throwsCode([&] { keepIterations(*m, 0, 1); }, L, "bad_input", "code: iterationRange on a model without rounds");
  }
  check(std::string(errorCode(std::bad_alloc(), C)) == "internal" &&
            std::string(errorCode(std::runtime_error("x"), C)) == "bad_input",
        "codes: anything else during a call is its input; out of memory is internal");
  std::filesystem::remove(path);

  // metadata: kept as JSON, numbers exact, strings escaped.
  auto withMetadata =
      load(doc(kHeader, "[{\"name\": \"x\", \"type\": \"number\"}]",
               "[{\"type\": \"LinearRegression\", \"coef\": [2], \"intercept\": 1}]",
               "{\"task\": \"regression\", \"methods\": [\"predict\"]}",
               ", \"metadata\": {\"version\": \"2026.12\", \"auc\": 0.1, \"n\": [1, null, 3], \"ok\": true, "
               "\"note\": \"a \\\"b\\\"\\n\\u00e9\", \"nested\": {}}"));
  check(withMetadata->metadata ==
            "{\"version\":\"2026.12\",\"auc\":0.10000000000000001,\"n\":[1,null,3],\"ok\":true,"
            "\"note\":\"a \\\"b\\\"\\u000a\xc3\xa9\",\"nested\":{}}",
        "metadata as JSON (got " + withMetadata->metadata + ")");
  check(load(doc())->metadata.empty(), "no metadata");
  throwsWith(
      [&] {
        load(doc(kHeader, "[{\"name\": \"x\", \"type\": \"number\"}]",
                 "[{\"type\": \"LinearRegression\", \"coef\": [2], \"intercept\": 1}]",
                 "{\"task\": \"regression\", \"methods\": [\"predict\"]}", ", \"metadata\": [1]"));
      },
      "'metadata' must be an object", "metadata must be an object");
}

void testInspect() {
  std::printf("inspect\n");
  const auto has = [](const ModelInfo& info, const std::string& needle) {
    for (const auto& p : info.problems) {
      if (p.find(needle) != std::string::npos) return true;
    }
    return false;
  };
  const auto inspect = [](const std::string& text) { return inspectModel(text.data(), text.size()); };

  const ModelInfo plain = inspect(doc());
  check(plain.supported() && plain.steps == std::vector<std::string>{"LinearRegression"} &&
            plain.task == "regression" && plain.numFeatures == 1 && !plain.hasSample && plain.metadata.empty() &&
            plain.schemaVersion == 1,
        "inspect a plain file");
  const ModelInfo marked = inspect("\xEF\xBB\xBF" + doc());
  check(marked.supported() && marked.steps == plain.steps && load("\xEF\xBB\xBF" + doc()) != nullptr,
        "inspect skips a UTF-8 byte order mark, as the loader does");
  const ModelInfo meta =
      inspect(doc(kHeader, "[{\"name\": \"x\", \"type\": \"number\"}]",
                  "[{\"type\": \"LinearRegression\", \"coef\": [2], \"intercept\": 1}]",
                  "{\"task\": \"regression\", \"methods\": [\"predict\"]}", ", \"metadata\": {\"v\": \"\\u00e9\"}"));
  check(meta.supported() && meta.metadata == "{\"v\":\"\xc3\xa9\"}", "inspect reads metadata");

  // A step this runtime lacks, nested in an ensemble, and one at the top.
  const ModelInfo future = inspect(doc(
      kHeader, "[{\"name\": \"x\", \"type\": \"number\"}]",
      "[{\"type\": \"FutureTransformer\", \"quantiles\": [[0, 1]]}, {\"type\": \"VotingRegressor\", \"estimators\": "
      "[{\"name\": \"a\", \"steps\": [{\"type\": \"SpectralBiclustering\", \"fit_X\": [[1]]}]}]}]"));
  check(!future.supported() && future.steps == std::vector<std::string>{"FutureTransformer", "VotingRegressor"} &&
            future.unsupportedSteps == std::vector<std::string>{"FutureTransformer", "SpectralBiclustering"} &&
            has(future, "this runtime can't run FutureTransformer, SpectralBiclustering; upgrade"),
        "inspect names unsupported steps, nested ones too");
  check(has(inspect(doc("\"format\": \"learnkit\", \"schema_version\": 99")),
            "schema_version 99 but this runtime reads up to"),
        "inspect: a newer schema");
  check(has(inspect(doc(kHeader, "[{\"name\": \"x\", \"type\": \"number\"}]",
                        "[{\"type\": \"LinearRegression\", \"coef\": [2], \"intercept\": 1}]",
                        "{\"task\": \"ranking\", \"methods\": [\"predict\", \"predict_log_proba\"]}")),
            "method 'predict_log_proba' isn't one this runtime knows"),
        "inspect: an unknown method");
  check(has(inspect("{\"format\": \"other\"}"), "not a learnkit model file"), "inspect: another format");
  const std::string text = doc();
  for (size_t cut : {size_t(0), size_t(1), text.size() / 2, text.size() - 1}) {
    check(has(inspect(text.substr(0, cut)), "not a valid JSON object"),
          "inspect: cut at " + std::to_string(cut) + " bytes");
  }
  check(has(inspect(text + "x"), "not a valid JSON object"), "inspect: text after the object");
  check(has(inspect(std::string(1000, '[')), "not a valid JSON object"), "inspect: deep nesting");
  check(has(inspect(std::string("{\"steps\": [{\"type\": \"a\\q\"}]}")), "bad escape"), "inspect: a bad escape");
  throwsWith([] { inspectModelFile("/no/such/model.lk.json"); }, "cannot open model file '/no/such/model.lk.json'",
             "inspectModelFile: a missing file");
}

namespace {

// Binary model files (.lkb, 0.19): "LKB1", the header's length, the JSON
// header, zeros to a multiple of 8, the buffer its raw arrays point into.
std::string binaryFile(const std::string& header, const std::string& buffer, const char* magic = "LKB1") {
  std::string out(magic, 4);
  const uint32_t n = static_cast<uint32_t>(header.size());
  for (int k = 0; k < 4; ++k) out.push_back(static_cast<char>((n >> (8 * k)) & 0xff));
  out += header;
  while (out.size() % 8) out.push_back('\0');
  return out + buffer;
}

template <typename T>
std::string bytesOf(std::initializer_list<T> values) {
  std::string out;
  for (T v : values) {
    unsigned char b[sizeof(T)];
    std::memcpy(b, &v, sizeof(T));  // the tests run on little-endian hosts
    out.append(reinterpret_cast<char*>(b), sizeof(T));
  }
  return out;
}

}  // namespace

void testBinaryFiles() {
  std::printf("binary model files\n");
  const std::string features = "[{\"name\": \"a\", \"type\": \"number\"}, {\"name\": \"b\", \"type\": \"number\"}]";
  auto linear = [&](const std::string& coef, const std::string& buffer) {
    return binaryFile(
        doc(kHeader, features, "[{\"type\": \"LinearRegression\", \"coef\": " + coef + ", \"intercept\": 1}]"), buffer);
  };
  auto loadBytes = [](const std::string& b) { return loadModel(b.data(), b.size()); };
  const std::string f64 = bytesOf<double>({2, 3});
  // Each element type gives the same numbers; schema_version 1 doesn't stop
  // a binary file's arrays from unpacking.
  for (const auto& [kind, buffer] : std::vector<std::pair<std::string, std::string>>{{"f64", f64},
                                                                                     {"f32", bytesOf<float>({2, 3})},
                                                                                     {"i32", bytesOf<int32_t>({2, 3})},
                                                                                     {"i16", bytesOf<int16_t>({2, 3})},
                                                                                     {"i8", bytesOf<int8_t>({2, 3})}}) {
    auto m = loadBytes(linear("{\"raw\": \"" + kind + "\", \"shape\": [2], \"offset\": 0}", buffer));
    check(sameValues(runRows(*m, Method::Predict, {1, 1}), {6}), "a binary file's " + kind + " array");
  }
  // Two arrays, the second at an offset; negative int8s. (Matrices: the
  // binary fixtures.)
  auto two = loadBytes(
      binaryFile(doc(kHeader, features,
                     "[{\"type\": \"StandardScaler\", \"mean\": {\"raw\": \"i8\", \"shape\": [2], \"offset\": 0}, "
                     "\"scale\": {\"raw\": \"f64\", \"shape\": [2], \"offset\": 8}}]",
                     "{\"task\": \"transform\", \"methods\": [\"transform\"]}"),
                 bytesOf<int8_t>({-1, 2}) + std::string(6, '\0') + bytesOf<double>({2, 4})));
  check(sameValues(runRows(*two, Method::Transform, {1, 1}), {1, -0.25}), "a binary file's arrays at their offsets");
  const std::string text =
      doc(kHeader, features, "[{\"type\": \"LinearRegression\", \"coef\": [2, 3], \"intercept\": 1}]");
  const std::string withHeader = binaryFile(text, "");
  check(sameValues(runRows(*loadBytes(withHeader), Method::Predict, {1, 1}), {6}), "a binary file with no buffer");
  const ModelInfo info = inspectModel(withHeader.data(), withHeader.size());
  check(info.supported() && info.task == "regression" && info.bytes == withHeader.size(),
        "inspectModel reads a binary file's header");

  throwsWith([&] { loadBytes(binaryFile(text, "", "LKB2")); },
             "binary model file version '2' isn't one this runtime reads", "a later binary version");
  throwsWith([&] { loadBytes(std::string("LKB1\x01\x00", 6)); }, "shorter than its 8-byte start", "a cut-off start");
  throwsWith([&] { loadBytes(std::string("LKB1\xff\x00\x00\x00{}", 10)); }, "header is 255 bytes, but only 2 follow",
             "a header longer than the file");
  throwsWith([&] { loadBytes(std::string("LKB1\x02\x00\x00\x00{}", 10)); }, "ends inside the padding",
             "a file cut inside the padding");
  throwsWith([&] { loadBytes(binaryFile("[1]", "")); }, "header must be a JSON object",
             "a header that isn't an object");
  throwsWith([&] { loadBytes(linear("{\"raw\": \"f64\", \"shape\": [3], \"offset\": 0}", f64)); },
             "asks for more values than the buffer holds from offset 0 (2 f64)", "a shape past the buffer");
  throwsWith([&] { loadBytes(linear("{\"raw\": \"f64\", \"shape\": [1], \"offset\": 16}", f64)); },
             "asks for more values than the buffer holds from offset 16", "an array at the buffer's end");
  // Arrays may not share the buffer's bytes: a small file could otherwise
  // unpack to any size.
  throwsWith(
      [&] {
        loadBytes(binaryFile(
            doc(kHeader, features,
                "[{\"type\": \"StandardScaler\", \"mean\": {\"raw\": \"f64\", \"shape\": [2], \"offset\": 0}, "
                "\"scale\": {\"raw\": \"f64\", \"shape\": [2], \"offset\": 0}}]",
                "{\"task\": \"transform\", \"methods\": [\"transform\"]}"),
            f64));
      },
      "ask for more bytes than the buffer holds (16): each array has bytes of its own",
      "two arrays over the same bytes");
  throwsWith([&] { loadBytes(linear("{\"raw\": \"f64\", \"shape\": [1], \"offset\": 24}", f64)); },
             "offset' must be a whole number from 0 to 16", "an offset past the buffer");
  throwsWith([&] { loadBytes(linear("{\"raw\": \"f64\", \"shape\": [1], \"offset\": 4}", f64)); },
             "must be a multiple of 8 (the size of f64)", "a misaligned offset");
  throwsWith([&] { loadBytes(linear("{\"raw\": \"u64\", \"shape\": [2], \"offset\": 0}", f64)); },
             "raw' must be 'f64', 'f32', 'i32', 'i16' or 'i8' (got 'u64')", "an unknown element type");
  throwsWith([&] { loadBytes(linear("{\"raw\": \"f64\", \"shape\": [2], \"offset\": 0, \"base64\": \"\"}", f64)); },
             "has only 'raw', 'shape' and 'offset' (found 'base64')", "an extra field");
  throwsWith([&] { loadBytes(linear("{\"raw\": \"f64\", \"shape\": [2, 2, 2], \"offset\": 0}", f64)); },
             "must be [length] or [rows, columns]", "a 3-D shape");
  const std::string inJson = doc("\"format\": \"learnkit\", \"schema_version\": 2", features,
                                 "[{\"type\": \"LinearRegression\", \"coef\": {\"raw\": \"f64\", \"shape\": [2], "
                                 "\"offset\": 0}, \"intercept\": 1}]");
  throwsWith([&] { loadBytes(inJson); }, "is a binary array ('raw'), which only a binary model file (.lkb) can hold",
             "a raw array in a JSON file");
}

void testPacked() {
  std::printf("packed\n");
  const auto bytes = [](const std::string& b64) {
    const std::vector<unsigned char> v = decodeBase64(b64);
    return std::string(v.begin(), v.end());
  };
  check(bytes("") == "" && bytes("Zg==") == "f" && bytes("Zm8=") == "fo" && bytes("Zm9v") == "foo" &&
            bytes("Zm9vYmFy") == "foobar",
        "base64 decodes RFC 4648's examples");
  for (const char* bad : {"Zg=", "Zm9v!A==", "Z===", "====", "Zg==Zg=="}) {
    bool threw = false;
    try {
      decodeBase64(bad);
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    check(threw, std::string("base64 refuses '") + bad + "'");
  }

  const std::string v2 = "\"format\": \"learnkit\", \"schema_version\": 2";
  const std::string x3 =
      "[{\"name\": \"a\", \"type\": \"number\"}, {\"name\": \"b\", \"type\": \"number\"}, {\"name\": \"c\", \"type\": "
      "\"number\"}]";
  const auto linear = [&](const std::string& coef, const std::string& header) {
    return load(doc(header, x3, "[{\"type\": \"LinearRegression\", \"coef\": " + coef + ", \"intercept\": 1}]"));
  };
  const std::vector<double> X = {1, 2, 3, -4, 0.5, 8};
  const auto plain = linear("[2.5, -1, 0.1]", kHeader);
  const auto f64 =
      linear("{\"packed\": \"f64\", \"shape\": [3], \"base64\": \"AAAAAAAABEAAAAAAAADwv5qZmZmZmbk/\"}", v2);
  check(sameBits(runRows(*f64, Method::Predict, X), runRows(*plain, Method::Predict, X)),
        "a packed f64 list gives the plain list's bits");
  const auto f32 = linear("{\"packed\": \"f32\", \"shape\": [3], \"base64\": \"AAAgQAAAgL/NzMw9\"}", v2);
  const auto f32plain = linear("[2.5, -1, 0.10000000149011612]", kHeader);
  check(sameBits(runRows(*f32, Method::Predict, X), runRows(*f32plain, Method::Predict, X)),
        "a packed f32 list is the float32 values, widened");
  const auto i32 = linear("{\"packed\": \"i32\", \"shape\": [3], \"base64\": \"AgAAAP////8HAAAA\"}", v2);
  const auto i32plain = linear("[2, -1, 7]", kHeader);
  check(sameBits(runRows(*i32, Method::Predict, X), runRows(*i32plain, Method::Predict, X)), "a packed i32 list");

  const std::string x2 = "[{\"name\": \"a\", \"type\": \"number\"}, {\"name\": \"b\", \"type\": \"number\"}]";
  const std::string classes =
      "{\"task\": \"classification\", \"methods\": [\"predict\", \"decision_function\"], \"classes\": [\"p\", \"q\", "
      "\"r\"]}";
  const auto logistic = [&](const std::string& coef, const std::string& header) {
    return load(doc(header, x2,
                    "[{\"type\": \"LogisticRegression\", \"coef\": " + coef + ", \"intercept\": [0, 1, -1]}]",
                    classes));
  };
  const auto matrixPlain = logistic("[[1, 2], [3, 4], [5, 6]]", kHeader);
  const auto matrixPacked = logistic(
      "{\"packed\": \"f64\", \"shape\": [3, 2], \"base64\": "
      "\"AAAAAAAA8D8AAAAAAAAAQAAAAAAAAAhAAAAAAAAAEEAAAAAAAAAUQAAAAAAAABhA\"}",
      v2);
  const std::vector<double> X2 = {1, -1, 0.5, 2};
  check(sameBits(runRows(*matrixPacked, Method::DecisionFunction, X2),
                 runRows(*matrixPlain, Method::DecisionFunction, X2)),
        "a packed matrix gives the plain rows");

  {
    const std::string text =
        doc(v2, x3,
            "[{\"type\": \"LinearRegression\", \"coef\": {\"packed\": \"f64\", \"shape\": [3], \"base64\": "
            "\"AAAAAAAABEAAAAAAAADwv5qZmZmZmbk/\"}, \"intercept\": 1}]");
    const ModelInfo info = inspectModel(text.data(), text.size());
    check(info.supported() && info.schemaVersion == 2, "inspectModel reads a packed file");
  }

  const std::string good = "\"shape\": [3], \"base64\": \"AAAAAAAABEAAAAAAAADwv5qZmZmZmbk/\"";
  throwsWith([&] { linear("{\"packed\": \"f16\", " + good + "}", v2); },
             "'steps[0].coef.packed' must be 'f64', 'f32' or 'i32'", "an unknown element type");
  throwsWith([&] { linear("{\"packed\": \"f64\", \"shape\": [3], \"base64\": \"AAAA!AAA\"}", v2); },
             "'steps[0].coef.base64' is not base64", "data that isn't base64");
  throwsWith([&] { linear("{\"packed\": \"f64\", \"shape\": [3], \"base64\": \"AAAAAAAA\"}", v2); },
             "holds 6 bytes, not a whole number of f64 values", "a partial value");
  throwsWith(
      [&] { linear("{\"packed\": \"f64\", \"shape\": [4], \"base64\": \"AAAAAAAABEAAAAAAAADwv5qZmZmZmbk/\"}", v2); },
      "'steps[0].coef.shape[0]' must be a whole number from 1 to 3", "a shape longer than the data");
  throwsWith(
      [&] { linear("{\"packed\": \"f64\", \"shape\": [1, 2], \"base64\": \"AAAAAAAABEAAAAAAAADwv5qZmZmZmbk/\"}", v2); },
      "'steps[0].coef' has 3 values but its shape asks for 1 x 2", "a shape that doesn't multiply out");
  throwsWith([&] { linear("{\"packed\": \"f64\", \"shape\": [0], \"base64\": \"\"}", v2); },
             "'steps[0].coef.shape[0]' must be a whole number from 1 to 1", "an empty shape");
  throwsWith(
      [&] {
        linear("{\"packed\": \"f64\", \"shape\": [1, 1, 3], \"base64\": \"AAAAAAAABEAAAAAAAADwv5qZmZmZmbk/\"}", v2);
      },
      "'steps[0].coef.shape' must be [length] or [rows, columns]", "three dimensions");
  throwsWith([&] { linear("{\"packed\": \"f64\", " + good + ", \"dtype\": 1}", v2); },
             "only 'packed', 'shape' and 'base64' (found 'dtype')", "an extra field");
  throwsWith([&] { linear("{\"packed\": \"f64\", " + good + "}", kHeader); }, "steps[0].coef",
             "a packed array in a schema_version 1 file is not decoded");
  // A huge first dimension with nothing behind it must not allocate.
  throwsWith([&] { logistic("{\"packed\": \"f64\", \"shape\": [1000000000, 0], \"base64\": \"\"}", v2); },
             "must be a whole number from 1 to 1", "rows without data");
}

void testFiles(const std::string& dir) {
  std::printf("files\n");
  check(modelFilePath("/data/user/0/app/cache/m.lk.json") == "/data/user/0/app/cache/m.lk.json", "a plain path");
  check(modelFilePath("file:///var/mobile/Documents/m.lk.json") == "/var/mobile/Documents/m.lk.json", "a file URI");
  check(modelFilePath("FILE://localhost/tmp/a%20b%2Bc.lk.json") == "/tmp/a b+c.lk.json",
        "a file URI with localhost and percent escapes");
  check(modelFilePath("relative/m.lk.json") == "relative/m.lk.json", "a relative path");
  throwsWith([] { modelFilePath("content://com.android.providers/document/12"); },
             "'content://com.android.providers/document/12' is a content: URI, not a file path; copy or download it",
             "a content URI");
  throwsWith([] { modelFilePath("https://example.com/m.lk.json"); }, "is a https: URI, not a file path", "an http URI");
  throwsWith([] { modelFilePath("file:relative"); }, "not a file URI with an absolute path", "file: without //");
  throwsWith([] { modelFilePath("file:///tmp/a%2"); }, "invalid percent escape", "a cut-off escape");
  throwsWith([] { modelFilePath("file:///tmp/a%zz"); }, "invalid percent escape", "a bad escape");
  throwsWith([] { modelFilePath("file:///tmp/a%00b"); }, "contains %00", "an escaped NUL");
  throwsWith([] { modelFilePath(""); }, "model file path is empty", "an empty path");

  auto m = loadModelFile(dir + "/regression_minimal.lk.json");
  check(m->task == Task::Regression, "loadModelFile reads a file");
  const std::string absolute = std::filesystem::absolute(dir).string();
  check(loadModelFile("file://" + absolute + "/regression_minimal.lk.json")->task == Task::Regression,
        "loadModelFile reads a file URI");
  throwsWith([&] { loadModelFile(dir + "/no-such-model.lk.json"); },
             "cannot open model file '" + dir + "/no-such-model.lk.json': No such file or directory", "a missing file");
  throwsWith([&] { loadModelFile(dir); }, "model file '" + dir + "'", "a directory");
}

}  // namespace lktest

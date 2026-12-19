// Tests for the C++ core: the JSON parser, the model file loader, the steps
// and the parity fixtures.
//
//   ./learnkit_test test/format test/fixtures   # everything
//   ./learnkit_test --fixtures <dir>            # only the fixtures in <dir>
//   ./learnkit_test --load <file.lk.json>...    # only load the files
//
// Each fixture in test/fixtures (written by scripts/generate_fixtures.py)
// embeds the outputs scikit-learn gave for its sample rows; the runtime must
// reproduce them (selfTest) and give bit-identical results whether rows are
// run one at a time or as a batch.
#include <dirent.h>

#include <algorithm>
#include <cctype>
#include <cfloat>
#include <clocale>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "Inference.h"
#include "Inspect.h"
#include "JsonValue.h"
#include "Model.h"
#include "Packed.h"
#include "Sha256.h"
#include "Text.h"

using namespace learnkit;

namespace {

int failures = 0;
int checks = 0;

void check(bool cond, const std::string& msg) {
  ++checks;
  if (!cond) {
    ++failures;
    std::printf("  FAIL: %s\n", msg.c_str());
  }
}

std::string readFile(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("cannot read " + path);
  std::stringstream ss;
  ss << in.rdbuf();
  return ss.str();
}

std::shared_ptr<Model> load(const std::string& text) {
  return loadModel(text.data(), text.size());
}

// Expects `fn` to throw a std::runtime_error whose message contains `needle`.
void throwsWith(const std::function<void()>& fn, const std::string& needle, const std::string& name) {
  try {
    fn();
  } catch (const std::runtime_error& e) {
    const std::string msg = e.what();
    check(msg.find(needle) != std::string::npos, name + ": message '" + msg + "' lacks '" + needle + "'");
    return;
  }
  check(false, name + ": did not throw");
}

// A valid document with one part swapped out, for the error tests.
std::string doc(const std::string& header = "\"format\": \"learnkit\", \"schema_version\": 1",
                const std::string& features = "[{\"name\": \"x\", \"type\": \"number\"}]",
                const std::string& steps = "[{\"type\": \"LinearRegression\", \"coef\": [2], \"intercept\": 1}]",
                const std::string& output = "{\"task\": \"regression\", \"methods\": [\"predict\"]}",
                const std::string& extra = "") {
  return "{" + header +
         ", \"exporter_version\": \"0.0.1\", \"sklearn_version\": \"1.10.0\", \"input\": {\"features\": " + features +
         "}, \"steps\": " + steps + ", \"output\": " + output + extra + "}";
}

const std::string kHeader = "\"format\": \"learnkit\", \"schema_version\": 1";

// A model of one or more steps over features x0..x{n-1}.
std::shared_ptr<Model> pipeline(size_t numFeatures, const std::string& steps, const std::string& output) {
  std::string features = "[";
  for (size_t i = 0; i < numFeatures; ++i) {
    features += std::string(i ? ", " : "") + "{\"name\": \"x" + std::to_string(i) + "\", \"type\": \"number\"}";
  }
  return load(doc(kHeader, features + "]", steps, output));
}

std::vector<double> runRows(const Model& m, Method method, const std::vector<double>& X) {
  const size_t rows = X.size() / inputWidth(m, method);
  std::vector<double> out(rows * outputWidth(m, method));
  run(m, method, X.data(), rows, out.data());
  return out;
}

bool sameBits(const std::vector<double>& a, const std::vector<double>& b) {
  return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(double)) == 0);
}

bool sameValues(const std::vector<double>& a, const std::vector<double>& b) {
  if (a.size() != b.size()) return false;
  for (size_t i = 0; i < a.size(); ++i) {
    if (!(a[i] == b[i] || (std::isnan(a[i]) && std::isnan(b[i])))) return false;
  }
  return true;
}

const double nan = std::nan("");

bool same(const std::vector<std::string>& a, const std::vector<std::string>& b) {
  return a == b;
}
const std::string kTransform = "{\"task\": \"transform\", \"methods\": [\"transform\"]}";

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

// A tree in the file's form: x0 <= 0.5 goes to leaf 1, else leaf 2; NaN goes
// where `missingLeft` says. `values` holds the three nodes' values.
std::string stump(const std::string& values, int missingLeft = 0, const std::string& threshold = "0.5") {
  return "{\"children_left\": [1, -1, -1], \"children_right\": [2, -1, -1], \"feature\": [0, -2, -2], "
         "\"threshold\": [" +
         threshold + ", -2, -2], \"missing_go_to_left\": [" + std::to_string(missingLeft) + ", 0, 0], \"value\": [" +
         values + "]}";
}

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

// A model over features given as {"name", "type"} pairs.
std::shared_ptr<Model> withFeatures(const std::vector<std::pair<std::string, std::string>>& features,
                                    const std::string& steps, const std::string& output) {
  std::string f = "[";
  for (size_t i = 0; i < features.size(); ++i) {
    f += std::string(i ? ", " : "") + "{\"name\": \"" + features[i].first + "\", \"type\": \"" + features[i].second +
         "\"}";
  }
  return load(doc(kHeader, f + "]", steps, output));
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

// v0.14's steps: the fields each constructor checks, and the values each
// refuses at run time.
void testMultiOutputClassifier() {
  std::printf("multi-output classifiers\n");
  const std::string v3 = "\"format\": \"learnkit\", \"schema_version\": 3";
  const std::string features = "[{\"name\": \"x0\", \"type\": \"number\"}]";
  auto lr = [](const char* coef) {
    return std::string("{\"type\": \"LogisticRegression\", \"coef\": [[") + coef +
           "]], \"intercept\": [0], \"proba\": \"logistic\"}";
  };
  const std::string lr3 =
      "{\"type\": \"LogisticRegression\", \"coef\": [[1], [0], [-1]], \"intercept\": [0, 0, 0], \"proba\": "
      "\"softmax\"}";
  const std::string steps = "[{\"type\": \"MultiOutputClassifier\", \"estimators\": [{\"name\": \"0\", \"steps\": [" +
                            lr("1") + "]}, {\"name\": \"1\", \"steps\": [" + lr3 + "]}]}]";
  const std::string output =
      "{\"task\": \"classification\", \"classes\": [[\"no\", \"yes\"], [1, 2, 3]], \"methods\": [\"predict\", "
      "\"predict_proba\"]}";
  {
    auto m = load(doc(v3, features, steps, output));
    check(m->outputClasses.size() == 2 && m->classes.empty() && m->targets == 2, "per-output classes");
    const auto p = runRows(*m, Method::Predict, {2.0});
    check(p.size() == 2 && p[0] == 1 && p[1] == 0, "predict: a class index per output");
    const auto q = runRows(*m, Method::PredictProba, {2.0});
    check(q.size() == 5 && std::fabs(q[0] + q[1] - 1) < 1e-15 && std::fabs(q[2] + q[3] + q[4] - 1) < 1e-15,
          "predict_proba: each output's probabilities side by side");
  }
  throwsWith([&] { load(doc(kHeader, features, steps, output)); }, "needs schema_version 3",
             "per-output classes in an older file");
  throwsWith(
      [&] {
        load(doc(v3, features, steps,
                 "{\"task\": \"classification\", \"classes\": [[\"no\", \"yes\"], []], \"methods\": [\"predict\"]}"));
      },
      "'output.classes[1]' must list the output's classes", "an output without classes");
  throwsWith(
      [&] {
        load(doc(
            v3, features, steps,
            "{\"task\": \"classification\", \"classes\": [[\"no\", \"yes\"], [1, 2]], \"methods\": [\"predict\"]}"));
      },
      "'steps[0].estimators[1].steps[0].coef' must be an array of 1 rows for 2 classes",
      "a member with another number of classes");
  throwsWith(
      [&] {
        load(doc(v3, features, steps,
                 "{\"task\": \"classification\", \"classes\": [[0, 1], [1, 2, 3], [0, 1]], \"methods\": "
                 "[\"predict\"]}"));
      },
      "'steps[0].estimators' must have one estimator per output (3)", "estimators per output");
  throwsWith(
      [&] {
        load(doc(v3, features, steps,
                 "{\"task\": \"classification\", \"classes\": [\"no\", \"yes\"], \"methods\": [\"predict\"]}"));
      },
      "needs 'output.classes' to list classes per output", "MultiOutputClassifier with one list of classes");
  throwsWith(
      [&] {
        load(doc(v3, features, "[" + lr("1") + "]",
                 "{\"task\": \"classification\", \"classes\": [[0, 1], [0, 1]], \"methods\": [\"predict\"]}"));
      },
      "which only a final MultiOutputClassifier, ClassifierChain", "a single-output model");
  // The sample: a label per output, each one of that output's classes.
  auto sample = [](const char* predict) {
    return std::string(", \"sample\": {\"inputs\": [{\"x0\": 2}], \"outputs\": {\"predict\": [") + predict + "]}}";
  };
  check(selfTest(*load(doc(v3, features, steps, output, sample("[\"yes\", 1]")))).passed,
        "selfTest of labels per output");
  throwsWith([&] { load(doc(v3, features, steps, output, sample("[\"yes\", \"no\"]"))); },
             "'sample.outputs.predict[0][1]' is not one of 'output.classes[1]'", "a sample label from another output");
  throwsWith([&] { load(doc(v3, features, steps, output, sample("\"yes\""))); },
             "must hold a label for each of the 2 outputs", "a sample with one label");
}

void testChains() {
  std::printf("chains\n");
  const std::string v3 = "\"format\": \"learnkit\", \"schema_version\": 3";
  const std::string features = "[{\"name\": \"x0\", \"type\": \"number\"}]";
  // Member 0 (output 1) reads x0; member 1 (output 0) reads x0 and member 0's label.
  const std::string m0 =
      "{\"name\": \"0\", \"steps\": [{\"type\": \"LogisticRegression\", \"coef\": [[1]], \"intercept\": [0], "
      "\"proba\": \"logistic\"}]}";
  const std::string m1 =
      "{\"name\": \"1\", \"steps\": [{\"type\": \"LogisticRegression\", \"coef\": [[0, 10]], \"intercept\": [-5], "
      "\"proba\": \"logistic\"}]}";
  auto chain = [&](const std::string& fields) {
    return "[{\"type\": \"ClassifierChain\", \"estimators\": [" + m0 + ", " + m1 + "]" + fields + "}]";
  };
  const std::string output =
      "{\"task\": \"classification\", \"classes\": [[0, 1], [0, 1]], \"methods\": [\"predict\", \"predict_proba\"]}";
  const std::string ok = ", \"order\": [1, 0], \"chain_method\": \"predict\", \"values\": [[0, 1], [0, 1]]";
  {
    auto m = load(doc(v3, features, chain(ok), output));
    const auto p = runRows(*m, Method::Predict, {2.0, -2.0});
    // x0 = 2: output 1 is class 1, which output 0 reads (10 - 5 > 0); x0 = -2: both 0.
    check(p.size() == 4 && p[0] == 1 && p[1] == 1 && p[2] == 0 && p[3] == 0, "chain: each reads the earlier labels");
    check(std::find(m->methods.begin(), m->methods.end(), "predict_log_proba") != m->methods.end(),
          "chain: predict_log_proba");
  }
  throwsWith(
      [&] {
        load(doc(v3, features,
                 chain(", \"order\": [1, 1], \"chain_method\": \"predict\", \"values\": [[0, 1], [0, 1]]"), output));
      },
      "'steps[0].order' must list each output once", "order repeats an output");
  throwsWith(
      [&] {
        load(doc(v3, features,
                 chain(", \"order\": [1, 2], \"chain_method\": \"predict\", \"values\": [[0, 1], [0, 1]]"), output));
      },
      "'steps[0].order[1]' must be a whole number from 0 to 1", "order out of range");
  throwsWith(
      [&] {
        load(doc(v3, features, chain(", \"order\": [1, 0], \"chain_method\": \"score\", \"values\": [[0, 1], [0, 1]]"),
                 output));
      },
      "'steps[0].chain_method' must be predict", "an unknown chain_method");
  throwsWith(
      [&] {
        load(doc(v3, features, chain(", \"order\": [1, 0], \"chain_method\": \"predict\", \"values\": [[0, 1]]"),
                 output));
      },
      "'steps[0].values' must have one list per output (2)", "values per output");
  throwsWith(
      [&] {
        load(doc(v3, features, chain(", \"order\": [1, 0], \"chain_method\": \"predict\", \"values\": [[0, 1], [0]]"),
                 output));
      },
      "steps[0].values[1]", "values per class");
  throwsWith(
      [&] {
        load(doc(v3, features,
                 "[{\"type\": \"ClassifierChain\", \"estimators\": [" + m0 + ", " + m0 +
                     "], \"order\": [0, 1], \"chain_method\": \"predict\", \"values\": [[0, 1], [0, 1]]}]",
                 output));
      },
      "'steps[0].estimators[1].steps[0].coef[0]' has 1 values but the step receives columns: 2",
      "a member that ignores the chain");
  // RegressorChain: a value per target.
  {
    const std::string r =
        "[{\"type\": \"RegressorChain\", \"order\": [0, 1], \"estimators\": [{\"name\": \"0\", \"steps\": [{\"type\": "
        "\"Ridge\", \"coef\": [2], \"intercept\": 1}]}, {\"name\": \"1\", \"steps\": [{\"type\": \"Ridge\", \"coef\": "
        "[0, 3], \"intercept\": 0}]}]}]";
    auto m = load(doc(kHeader, features, r, "{\"task\": \"regression\", \"targets\": 2, \"methods\": [\"predict\"]}"));
    const auto p = runRows(*m, Method::Predict, {1.0});
    check(p.size() == 2 && p[0] == 3 && p[1] == 9, "regressor chain: the second reads the first");
  }
}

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

bool nearValues(const std::vector<double>& a, const std::vector<double>& b, double tol = 1e-12) {
  if (a.size() != b.size()) return false;
  for (size_t i = 0; i < a.size(); ++i) {
    if (!(std::fabs(a[i] - b[i]) <= tol * (1 + std::fabs(b[i])))) return false;
  }
  return true;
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
  throwsWith([&] { gpr("{\"kind\": \"matern\", \"length_scale\": [1], \"nu\": 1}", "[[2]]", "[[1]]"); },
             "must be 0.5, 1.5, 2.5 or null", "Matern's nu without a closed form");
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
  kernelError("\"kernel\": \"chi2\", " + params + "\"points\": [[1, 0]], \"maps\": [{\"weights\": [[1]]}]",
              "must be linear, poly, rbf, sigmoid, cosine or laplacian", "an unknown kernel");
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
  throwsWith(
      [&] { load(doc(kHeader, "[{\"name\": \"t\", \"type\": \"text\", \"optional\": true}]", dictSteps, kTransform)); },
      "only for a number or category feature", "an optional text feature");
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
    auto m = pipeline(1, bag(", \"features\": [0], \"classes\": [0, 1]"), cls);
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

void testErrors() {
  std::printf("errors\n");
  const std::string x = "[{\"name\": \"x\", \"type\": \"number\"}]";
  const std::string lr = "[{\"type\": \"LinearRegression\", \"coef\": [2], \"intercept\": 1}]";
  throwsWith([] { load(""); }, "empty", "empty file");
  throwsWith([] { load("[1, 2]"); }, "JSON object", "not an object");
  throwsWith([] { load(doc("\"format\": \"onnx\", \"schema_version\": 1")); }, "not a learnkit model file",
             "wrong format");
  throwsWith([] { load(doc("\"format\": \"learnkit\", \"schema_version\": 5")); }, "upgrade react-native-learnkit",
             "newer schema");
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
      [&] {
        load(doc(kHeader, x, lr, "{\"task\": \"classification\", \"classes\": [\"a\"], \"methods\": [\"predict\"]}"));
      },
      "at least two classes", "one class");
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
}

// ---------------------------------------------------------------------------
// Parity fixtures
// ---------------------------------------------------------------------------

std::vector<std::string> fixtureFiles(const std::string& dir) {
  std::vector<std::string> files;
  DIR* d = opendir(dir.c_str());
  if (!d) throw std::runtime_error("cannot open " + dir);
  while (dirent* e = readdir(d)) {
    const std::string name = e->d_name;
    const std::string ext = ".lk.json";
    if (name.size() > ext.size() && name.compare(name.size() - ext.size(), ext.size(), ext) == 0) {
      files.push_back(dir + "/" + name);
    }
  }
  closedir(d);
  std::sort(files.begin(), files.end());
  return files;
}

WorkerPool& fixturePool() {
  static WorkerPool pool(4);
  return pool;
}

bool exactTransform(const Model& m) {
  if (m.estimator) return false;  // a clusterer's distances
  for (const auto& t : m.transformers) {
    if (!t->exact()) return false;
  }
  return true;
}

bool exactInverse(const Model& m) {
  for (const auto& t : m.transformers) {
    if (!t->inverseExact()) return false;
  }
  return true;
}

// Adds a fixture's outputs for the methods the runtime offers beyond the
// file's (predict_log_proba, inverse_transform, decision_path), from
// <name>.expected.json
// beside it (written by scripts/generate_fixtures.py), to its sample, so
// selfTest and the batch checks below cover them. The file format can't
// carry them: a runtime before 0.11 refuses a sample naming a method it
// doesn't know. A category in inverse_transform's output is its string.
// Returns the methods it added.
std::set<std::string> addExpectedOutputs(const std::string& path, Model& m) {
  const std::string expectedPath = path.substr(0, path.size() - std::string(".lk.json").size()) + ".expected.json";
  std::set<std::string> added;
  std::ifstream probe(expectedPath);
  if (!probe) return added;
  const std::string text = readFile(expectedPath);
  const Value doc = parseJson(text.data(), text.size());
  // Python's json writes log(0) as -Infinity, which parseJson reads.
  for (const auto& [name, rows] : doc.members()) {
    if (name == kScoreMethod) continue;  // not per row: checkScore()
    SampleOutput o;
    if (!methodFromName(name, &o.method)) throw std::runtime_error(expectedPath + ": unknown method " + name);
    o.width = outputWidth(m, o.method);
    // predict_cov: row i holds its covariance with every row, targets last.
    if (o.method == Method::PredictCov) o.width *= m.sample.rows;
    if (rows.size() != m.sample.rows) throw std::runtime_error(expectedPath + ": " + name + " rows");
    for (size_t r = 0; r < rows.size(); ++r) {
      const Value& row = rows.at(r);
      if (isRagged(o.method)) {
        // [count, distances, indices], padded with zeros as the runtime's
        // rows are.
        const double count = row.size() > 0 ? row.numberAt(0) : -1;
        if (!(count >= 0) || row.size() != 1 + 2 * static_cast<size_t>(count) || row.size() > o.width) {
          throw std::runtime_error(expectedPath + ": " + name + " row length");
        }
        for (size_t k = 0; k < row.size(); ++k) o.values.push_back(row.numberAt(k));
        o.values.resize((r + 1) * o.width, 0.0);
        continue;
      }
      if (row.size() != o.width) throw std::runtime_error(expectedPath + ": " + name + " width");
      for (size_t k = 0; k < row.size(); ++k) {
        const Value* cell = row.type() == Value::Type::Array ? &row.at(k) : nullptr;
        if (o.method == Method::StagedPredict && m.task == Task::Classification) {
          // A label per stage, read as its class index (as a sample's predict).
          double index = -1;
          for (size_t c = 0; c < m.classes.size() && index < 0; ++c) {
            const Label& l = m.classes[c];
            const bool match =
                l.isNumber ? (cell ? cell->isNumber() && cell->number() == l.number : row.numberAt(k) == l.number)
                           : cell && cell->isString() && cell->string() == l.text;
            if (match) index = static_cast<double>(c);
          }
          if (index < 0) throw std::runtime_error(expectedPath + ": " + name + " label not in classes");
          o.values.push_back(index);
        } else if (cell && cell->isNull()) {
          o.values.push_back(std::nan(""));
        } else if (cell && cell->isString()) {
          o.values.push_back(m.categoryValue(cell->string()));
        } else {
          o.values.push_back(row.numberAt(k));
        }
      }
    }
    m.sample.outputs.push_back(std::move(o));
    added.insert(name);
  }
  return added;
}

// score (0.20): scikit-learn's score on the sample, from <name>.expected.json
// ({"y", "value"}, and {"weights", "weighted"} where it takes sample_weight),
// within the parity tolerance at the score's size. A classifier's y holds
// labels, read as class indices (-1 for one it doesn't know). Returns whether
// the file had one.
bool checkScore(const std::string& path, const Model& m, const std::string& name) {
  const std::string expectedPath = path.substr(0, path.size() - std::string(".lk.json").size()) + ".expected.json";
  std::ifstream probe(expectedPath);
  if (!probe) return false;
  const std::string text = readFile(expectedPath);
  const Value doc = parseJson(text.data(), text.size());
  const Value* entry = doc.find(kScoreMethod);
  if (!entry) return false;
  const size_t rows = m.sample.rows, k = m.targets;
  std::vector<double> y;
  const Value* ys = entry->find("y");
  if (ys && !ys->isNull()) {
    // A label (a number or a string) as its class index, -1 when unknown.
    const auto indexOf = [&](bool isNumber, double number, const std::string* text, size_t output) {
      const std::vector<Label>& classes = m.outputClasses.empty() ? m.classes : m.outputClasses[output];
      for (size_t c = 0; c < classes.size(); ++c) {
        const Label& l = classes[c];
        if (l.isNumber ? isNumber && number == l.number : text && *text == l.text) return static_cast<double>(c);
      }
      return -1.0;
    };
    for (size_t r = 0; r < ys->size(); ++r) {
      const Value& row = ys->type() == Value::Type::Array ? ys->at(r) : *ys;
      for (size_t j = 0; j < k; ++j) {
        bool isNumber = true;
        double number = 0;
        const std::string* text = nullptr;
        if (ys->type() == Value::Type::NumberArray) {
          number = ys->numberAt(r);
        } else if (row.type() == Value::Type::NumberArray) {
          number = row.numberAt(j);
        } else {
          const Value& cell = row.type() == Value::Type::Array ? row.at(j) : row;
          isNumber = cell.isNumber();
          if (isNumber) number = cell.number();
          if (cell.isString()) text = &cell.string();
        }
        y.push_back(m.task == Task::Classification ? indexOf(isNumber, number, text, j) : number);
      }
    }
    if (y.size() != rows * k) {
      check(false, name + ": score's y has " + std::to_string(y.size()) + " values");
      return true;
    }
  }
  // A classifier's row that a tie decides (which selfTest skips) may be
  // predicted the other way: then accuracy can't be compared.
  if (m.task == Task::Classification) {
    for (const SampleOutput& o : m.sample.outputs) {
      if (o.method != Method::Predict) continue;
      std::vector<double> pred(o.values.size());
      run(m, Method::Predict, m.sample.inputs.data(), rows, pred.data());
      if (pred != o.values) {
        std::printf("    %s: a tie decides a row's class; score not compared\n", name.c_str());
        return true;
      }
    }
  }
  // XGBoost predicts in float32, and scikit-learn's r2_score computes in its
  // predictions' type: within float32's precision.
  bool float32 = false;
  for (const auto& s : m.steps) float32 = float32 || s.type.rfind("XGB", 0) == 0;
  const auto compare = [&](const char* key, const double* w, const std::string& what) {
    const Value* v = entry->find(key);
    const double expected = v->isNull() ? std::nan("") : v->number();  // NaN is null
    double actual = 0;
    try {
      actual = score(m, m.sample.inputs.data(), rows, y.empty() ? nullptr : y.data(), w);
    } catch (const std::exception& e) {
      check(false, name + ": " + what + ": " + e.what());
      return;
    }
    const bool ok = float32 ? std::fabs(expected - actual) <= 1e-6 * std::max(1.0, std::fabs(expected))
                            : closeEnough(expected, actual, 1e3 * (1 + std::fabs(expected)));
    check(ok, name + ": " + what);
    if (!ok) std::printf("    %s: expected %.17g, got %.17g\n", what.c_str(), expected, actual);
  };
  compare("value", nullptr, "score");
  const Value* weights = entry->find("weights");
  if (weights) {
    std::vector<double> w;
    for (size_t i = 0; i < weights->size(); ++i) w.push_back(weights->numberAt(i));
    compare("weighted", w.data(), "score with sample weights");
  }
  return true;
}

// Checks one fixture: selfTest passes, and every method gives the same bits
// for the whole sample as a batch as for each row on its own. Exact
// transforms must match sklearn to the bit, not just within tolerance.
// `generated`: the fixture comes from scripts/generate_fixtures.py, which
// writes an .expected.json wherever the runtime offers predict_log_proba or
// inverse_transform.
void checkFixture(const std::string& path, bool generated) {
  const std::string name = path.substr(path.find_last_of('/') + 1);
  std::shared_ptr<Model> m;
  try {
    m = load(readFile(path));
  } catch (const std::exception& e) {
    check(false, name + ": " + e.what());
    return;
  }
  check(m->hasSample && m->sample.rows > 0, name + ": has a sample");
  if (!m->hasSample) return;
  std::set<std::string> expected;
  try {
    expected = addExpectedOutputs(path, *m);
  } catch (const std::exception& e) {
    check(false, name + ": " + e.what());
    return;
  }
  size_t uncovered = 0;  // methods the runtime adds that the sample lacks
  for (const auto& [method, offered] :
       {std::pair<Method, bool>{Method::PredictLogProba, m->logProba != Model::LogProba::None},
        {Method::InverseTransform, m->inverse},
        {Method::DecisionPath, hasDecisionPath(m->steps.back().type)},
        {Method::KNeighbors, hasKNeighbors(m->steps.back().type)},
        {Method::RadiusNeighbors, hasRadiusNeighbors(m->steps.back().type)},
        {Method::StagedPredict, supports(*m, Method::StagedPredict)},
        {Method::StagedPredictProba, supports(*m, Method::StagedPredictProba)},
        {Method::StagedDecisionFunction, supports(*m, Method::StagedDecisionFunction)},
        {Method::PredictJointLogProba, supports(*m, Method::PredictJointLogProba)},
        {Method::PredictStd, supports(*m, Method::PredictStd)},
        {Method::PredictCov, supports(*m, Method::PredictCov)}}) {
    const bool has = expected.count(methodName(method)) > 0;
    if (offered && !has) ++uncovered;
    if (!generated) continue;
    if (method == Method::InverseTransform && offered && !has) {
      // scikit-learn refused the sample's transform output (NaN, which
      // most inverses don't take): so must the runtime.
      const SampleOutput* t = nullptr;
      for (const SampleOutput& o : m->sample.outputs) {
        if (o.method == Method::Transform) t = &o;
      }
      bool refused = false;
      try {
        if (t) runRows(*m, method, t->values);
      } catch (const std::exception&) {
        refused = true;
      }
      check(refused, name + ": inverse_transform refuses what scikit-learn's refused");
      continue;
    }
    // scikit-learn before 1.8 routes missing values in decision_path apart
    // from predict; the generator leaves those paths out.
    if (method == Method::DecisionPath && offered && !has) continue;
    check(has == offered, name + ": scikit-learn's " + methodName(method) + " exactly where the runtime offers it (" +
                              (offered ? "offered" : "not offered") + ")");
  }
  // score: from .expected.json, never the file's sample (selfTest doesn't
  // cover it), so uncovered there.
  if (m->score != ScoreKind::None) {
    ++uncovered;
    if (!checkScore(path, *m, name) && generated) {
      // scikit-learn's score raised on the sample (a classifier with
      // several outputs, not all 0/1): so must the runtime's.
      std::vector<double> y(m->sample.rows * m->targets);
      run(*m, Method::Predict, m->sample.inputs.data(), m->sample.rows, y.data());
      bool threw = false;
      try {
        score(*m, m->sample.inputs.data(), m->sample.rows, y.data(), nullptr);
      } catch (const std::exception&) {
        threw = true;
      }
      check(threw, name + ": scikit-learn's score where the runtime has one, or both refuse");
    }
  }
  const SelfTestResult st = selfTest(*m);
  // LEARNKIT_VERBOSE=1: what each fixture compared (rows a tie leaves
  // unsettled aren't).
  if (std::getenv("LEARNKIT_VERBOSE")) std::printf("    %s: %zu rows, %zu values\n", name.c_str(), st.rows, st.values);
  check(st.passed, name + ": selfTest (" + std::to_string(st.failureCount) + " of " + std::to_string(st.values) +
                       " values differ)");
  for (const auto& f : st.failures) {
    std::printf("    %s row %zu col %zu: expected %.17g, got %.17g\n", f.method.c_str(), f.row, f.column, f.expected,
                f.actual);
  }
  check(st.methods.size() == m->methods.size() - uncovered, name + ": sample covers every method");
  // A staged method's last stage is its method's output, to the bit. Not for
  // AdaBoostClassifier: scikit-learn's own staged methods divide by a running
  // sum of the weights, decision_function by numpy's sum of them.
  for (Method staged : {Method::StagedPredict, Method::StagedPredictProba, Method::StagedDecisionFunction}) {
    if (!supports(*m, staged) || m->steps.back().type == "AdaBoostClassifier") continue;
    const std::vector<double> all = runRows(*m, staged, m->sample.inputs);
    const std::vector<double> last = runRows(*m, stagedBase(staged), m->sample.inputs);
    const size_t w = outputWidth(*m, stagedBase(staged));
    const size_t width = outputWidth(*m, staged);
    std::vector<double> tail;
    for (size_t r = 0; r < m->sample.rows; ++r) {
      tail.insert(tail.end(), all.begin() + r * width + width - w, all.begin() + (r + 1) * width);
    }
    check(width % w == 0 && sameBits(tail, last),
          name + ": " + methodName(staged) + "'s last stage is " + methodName(stagedBase(staged)));
  }
  // Rows that sklearn's rounding can't settle (neighbours tied at the cut-off)
  // aren't compared; most must be.
  size_t sampleValues = 0;
  for (const SampleOutput& o : m->sample.outputs) {
    if (!isRagged(o.method)) {
      sampleValues += o.width * m->sample.rows;
      continue;
    }
    for (size_t r = 0; r < m->sample.rows; ++r) sampleValues += raggedLength(&o.values[r * o.width]);
  }
  check(st.values * 4 >= sampleValues, name + ": selfTest compares at least a quarter of the sample");

  const Sample& s = m->sample;
  const SampleOutput* transformed = nullptr;
  for (const SampleOutput& o : s.outputs) {
    if (o.method == Method::Transform) transformed = &o;
  }
  for (const SampleOutput& o : s.outputs) {
    if (o.method == Method::PredictCov) {
      // Pairs of rows: the same bits on one thread or four, and a row's
      // pair with itself is the same alone as in the batch.
      const std::vector<double> all = runPacked(*m, o.method, s.inputs.data(), s.rows);
      check(sameBits(runPacked(*m, o.method, s.inputs.data(), s.rows, nullptr, &fixturePool()), all),
            name + ": predict_cov over 4 threads is bit-identical");
      const size_t w = outputWidth(*m, o.method), nf = m->numFeatures();
      bool diagonal = true;
      for (size_t r = 0; r < s.rows; ++r) {
        const std::vector<double> one = runPacked(*m, o.method, &s.inputs[r * nf], 1);
        for (size_t k = 0; k < w; ++k) diagonal = diagonal && sameBits({one[k]}, {all[(r * s.rows + r) * w + k]});
      }
      check(diagonal, name + ": predict_cov of a row alone is its pair with itself in the batch");
      continue;
    }
    // inverse_transform reads scikit-learn's transform output.
    const std::vector<double>& inputs = o.method == Method::InverseTransform ? transformed->values : s.inputs;
    const size_t nf = inputWidth(*m, o.method);
    const std::vector<double> batch = runRows(*m, o.method, inputs);
    std::vector<double> single;
    for (size_t r = 0; r < s.rows; ++r) {
      std::vector<double> row(inputs.begin() + r * nf, inputs.begin() + (r + 1) * nf);
      std::vector<double> out = runRows(*m, o.method, row);
      single.insert(single.end(), out.begin(), out.end());
    }
    check(sameBits(batch, single), name + ": " + methodName(o.method) + " batch and single rows are bit-identical");
    // A transform whose steps are all exact must match to the bit; the rest
    // (Normalizer l1/l2) are held to selfTest's tolerance.
    if (o.method == Method::Transform && exactTransform(*m)) {
      check(sameValues(batch, o.values), name + ": transform is bit-identical to sklearn");
    }
    if (o.method == Method::InverseTransform && exactInverse(*m)) {
      check(sameValues(batch, o.values), name + ": inverse_transform is bit-identical to sklearn");
    }

    // The sample repeated into a batch big enough for 4 threads: the same
    // bits as one thread.
    const size_t rows = 4 * kMinRowsPerThread + 7;
    std::vector<double> X(rows * nf);
    for (size_t r = 0; r < rows; ++r) {
      std::copy_n(inputs.begin() + (r % s.rows) * nf, nf, X.begin() + r * nf);
    }
    const size_t width = outputWidth(*m, o.method);
    std::vector<double> one(rows * width), four(rows * width);
    run(*m, o.method, X.data(), rows, one.data());
    runParallel(*m, o.method, X.data(), rows, four.data(), fixturePool());
    check(sameBits(one, four), name + ": " + methodName(o.method) + " over 4 threads is bit-identical");
    if (isRagged(o.method)) {
      // Packed rows: run()'s rows at their own lengths, on any thread count.
      std::vector<double> packed;
      for (size_t r = 0; r < rows; ++r) {
        const double* row = &one[r * width];
        packed.insert(packed.end(), row, row + raggedLength(row));
      }
      check(sameBits(runRagged(*m, o.method, X.data(), rows), packed) &&
                sameBits(runRagged(*m, o.method, X.data(), rows, nullptr, &fixturePool()), packed),
            name + ": " + methodName(o.method) + " packed rows are run()'s, on one thread or four");
    }
  }
}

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

// Python's lower() and re word splitting, against test/text/cases.json
// (written by Python: scripts/generate_text_cases.py).
// FeatureHasher (0.20): a hashed column's JSON, hashed as scikit-learn's
// _hashing_fast.transform does; the load-time checks.
void testFeatureHasher() {
  std::printf("FeatureHasher\n");
  check(
      hashedNumber(INFINITY) == "1e999" && hashedNumber(-INFINITY) == "-1e999" && hashedNumber(std::nan("")) == "null",
      "hashed numbers: infinities as 1e999, NaN as null");
  const std::string bigText = "[1e999, -1e999, 0.1]";
  const Value big = parseJson(bigText.data(), bigText.size());
  check(std::isinf(big.numberAt(0)) && big.numberAt(0) > 0 && std::isinf(big.numberAt(1)) && big.numberAt(1) < 0 &&
            big.numberAt(2) == 0.1,
        "1e999 reads back as an infinity");
  const std::string sampleText = R"({"a": 1.5, "b\"": "x\n", "c": [true, null]})";
  const Value sample = parseJson(sampleText.data(), sampleText.size());
  check(hashedJson(sample, "s") == R"({"a":1.5,"b\"":"x\u000a","c":[true,null]})", "a sample's value as JSON");

  const auto hasher = [](const std::string& fields) {
    return "[{\"type\": \"FeatureHasher\", \"n_features\": 8, \"alternate_sign\": true, " + fields + "}]";
  };
  auto dict = withFeatures({{"f", "hashed"}}, hasher("\"input_type\": \"dict\""), kTransform);
  const auto column = [](const std::string& name) {
    const int32_t h = murmurhash3_32(name, 0);
    return std::pair<size_t, double>(static_cast<size_t>(std::abs(int64_t{h}) % 8), h < 0 ? -1.0 : 1.0);
  };
  std::vector<double> want(8, 0.0);
  const auto [a, sa] = column("a");
  const auto [cx, sx] = column("c=x");
  want[a] += 2.5 * sa;
  want[cx] += 1 * sx;
  const double id = dict->strings.intern(R"({"a": 2.5, "b": 0, "c": "x"})");
  check(sameValues(runRows(*dict, Method::Transform, {id}), want),
        "FeatureHasher dict: a value per name, 'name=value' for a string, 0 skipped");
  throwsWith([&] { runRows(*dict, Method::Transform, {dict->strings.intern("[\"a\"]")}); }, "'f' must hold a dict",
             "a list where a dict is wanted");
  throwsWith([&] { runRows(*dict, Method::Transform, {dict->strings.intern("{\"a\": [1]}")}); },
             "whose value isn't a number or a string", "a list as a feature's value");
  throwsWith([&] { runRows(*dict, Method::Transform, {dict->strings.intern("{\"a\": ")}); }, "doesn't hold features",
             "JSON that doesn't parse");
  auto names = withFeatures({{"f", "hashed"}}, hasher("\"input_type\": \"string\""), kTransform);
  std::vector<double> twice(8, 0.0);
  twice[a] += 2 * sa;
  check(sameValues(runRows(*names, Method::Transform, {names->strings.intern("[\"a\", \"a\"]")}), twice),
        "FeatureHasher string: each name counts 1, duplicates summed");
  auto pairs = withFeatures({{"f", "hashed"}}, hasher("\"input_type\": \"pair\""), kTransform);
  throwsWith([&] { runRows(*pairs, Method::Transform, {pairs->strings.intern("[[\"a\"]]")}); },
             "must hold a list of [name, value] pairs", "a pair without its value");

  throwsWith([&] { withFeatures({{"f", "number"}}, hasher("\"input_type\": \"dict\""), kTransform); },
             "reads one hashed column, but it receives 'f', which isn't hashed features", "a number column");
  throwsWith([&] { withFeatures({{"f", "hashed"}}, hasher("\"input_type\": \"rows\""), kTransform); },
             "'steps[0].input_type' must be 'dict', 'pair' or 'string'", "an unknown input_type");
  throwsWith(
      [&] {
        withFeatures({{"f", "hashed"}},
                     "[{\"type\": \"FeatureHasher\", \"n_features\": 2000000, \"alternate_sign\": true, "
                     "\"input_type\": \"dict\"}]",
                     kTransform);
      },
      "n_features", "more columns than the runtime gives");
  throwsWith(
      [&] {
        withFeatures({{"f", "hashed"}}, "[{\"type\": \"StandardScaler\", \"mean\": [0], \"scale\": [1]}]", kTransform);
      },
      "can't read hashed features, but its column 'f' holds them", "hashed features where numbers are wanted");
}

void testText(const std::string& formatDir) {
  std::printf("text\n");
  const std::string path = formatDir + "/../text/cases.json";
  const std::string json = readFile(path);
  const Value doc = parseJson(json.data(), json.size());
  std::vector<std::string> versions;
  for (size_t i = 0; i < doc["unicode"].size(); ++i) versions.push_back(doc["unicode"].at(i).string());
  check(versions == text::unicodeVersions(), "cases.json covers the tables' Unicode versions");
  check(text::unicodeIndex("16.0.0") == 4 && text::unicodeIndex("17.0.0") == -1 && text::unicodeIndex("") == -1,
        "unicodeIndex");

  const auto same = [](const std::vector<std::u32string>& got, const Value& want) {
    if (got.size() != want.size()) return false;
    for (size_t i = 0; i < got.size(); ++i) {
      if (text::encodeUtf8(got[i]) != want.at(i).string()) return false;
    }
    return true;
  };
  const Value& cases = doc["cases"];
  size_t bad = 0;
  size_t olderChecked = 0;
  for (int u = 0; u < static_cast<int>(versions.size()); ++u) {
    for (size_t i = 0; i < cases.size(); ++i) {
      const Value& c = cases.at(i);
      // The newest Python's answers, unless this version's differ.
      const Value* older = c.find("older") ? c["older"].find(versions[u]) : nullptr;
      if (older) ++olderChecked;
      const auto want = [&](const char* key) -> const Value& {
        const Value* v = older ? older->find(key) : nullptr;
        return v ? *v : c[key];
      };
      const std::u32string input = text::decodeUtf8(c["text"].string());
      const std::u32string low = text::lower(input, u);
      const bool ok = text::encodeUtf8(input) == c["text"].string() &&
                      text::encodeUtf8(low) == want("lower").string() && same(text::words(low, 2, u), want("words2")) &&
                      same(text::words(low, 1, u), want("words1"));
      if (!ok && bad++ < 5) {
        std::printf("  text case %zu, Unicode %s: lower '%s' (want '%s')\n", i, versions[u].c_str(),
                    text::encodeUtf8(low).c_str(), want("lower").string().c_str());
      }
    }
  }
  check(bad == 0, std::to_string(bad) + " text cases differ from Python");
  check(cases.size() > 3000 && olderChecked > 20, "text cases found, older versions included");

  // Bytes that aren't UTF-8 become U+FFFD, which splits words.
  const std::u32string broken =
      text::decodeUtf8(std::string("ab\xff"
                                   "cd\xc3(ef\xed\xa0\x80gh\xf0\x9f\x98",
                                   18));
  std::vector<std::string> got;
  for (const auto& w : text::words(broken, 2, 4)) got.push_back(text::encodeUtf8(w));
  check(got == std::vector<std::string>{"ab", "cd", "ef", "gh"}, "invalid UTF-8 splits words");
}

// CountVectorizer: the analyzer's steps on texts given in a call, and the
// checks on each field.
// HashingVectorizer by hand. With 4 columns, "ab" (h = -1681926305) goes to
// column 1, and "abc" (h = -1277324294) and "abcd" (h = 1139631978) to
// column 2, where with alternate_sign they cancel to a stored 0.
void testHashing() {
  std::printf("hashing\n");
  check(murmurhash3_32("", 0) == 0 && murmurhash3_32("a", 0) == 1009084850 && murmurhash3_32("ab", 0) == -1681926305 &&
            murmurhash3_32("abc", 0) == -1277324294 && murmurhash3_32("abcd", 0) == 1139631978 &&
            murmurhash3_32("hello world", 0) == 1586663183 && murmurhash3_32("caf\xc3\xa9", 0) == 605818632 &&
            murmurhash3_32("\xe6\x97\xa5\xe6\x9c\xac\xe8\xaa\x9e", 0) == -1515949417,
        "murmurhash3_32 matches sklearn.utils.murmurhash3_32");
  const auto step = [](const std::string& fields) {
    return "[{\"type\": \"HashingVectorizer\", " + fields +
           ", \"n_features\": 4, \"alternate_sign\": true, \"binary\": false, \"norm\": null, \"lowercase\": true,"
           " \"token_pattern\": \"(?u)\\\\b\\\\w\\\\w+\\\\b\", \"ngram_range\": [1, 1], \"stop_words\": null,"
           " \"unicode_version\": \"16.0.0\"}]";
  };
  const auto hashed = [&](const std::string& fields) {
    auto m = withFeatures({{"message", "text"}}, step(fields), kTransform);
    RowStrings strings(m->strings);
    const std::vector<double> X = {strings.id("ABC abcd ab")};
    std::vector<double> out(outputWidth(*m, Method::Transform));
    run(*m, Method::Transform, X.data(), 1, out.data(), &strings);
    return out;
  };
  check(sameValues(hashed("\"binary\": false"), {0, -1, 0, 0}), "HashingVectorizer: signs, and +1 - 1 = 0");
  check(sameValues(hashed("\"binary\": true"), {0, 1, 1, 0}), "binary sets the stored 0 to 1, as sklearn");
  check(sameValues(hashed("\"alternate_sign\": false"), {0, 1, 2, 0}), "without alternate_sign");
  check(sameValues(hashed("\"alternate_sign\": false, \"norm\": \"l1\""), {0, 1.0 / 3.0, 2.0 / 3.0, 0}), "l1");
  throwsWith([&] { withFeatures({{"message", "text"}}, step("\"n_features\": 1048577"), kTransform); },
             "'steps[0].n_features' must be a whole number from 1 to 1048576", "more than 2^20 columns");
  throwsWith([&] { withFeatures({{"message", "text"}}, step("\"n_features\": 1048576"), kTransform); },
             "the model's transform gives 1048576 columns per row; this runtime returns at most 65536",
             "a transform of 2^20 columns");
}

void testVectorizer() {
  std::printf("vectorizer\n");
  const auto step = [](const std::string& fields) {
    // `fields` first: of two equal keys the first counts, so they override the defaults.
    return "[{\"type\": \"CountVectorizer\", " + fields +
           ", \"lowercase\": true, \"token_pattern\": \"(?u)\\\\b\\\\w\\\\w+\\\\b\","
           " \"stop_words\": null, \"binary\": false, \"unicode_version\": \"16.0.0\"}]";
  };
  const std::string vocab = "\"vocabulary\": [\"the\", \"cat\", \"\\u03c3\\u03b1\\u03c2\", \"the cat\", \"cat cat\"]";
  const auto counts = [&](const std::string& fields, const std::string& text) {
    auto m = withFeatures({{"message", "text"}}, step(fields), kTransform);
    RowStrings strings(m->strings);
    const std::vector<double> X = {strings.id(text)};
    std::vector<double> out(outputWidth(*m, Method::Transform));
    run(*m, Method::Transform, X.data(), 1, out.data(), &strings);
    return out;
  };
  const std::string text = "The the THE cat, cat's \xce\xa3\xce\x91\xce\xa3!";  // ΣΑΣ lowercases to σας
  check(sameValues(counts(vocab + ", \"ngram_range\": [1, 2]", text), {3, 2, 1, 1, 1}),
        "CountVectorizer: lowercase, words of two letters up, final sigma, bigrams");
  check(sameValues(counts(vocab + ", \"ngram_range\": [2, 2]", text), {0, 0, 0, 1, 1}), "bigrams only");
  check(sameValues(counts(vocab + ", \"ngram_range\": [1, 2], \"stop_words\": [\"the\"]", text), {0, 2, 1, 0, 1}),
        "stop words go before n-grams are made");
  check(sameValues(counts(vocab + ", \"ngram_range\": [1, 1], \"binary\": true", text), {1, 1, 1, 0, 0}), "binary");
  check(sameValues(counts(vocab + ", \"ngram_range\": [1, 3]", ""), {0, 0, 0, 0, 0}), "an empty text");

  const auto refused = [&](const std::string& fields, const std::string& message, const std::string& what) {
    throwsWith([&] { withFeatures({{"message", "text"}}, step(fields), kTransform); }, message, what);
  };
  const std::string ngrams = ", \"ngram_range\": [1, 1]";
  refused(vocab + ngrams + ", \"unicode_version\": \"17.0.0\"",
          "'steps[0].unicode_version' is '17.0.0', but this runtime knows Unicode 13.0.0 to 16.0.0",
          "an unknown Unicode version");
  refused(vocab + ngrams + ", \"token_pattern\": \"\\\\w+\"", "'steps[0].token_pattern' is '\\w+'",
          "another token pattern");
  refused(vocab + ", \"ngram_range\": [2, 1]", "min_n <= max_n", "ngram_range backwards");
  refused(vocab + ", \"ngram_range\": [0, 1]", "ngram_range", "ngram_range from 0");
  refused(vocab + ", \"ngram_range\": [1, 33]", "ngram_range", "ngram_range past 32");
  refused("\"vocabulary\": []" + ngrams, "'steps[0].vocabulary' must not be empty", "an empty vocabulary");
  refused("\"vocabulary\": [\"a\", \"a\"]" + ngrams, "'steps[0].vocabulary' has 'a' twice", "a repeated term");
  refused("\"vocabulary\": [\"a\", 1]" + ngrams, "'steps[0].vocabulary' must be an array of strings", "a number term");
  refused(vocab + ngrams + ", \"stop_words\": \"english\"", "'steps[0].stop_words' must be an array of strings",
          "stop words by name");
  throwsWith([&] { withFeatures({{"message", "number"}}, step(vocab + ngrams), kTransform); },
             "reads one text column, but it receives 'message', which isn't text", "a number column");
  throwsWith([&] { withFeatures({{"a", "text"}, {"b", "text"}}, step(vocab + ngrams), kTransform); },
             "reads one text column, but it receives 2 columns", "two columns");
}

// TfidfTransformer on counts, by hand: sublinear_tf, idf, then l1 or l2
// over the row's stored values; a row of zeros stays zeros.
void testTfidf() {
  std::printf("tfidf\n");
  const auto model = [](const std::string& fields) {
    return withFeatures({{"a", "number"}, {"b", "number"}, {"c", "number"}},
                        "[{\"type\": \"TfidfTransformer\", " + fields + "}]", kTransform);
  };
  auto l1 = model("\"idf\": [1, 2, 4], \"norm\": \"l1\", \"sublinear_tf\": false");
  check(sameBits(runRows(*l1, Method::Transform, {2, 0, 1, 0, 0, 0}), {2.0 / 6.0, 0, 4.0 / 6.0, 0, 0, 0}),
        "TfidfTransformer: x * idf, then l1; a zero row stays zero");
  auto l2 = model("\"idf\": null, \"norm\": \"l2\", \"sublinear_tf\": true");
  const double t = std::log(4.0) + 1.0;
  const double n = std::sqrt(t * t + 1.0);
  check(sameBits(runRows(*l2, Method::Transform, {4, 1, 0}), {t / n, 1.0 / n, 0}),
        "TfidfTransformer: log(x) + 1, no idf, then l2");
  auto none = model("\"idf\": [1, 2, 4], \"norm\": null, \"sublinear_tf\": false");
  check(sameBits(runRows(*none, Method::Transform, {1, 1, 1}), {1, 2, 4}), "no norm");
  throwsWith([&] { model("\"idf\": [1, 2], \"norm\": \"l1\", \"sublinear_tf\": false"); }, "steps[0].idf",
             "idf of the wrong length");
  throwsWith([&] { model("\"idf\": [1, 2, 4], \"norm\": \"max\", \"sublinear_tf\": false"); },
             "'steps[0].norm' must be 'l1', 'l2' or null", "an unknown norm");
  throwsWith([&] { model("\"idf\": [1, null, 4], \"norm\": \"l1\", \"sublinear_tf\": false"); },
             "'steps[0].idf' must hold finite numbers", "a missing idf");
  throwsWith([&] { runRows(*l1, Method::Transform, {1, nan, 1}); }, "'b' is missing (null or NaN)",
             "TfidfTransformer refuses missing values");
}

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
  bad("\"points\": [[0]], \"labels\": [0], \"metric\": \"haversine\", \"weights\": \"uniform\", \"n_neighbors\": 1",
      "'steps[0].metric' must be 'euclidean', 'manhattan', 'chebyshev', 'minkowski' or 'cosine' (got 'haversine')",
      "an unknown metric");
  bad("\"points\": [[0]], \"labels\": [0], \"metric\": \"minkowski\", \"p\": 0.5, \"weights\": \"uniform\","
      " \"n_neighbors\": 1",
      "'steps[0].p' must be a finite number of at least 1", "p below 1");
  bad("\"points\": [[0]], \"labels\": [0], \"metric\": \"euclidean\", \"weights\": \"gaussian\", \"n_neighbors\": 1",
      "'steps[0].weights' must be 'uniform' or 'distance' (got 'gaussian')", "unknown weights");
  throwsWith([&] { rnc("2"); }, "steps[0].outlier_class", "an outlier class past the classes");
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

void testBoosters20();
void testCatBoost();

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
  throwsWith([] { load(catboostJson("", "", "YetiRank")); },
             "loss' is 'YetiRank', which isn't a regressor's loss this runtime knows", "CatBoost: a ranking loss");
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

// A fixture's model saved in its library's own format (`<name>.model.json`,
// `.ubj` or `.txt`, beside the fixture): loaded as it is, it takes the same
// features and gives the same bits as the exported fixture on its sample.
void checkNativeFixture(const std::string& fixture, const std::string& native) {
  const std::string name = native.substr(native.find_last_of('/') + 1);
  const auto ref = load(readFile(fixture));
  std::shared_ptr<Model> m;
  try {
    m = loadModelFile(native);
  } catch (const std::exception& e) {
    check(false, name + ": " + e.what());
    return;
  }
  bool sameNames = m->numFeatures() == ref->numFeatures();
  for (size_t i = 0; sameNames && i < m->numFeatures(); ++i) {
    sameNames = m->features[i].name == ref->features[i].name;
  }
  check(sameNames, name + ": features named as the exported model's");
  check(m->task == ref->task && m->methods == ref->methods && m->classes.size() == ref->classes.size() && !m->hasSample,
        name + ": task, methods and classes as the exported model's");
  const std::string bytes = readFile(native);
  const ModelInfo info = inspectModel(bytes.data(), bytes.size());
  check(info.supported() && info.task == taskName(m->task) && info.methods == m->methods &&
            info.numFeatures == m->numFeatures() && !info.hasSample && info.bytes == bytes.size(),
        name + ": inspectModel describes it" + (info.problems.empty() ? std::string() : ": " + info.problems[0]));
  // The sample's rows for the library's file: a category's string has an
  // id in each model's own table (a CatBoost model reads its text).
  std::vector<double> inputs = ref->sample.inputs;
  const size_t width = ref->numFeatures();
  for (size_t i = 0; i < inputs.size(); ++i) {
    if (ref->features[i % width].type == FeatureType::Category && inputs[i] >= 0) {
      inputs[i] = m->strings.intern(ref->strings.text(inputs[i]));
    }
  }
  for (const SampleOutput& o : ref->sample.outputs) {
    check(sameBits(runRows(*m, o.method, inputs), runRows(*ref, o.method, ref->sample.inputs)),
          name + ": " + methodName(o.method) + " gives the exported model's bits");
  }
}

// A fixture written as a binary file (`<name>.lkb`, 0.19) beside its JSON:
// the same model, the same bits from every method on the sample, and
// inspectModel reads its header.
void checkBinaryFixture(const std::string& fixture, const std::string& binary) {
  const std::string name = binary.substr(binary.find_last_of('/') + 1);
  const auto ref = load(readFile(fixture));
  std::shared_ptr<Model> m;
  try {
    m = loadModelFile(binary);
  } catch (const std::exception& e) {
    check(false, name + ": " + e.what());
    return;
  }
  check(m->task == ref->task && m->methods == ref->methods && m->classes.size() == ref->classes.size() &&
            m->numFeatures() == ref->numFeatures() && m->hasSample == ref->hasSample,
        name + ": task, methods, classes, features and sample as the JSON file's");
  if (m->hasSample) {
    const SelfTestResult r = selfTest(*m);
    check(r.failures.empty() && r.values > 0, name + ": selfTest");
  }
  const std::string bytes = readFile(binary);
  const ModelInfo info = inspectModel(bytes.data(), bytes.size());
  std::vector<std::string> methods = m->methods;
  methods.erase(std::remove(methods.begin(), methods.end(), "inverse_transform"), methods.end());
  check(info.supported() && info.task == taskName(m->task) && info.methods == methods &&
            info.numFeatures == m->numFeatures() && info.hasSample == m->hasSample && info.bytes == bytes.size(),
        name + ": inspectModel reads its header" + (info.problems.empty() ? std::string() : ": " + info.problems[0]));
  const std::vector<double>& X = ref->sample.inputs;
  const size_t rows = ref->sample.rows;
  for (const std::string& methodText : m->methods) {
    Method method;
    if (!methodFromName(methodText, &method) || method == Method::InverseTransform || rows == 0) continue;
    const bool sameOut = isPacked(method)
                             ? sameBits(runPacked(*m, method, X.data(), rows), runPacked(*ref, method, X.data(), rows))
                             : sameBits(runRows(*m, method, X), runRows(*ref, method, X));
    check(sameOut, name + ": " + methodText + " gives the JSON file's bits");
  }
}

void testFixtures(const std::string& dir, bool generated) {
  const auto files = fixtureFiles(dir);
  std::printf("fixtures (%zu in %s)\n", files.size(), dir.c_str());
  check(!files.empty(), "fixtures found in " + dir);
  for (const auto& f : files) checkFixture(f, generated);
  size_t natives = 0;
  for (const auto& f : files) {
    const std::string stem = f.substr(0, f.size() - std::string(".lk.json").size());
    for (const char* ext : {".model.json", ".model.ubj", ".model.txt"}) {
      if (std::ifstream(stem + ext).good()) {
        checkNativeFixture(f, stem + ext);
        ++natives;
      }
    }
  }
  if (natives) std::printf("  %zu in the libraries' own formats\n", natives);
  size_t binaries = 0;
  for (const auto& f : files) {
    const std::string stem = f.substr(0, f.size() - std::string(".lk.json").size());
    if (std::ifstream(stem + ".lkb").good()) {
      checkBinaryFixture(f, stem + ".lkb");
      ++binaries;
    }
  }
  if (binaries) std::printf("  %zu as binary files\n", binaries);
  // inspectModel agrees with a full load on every fixture.
  for (const auto& f : files) {
    const std::string text = readFile(f);
    const ModelInfo info = inspectModel(text.data(), text.size());
    const auto m = load(text);
    std::vector<std::string> types;
    for (const auto& s : m->steps) types.push_back(s.type);
    // inverse_transform depends on the steps' settings, which inspectModel
    // doesn't read.
    std::vector<std::string> methods = m->methods;
    methods.erase(std::remove(methods.begin(), methods.end(), "inverse_transform"), methods.end());
    const bool same = info.supported() && info.steps == types && info.task == taskName(m->task) &&
                      info.methods == methods && info.numFeatures == m->numFeatures() &&
                      info.hasSample == m->hasSample && info.schemaVersion == m->schemaVersion &&
                      info.exporterVersion == m->exporterVersion && info.bytes == text.size();
    check(same,
          "inspectModel agrees with loading " + f + (info.problems.empty() ? std::string() : ": " + info.problems[0]));
  }
}

}  // namespace

// test/library (scripts/generate_library_fixtures.py, from react-native-forest):
// models trained with XGBoost and LightGBM directly, saved in their own
// formats, with what the library's predict, raw scores and leaves were on 60
// rows. Each loads as it is and must give the same: raw scores
// (decisionFunction) within the parity rule, leaves (apply) exactly, and
// predict as the library's (probabilities, classes or values).
// One float32 step (unit in the last place) at |x|.
double float32Ulp(double x) {
  const float f = std::fabs(static_cast<float>(x));
  return static_cast<double>(std::nextafter(f, std::numeric_limits<float>::infinity()) - f);
}

// `otherPlatform`: the expected outputs may come from XGBoost on another
// platform (the committed test/library files come from macOS). XGBoost's
// base margin (logf) and transforms (expf) use the platform's float32 libm,
// and glibc's and Apple's round a few inputs one step apart, so a value
// within two float32 steps passes: at the row's magnitude for raw scores (the
// base margin's step), at the value for outputs. Files generated on the
// platform the tests run on (--library) are held to the parity rule.
void testLibrary(const std::string& dir, bool otherPlatform) {
  std::vector<std::string> cases;
  DIR* d = opendir(dir.c_str());
  if (!d) throw std::runtime_error("cannot open " + dir);
  while (dirent* e = readdir(d)) {
    const std::string name = e->d_name;
    const std::string ext = ".expected.json";
    if (name.size() > ext.size() && name.compare(name.size() - ext.size(), ext.size(), ext) == 0) {
      cases.push_back(dir + "/" + name);
    }
  }
  closedir(d);
  std::sort(cases.begin(), cases.end());
  std::printf("library models (%zu in %s)\n", cases.size(), dir.c_str());
  check(!cases.empty(), "library models found in " + dir);
  const auto matrix = [](const Value& rows, size_t* width) {
    std::vector<double> out;
    *width = rows.size() ? rows.at(0).size() : 0;
    for (size_t r = 0; r < rows.size(); ++r) {
      const Value& row = rows.at(r);
      for (size_t c = 0; c < row.size(); ++c) {
        out.push_back(row.type() == Value::Type::NumberArray || row.at(c).isNumber()
                          ? row.numberAt(c)
                          : std::numeric_limits<double>::quiet_NaN());
      }
    }
    return out;
  };
  for (const auto& path : cases) {
    const std::string text = readFile(path);
    const Value expected = parseJson(text.data(), text.size());
    const std::string name = expected["name"].string();
    std::shared_ptr<Model> m;
    try {
      m = loadModelFile(dir + "/" + expected["model"].string());
    } catch (const std::exception& e) {
      check(false, name + ": " + e.what());
      continue;
    }
    if (const Value* limit = expected.find("iterations")) keepIterations(*m, 0, limit->number());
    size_t nf = 0, rawWidth = 0, leafWidth = 0, predWidth = 0;
    const std::vector<double> X = matrix(expected["input"], &nf);
    const size_t rows = X.size() / std::max<size_t>(nf, 1);
    const std::vector<double> raw = matrix(expected["raw"], &rawWidth);
    const std::vector<double> leaf = matrix(expected["leaf"], &leafWidth);
    const std::vector<double> pred = matrix(expected["predict"], &predWidth);
    check(nf == m->numFeatures(), name + ": takes the model's features");
    if (nf != m->numFeatures()) continue;

    const bool xgboost = expected["format"].string() == "xgboost";
    const auto within = [&](const std::vector<double>& got, const std::vector<double>& want, size_t width,
                            const char* what) {
      const bool raw = std::strcmp(what, "raw scores") == 0;
      bool ok = got.size() == want.size();
      for (size_t i = 0; ok && i < got.size(); ++i) {
        const double scale = m->estimator->magnitude(&X[(i / width) * nf]);
        const double step = float32Ulp(raw ? std::max(std::fabs(want[i]), scale) : want[i]);
        const bool libm = otherPlatform && xgboost && std::fabs(want[i] - got[i]) <= 2 * step;
        if (!closeEnough(want[i], got[i], scale) && !libm) {
          std::printf("    %s row %zu: expected %.17g, got %.17g\n", what, i / width, want[i], got[i]);
          ok = false;
        }
      }
      check(ok, name + ": " + what + " as the library's");
    };
    within(runRows(*m, Method::DecisionFunction, X), raw, rawWidth, "raw scores");
    check(sameValues(runRows(*m, Method::Apply, X), leaf), name + ": leaves as the library's");
    if (m->task == Task::Classification && supports(*m, Method::PredictProba)) {
      std::vector<double> proba = runRows(*m, Method::PredictProba, X);
      if (predWidth == 1) {  // binary: the library predicts p, the second column
        std::vector<double> p;
        for (size_t r = 0; r < rows; ++r) p.push_back(proba[r * 2 + 1]);
        proba = p;
      }
      within(proba, pred, predWidth, "probabilities");
    } else {
      // Classes (multi:softmax, binary:hinge) or values.
      within(runRows(*m, Method::Predict, X), pred, predWidth, "predictions");
    }
  }
}

// `learnkit_test --load a.lk.json ...` only loads the files and reports
// errors. The exporter's tests use it to check that the runtime reads what
// learnkit-export writes.
int loadOnly(int argc, char** argv) {
  int bad = 0;
  for (int i = 2; i < argc; ++i) {
    try {
      auto m = load(readFile(argv[i]));
      std::printf("ok %s: %s, %zu features\n", argv[i], taskName(m->task), m->numFeatures());
    } catch (const std::exception& e) {
      std::printf("error %s: %s\n", argv[i], e.what());
      ++bad;
    }
  }
  return bad == 0 ? 0 : 1;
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

// test/compat/<version>/: files written by each released learnkit-export
// (scripts/generate_compat_files.py), checked as fixtures are, so a runtime
// change that breaks a file apps already ship fails here.
void testCompat(const std::string& dir) {
  std::vector<std::string> versions;
  DIR* d = opendir(dir.c_str());
  if (!d) throw std::runtime_error("cannot open " + dir);
  while (dirent* e = readdir(d)) {
    const std::string name = e->d_name;
    if (!name.empty() && std::isdigit(static_cast<unsigned char>(name[0]))) versions.push_back(name);
  }
  closedir(d);
  std::sort(versions.begin(), versions.end());
  std::printf("compat (%zu exporter versions in %s)\n", versions.size(), dir.c_str());
  check(versions.size() >= 11, "files from every released exporter, 0.1.0 onwards");
  for (const auto& version : versions) {
    const std::string sub = dir + "/" + version;
    for (const auto& f : fixtureFiles(sub)) {
      const auto m = load(readFile(f));
      check(m->exporterVersion == version, f + ": written by learnkit-export " + version);
    }
    testFixtures(sub, false);  // no .expected.json: the runtime's added methods go unchecked here
  }
}

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr,
                 "usage: learnkit_test <test/format dir> [<fixtures dir> [<library dir> [<compat dir>]]] | "
                 "--fixtures <dir> | --library <dir> | --load <file>...\n");
    return 2;
  }
  const std::string first = argv[1];
  if (first == "--load") return loadOnly(argc, argv);
  try {
    if (first == "--fixtures") {
      if (argc < 3) throw std::runtime_error("--fixtures needs a directory");
      testFixtures(argv[2], false);  // files the Python tests export
    } else if (first == "--library") {
      if (argc < 3) throw std::runtime_error("--library needs a directory");
      testLibrary(argv[2], false);
    } else {
      testJson();
      testValidFiles(first);
      testSteps();
      testTrees();
      testCategories();
      testInverse();
      testRunErrors();
      testV014Steps();
      testMultiOutputClassifier();
      testChains();
      testMultilabel();
      testPreprocessing16();
      testProjections17();
      testKernels17();
      testSolvers18();
      testProbabilistic19();
      testGaussianProcess19();
      testOutputCode();
      testErrors();
      testIntegrity();
      testInspect();
      testFiles(first);
      testText(first);
      testFeatureHasher();
      testVectorizer();
      testTfidf();
      testHashing();
      testPacked();
      testBinaryFiles();
      testScore20();
      testNeighbors();
      testLocalOutlierFactor();
      testSvm();
      testMlp();
      testBoosters();
      testCatBoost();
      testNativeModels();
      if (argc >= 3) testFixtures(argv[2], true);
      if (argc >= 4) testLibrary(argv[3], true);
      if (argc >= 5) testCompat(argv[4]);
    }
  } catch (const std::exception& e) {
    std::printf("  FAIL: uncaught exception: %s\n", e.what());
    ++failures;
  }
  std::printf("%d checks, %d failures\n", checks, failures);
  return failures == 0 ? 0 : 1;
}

// Tests for the C++ core: the JSON parser and the model file loader.
//
//   ./learnkit_test test/format
//
// From M1 on this also runs every parity fixture in test/fixtures against the
// outputs scikit-learn recorded for it.
#include <cmath>
#include <cstdio>
#include <fstream>
#include <functional>
#include <sstream>
#include <stdexcept>
#include <string>

#include "JsonValue.h"
#include "Model.h"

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
                const std::string& steps = "[]",
                const std::string& output = "{\"task\": \"regression\", \"methods\": [\"predict\"]}",
                const std::string& extra = "") {
  return "{" + header +
         ", \"exporter_version\": \"0.0.1\", \"sklearn_version\": \"1.10.0\", \"input\": {\"features\": " + features +
         "}, \"steps\": " + steps + ", \"output\": " + output + extra + "}";
}

void testJson() {
  std::printf("json\n");
  const std::string text = R"({"a": [1, 2.5, -3e2], "b": ["x", null, true], "c": {"d": NaN}, "e": "é"})";
  Value v = parseJson(text.data(), text.size());
  check(v["a"].type() == Value::Type::NumberArray && v["a"].size() == 3, "numeric arrays are compact");
  check(v["a"].numberAt(2) == -300, "exponent");
  check(v["b"].at(1).isNull() && v["b"].at(2).isNumber(), "mixed array");
  check(std::isnan(v["c"]["d"].number()), "NaN token");
  check(v["e"].string() == "\xc3\xa9", "unicode escape");
  const std::string asString = R"({"n": "5"})";
  throwsWith([&] { parseJson(asString.data(), asString.size())["n"].number(); }, "not a number",
             "strings are not numbers");
  const std::string bad = R"({"a": [1, 2})";
  throwsWith([&] { parseJson(bad.data(), bad.size()); }, "", "malformed JSON throws");
}

void testValidFiles(const std::string& dir) {
  std::printf("valid files\n");
  auto reg = load(readFile(dir + "/regression_minimal.lk.json"));
  check(reg->schemaVersion == 1, "schema_version");
  check(reg->sklearnVersion == "1.10.0" && reg->exporterVersion == "0.0.1", "versions");
  check(reg->task == Task::Regression, "regression task");
  check(reg->numFeatures() == 2 && reg->features[1].name == "monthly_spend", "features");
  check(reg->classes.empty() && !reg->hasSample, "no classes, no sample");
  check(reg->methods.size() == 1 && reg->methods[0] == "predict", "methods");

  auto clf = load(readFile(dir + "/classifier_with_sample.lk.json"));
  check(clf->task == Task::Classification, "classification task");
  check(clf->classes.size() == 2 && !clf->classes[0].isNumber && clf->classes[1].text == "churn", "string classes");
  check(clf->features[1].type == FeatureType::Category, "category feature");
  check(clf->hasSample, "sample");

  auto numeric =
      load(doc("\"format\": \"learnkit\", \"schema_version\": 1", "[{\"name\": \"x\", \"type\": \"number\"}]", "[]",
               "{\"task\": \"classification\", \"classes\": [0, 1, 2], \"methods\": [\"predict\"]}"));
  check(numeric->classes.size() == 3 && numeric->classes[2].isNumber && numeric->classes[2].number == 2,
        "numeric classes");
}

void testErrors() {
  std::printf("errors\n");
  throwsWith([] { load(""); }, "empty", "empty file");
  throwsWith([] { load("[1, 2]"); }, "JSON object", "not an object");
  throwsWith([] { load(doc("\"format\": \"onnx\", \"schema_version\": 1")); }, "not a learnkit model file",
             "wrong format");
  throwsWith([] { load(doc("\"format\": \"learnkit\", \"schema_version\": 2")); }, "upgrade react-native-learnkit",
             "newer schema");
  throwsWith([] { load(doc("\"format\": \"learnkit\", \"schema_version\": 1.5")); }, "positive integer",
             "fractional schema");
  throwsWith([] { load(doc("\"format\": \"learnkit\"")); }, "missing 'schema_version'", "missing schema");
  throwsWith([] { load(doc("\"format\": \"learnkit\", \"schema_version\": 1", "[]")); }, "must not be empty",
             "no features");
  throwsWith(
      [] {
        load(doc("\"format\": \"learnkit\", \"schema_version\": 1",
                 "[{\"name\": \"x\", \"type\": \"number\"}, {\"name\": \"x\", \"type\": \"number\"}]"));
      },
      "duplicate feature name 'x'", "duplicate feature");
  throwsWith(
      [] { load(doc("\"format\": \"learnkit\", \"schema_version\": 1", "[{\"name\": \"x\", \"type\": \"text\"}]")); },
      "input.features[0].type", "bad feature type");
  throwsWith(
      [] {
        load(doc("\"format\": \"learnkit\", \"schema_version\": 1", "[{\"name\": \"x\", \"type\": \"number\"}]",
                 "[{\"type\": \"StandardScaler\"}]"));
      },
      "step 0 (StandardScaler) is not supported", "unsupported step");
  throwsWith(
      [] {
        load(doc("\"format\": \"learnkit\", \"schema_version\": 1", "[{\"name\": \"x\", \"type\": \"number\"}]", "[]",
                 "{\"task\": \"classification\", \"classes\": [\"a\"], \"methods\": [\"predict\"]}"));
      },
      "at least two classes", "one class");
  throwsWith(
      [] {
        load(doc("\"format\": \"learnkit\", \"schema_version\": 1", "[{\"name\": \"x\", \"type\": \"number\"}]", "[]",
                 "{\"task\": \"regression\", \"classes\": [1, 2], \"methods\": [\"predict\"]}"));
      },
      "only allowed when output.task is classification", "classes on a regressor");
  throwsWith(
      [] {
        load(doc("\"format\": \"learnkit\", \"schema_version\": 1", "[{\"name\": \"x\", \"type\": \"number\"}]", "[]",
                 "{\"task\": \"regression\", \"methods\": [\"fit\"]}"));
      },
      "unknown method 'fit'", "unknown method");
  throwsWith(
      [] {
        load(doc("\"format\": \"learnkit\", \"schema_version\": 1", "[{\"name\": \"x\", \"type\": \"number\"}]", "[]",
                 "{\"task\": \"clustering\", \"methods\": [\"predict\"]}"));
      },
      "'output.task' must be one of", "unknown task");
  throwsWith(
      [] {
        load(doc("\"format\": \"learnkit\", \"schema_version\": 1", "[{\"name\": \"x\", \"type\": \"number\"}]", "[]",
                 "{\"task\": \"regression\", \"methods\": [\"predict\"]}",
                 ", \"sample\": {\"inputs\": [{\"x\": 1}], \"outputs\": {\"predict\": [1, 2]}}"));
      },
      "one entry per sample input", "sample length");
}

}  // namespace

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

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: learnkit_test <test/format dir> | --load <file.lk.json>...\n");
    return 2;
  }
  if (std::string(argv[1]) == "--load") return loadOnly(argc, argv);
  try {
    testJson();
    testValidFiles(argv[1]);
    testErrors();
  } catch (const std::exception& e) {
    std::printf("  FAIL: uncaught exception: %s\n", e.what());
    ++failures;
  }
  std::printf("%d checks, %d failures\n", checks, failures);
  return failures == 0 ? 0 : 1;
}

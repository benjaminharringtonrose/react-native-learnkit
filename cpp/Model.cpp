#include "Model.h"

#include <cmath>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_set>

#include "Inference.h"
#include "JsonValue.h"

namespace learnkit {

namespace {

[[noreturn]] void fail(const std::string& msg) {
  throw std::runtime_error(msg);
}

const Value& require(const Value& obj, const char* key, std::string_view path) {
  const Value* v = obj.find(key);
  if (!v) fail("model file is missing '" + std::string(path) + key + "'");
  return *v;
}

const Value& requireObject(const Value& obj, const char* key, std::string_view path) {
  const Value& v = require(obj, key, path);
  if (!v.isObject()) fail("'" + std::string(path) + key + "' must be an object");
  return v;
}

const Value& requireArray(const Value& obj, const char* key, std::string_view path) {
  const Value& v = require(obj, key, path);
  if (!v.isArray()) fail("'" + std::string(path) + key + "' must be an array");
  return v;
}

const std::string& requireString(const Value& obj, const char* key, std::string_view path) {
  const Value& v = require(obj, key, path);
  if (!v.isString()) fail("'" + std::string(path) + key + "' must be a string");
  return v.string();
}

// Elements of a mixed array, including numeric ones stored compactly.
bool elementIsObject(const Value& arr, size_t i) {
  return arr.type() == Value::Type::Array && arr.at(i).isObject();
}

const std::unordered_set<std::string>& knownMethods() {
  static const std::unordered_set<std::string> methods = {"predict",   "predict_proba", "decision_function",
                                                          "transform", "score_samples", "apply"};
  return methods;
}

// ---------------------------------------------------------------------------
// Step registry: every step kind the runtime runs. Register a new kind here
// and in the exporter (python/learnkit_export/_steps.py), and list it in
// docs/supported-models.md.
// ---------------------------------------------------------------------------

using TransformerFactory = std::unique_ptr<Transformer> (*)(const Value&, size_t, const std::string&);
using EstimatorFactory = std::unique_ptr<Estimator> (*)(const Value&, size_t, const std::string&, size_t);

enum class Role { Transformer, Regressor, Classifier };

struct StepKind {
  const char* type;
  Role role;
  TransformerFactory transformer;
  EstimatorFactory estimator;
};

const std::vector<StepKind>& stepKinds() {
  static const std::vector<StepKind> kinds = {
      {"StandardScaler", Role::Transformer, makeStandardScaler, nullptr},
      {"MinMaxScaler", Role::Transformer, makeMinMaxScaler, nullptr},
      {"MaxAbsScaler", Role::Transformer, makeMaxAbsScaler, nullptr},
      {"RobustScaler", Role::Transformer, makeRobustScaler, nullptr},
      {"SimpleImputer", Role::Transformer, makeSimpleImputer, nullptr},
      {"LinearRegression", Role::Regressor, nullptr, makeLinearRegressor},
      {"Ridge", Role::Regressor, nullptr, makeLinearRegressor},
      {"Lasso", Role::Regressor, nullptr, makeLinearRegressor},
      {"ElasticNet", Role::Regressor, nullptr, makeLinearRegressor},
      {"SGDRegressor", Role::Regressor, nullptr, makeLinearRegressor},
      {"LogisticRegression", Role::Classifier, nullptr, makeLinearClassifier},
      {"SGDClassifier", Role::Classifier, nullptr, makeLinearClassifier},
      {"LinearSVC", Role::Classifier, nullptr, makeLinearClassifier},
  };
  return kinds;
}

const StepKind* findStepKind(const std::string& type) {
  for (const auto& k : stepKinds()) {
    if (type == k.type) return &k;
  }
  return nullptr;
}

Task parseTask(const std::string& s) {
  if (s == "classification") return Task::Classification;
  if (s == "regression") return Task::Regression;
  if (s == "anomaly_detection") return Task::AnomalyDetection;
  if (s == "transform") return Task::Transform;
  fail("'output.task' must be one of classification, regression, anomaly_detection, transform (got '" + s + "')");
}

void readHeader(const Value& root, Model& m) {
  const Value* format = root.find("format");
  if (!format || !format->isString() || format->string() != "learnkit") {
    fail("not a learnkit model file (expected \"format\": \"learnkit\"); export it with learnkit-export");
  }
  const Value& version = require(root, "schema_version", "");
  if (version.type() != Value::Type::Number || version.number() != std::floor(version.number()) ||
      version.number() < 1) {
    fail("'schema_version' must be a positive integer");
  }
  m.schemaVersion = static_cast<int>(version.number());
  if (m.schemaVersion > kSchemaVersion) {
    fail("model file has schema_version " + std::to_string(m.schemaVersion) + " but this runtime reads up to " +
         std::to_string(kSchemaVersion) + "; upgrade react-native-learnkit or export with an older learnkit-export");
  }
  m.exporterVersion = requireString(root, "exporter_version", "");
  m.sklearnVersion = requireString(root, "sklearn_version", "");
}

void readInput(const Value& root, Model& m) {
  const Value& input = requireObject(root, "input", "");
  const Value& features = requireArray(input, "features", "input.");
  if (features.size() == 0) fail("'input.features' must not be empty");
  std::unordered_set<std::string> seen;
  for (size_t i = 0; i < features.size(); ++i) {
    const std::string path = "input.features[" + std::to_string(i) + "].";
    if (!elementIsObject(features, i)) fail("'input.features[" + std::to_string(i) + "]' must be an object");
    const Value& f = features.at(i);
    Feature feature;
    feature.name = requireString(f, "name", path);
    if (feature.name.empty()) fail("'" + path + "name' must not be empty");
    if (!seen.insert(feature.name).second) fail("duplicate feature name '" + feature.name + "'");
    const std::string& type = requireString(f, "type", path);
    if (type == "number") {
      feature.type = FeatureType::Number;
    } else if (type == "category") {
      // Category inputs arrive with the encoders (M3).
      fail("input feature '" + feature.name +
           "' is a category, which needs an encoder step that this version of react-native-learnkit doesn't "
           "support yet; see docs/supported-models.md");
    } else {
      fail("'" + path + "type' must be 'number' or 'category' (got '" + type + "')");
    }
    m.features.push_back(std::move(feature));
  }
}

// Builds the pipeline. Runs after readOutput: classifiers need the classes.
void readSteps(const Value& root, Model& m) {
  const Value& steps = requireArray(root, "steps", "");
  if (steps.size() == 0) fail("'steps' must not be empty");
  std::vector<std::string> names;
  for (const auto& f : m.features) names.push_back(f.name);
  size_t width = m.numFeatures();
  for (size_t i = 0; i < steps.size(); ++i) {
    const std::string index = std::to_string(i);
    const std::string path = "steps[" + index + "].";
    if (!elementIsObject(steps, i)) fail("'steps[" + index + "]' must be an object");
    const Value& json = steps.at(i);
    Step step;
    step.type = requireString(json, "type", path);
    const StepKind* kind = findStepKind(step.type);
    if (!kind) {
      fail("step " + index + " (" + step.type +
           ") is not supported by this version of react-native-learnkit; see docs/supported-models.md");
    }
    if (m.estimator) {
      fail("step " + index + " (" + step.type + ") comes after the final estimator (" + m.steps.back().type + ")");
    }
    m.stepInputNames.push_back(names);
    if (kind->role == Role::Transformer) {
      auto t = kind->transformer(json, width, path);
      names = t->outputNames(names);
      width = t->outputWidth();
      m.transformers.push_back(std::move(t));
    } else {
      const bool classifier = kind->role == Role::Classifier;
      if (classifier != (m.task == Task::Classification)) {
        fail("step " + index + " (" + step.type + ") is a " + (classifier ? "classifier" : "regressor") +
             " but 'output.task' is " + taskName(m.task));
      }
      m.estimator = kind->estimator(json, width, path, m.classes.size());
    }
    m.steps.push_back(std::move(step));
  }
  if (!m.estimator && m.task != Task::Transform) {
    fail("'output.task' is " + std::string(taskName(m.task)) + " but the pipeline has no final estimator");
  }
}

// Every method the file declares must be one the runtime computes.
void checkMethods(const Model& m) {
  for (const auto& name : m.methods) {
    Method method;
    if (!methodFromName(name, &method) || !supports(m, method)) {
      fail("'output.methods' lists '" + name + "', which this version of react-native-learnkit can't compute for " +
           "this model");
    }
  }
}

void readOutput(const Value& root, Model& m) {
  const Value& output = requireObject(root, "output", "");
  m.task = parseTask(requireString(output, "task", "output."));

  const Value* classes = output.find("classes");
  if (m.task == Task::Classification) {
    if (!classes || !classes->isArray() || classes->size() < 2) {
      fail("'output.classes' must list at least two classes for a classifier");
    }
    for (size_t i = 0; i < classes->size(); ++i) {
      Label label;
      if (classes->type() == Value::Type::NumberArray || classes->at(i).isNumber()) {
        label.isNumber = true;
        label.number = classes->numberAt(i);
      } else if (classes->at(i).isString()) {
        label.text = classes->at(i).string();
      } else {
        fail("'output.classes[" + std::to_string(i) + "]' must be a string or a number");
      }
      m.classes.push_back(std::move(label));
    }
  } else if (classes) {
    fail("'output.classes' is only allowed when output.task is classification");
  }

  const Value& methods = requireArray(output, "methods", "output.");
  if (methods.size() == 0) fail("'output.methods' must not be empty");
  for (size_t i = 0; i < methods.size(); ++i) {
    if (methods.type() != Value::Type::Array || !methods.at(i).isString()) {
      fail("'output.methods[" + std::to_string(i) + "]' must be a string");
    }
    const std::string& name = methods.at(i).string();
    if (!knownMethods().count(name)) fail("'output.methods' has unknown method '" + name + "'");
    m.methods.push_back(name);
  }
}

bool sameLabel(const Label& a, const Value& v) {
  if (a.isNumber) return v.type() == Value::Type::Number && v.number() == a.number;
  return v.isString() && v.string() == a.text;
}

// A number, or null for NaN (the file is strict JSON, which has no NaN).
bool readNumber(const Value& v, double* out) {
  if (v.type() == Value::Type::Number) {
    *out = v.number();
    return true;
  }
  if (v.isNull()) {
    *out = std::nan("");
    return true;
  }
  return false;
}

// One row of a sample output: `width` numbers, or a bare number when width is
// 1 and sklearn returns a 1-D array (predict, binary decision_function).
void readSampleRow(const Value& entry, const std::string& path, size_t width, bool flat, std::vector<double>& out) {
  double d = 0;
  if (flat) {
    if (!readNumber(entry, &d)) fail("'" + path + "' must be a number or null");
    out.push_back(d);
    return;
  }
  if (!entry.isArray() || entry.size() != width) {
    fail("'" + path + "' must be an array of " + std::to_string(width) + " numbers");
  }
  for (size_t k = 0; k < width; ++k) {
    if (entry.type() == Value::Type::NumberArray) {
      d = entry.numberAt(k);
    } else if (!readNumber(entry.at(k), &d)) {
      fail("'" + path + "[" + std::to_string(k) + "]' must be a number or null");
    }
    out.push_back(d);
  }
}

void readSample(const Value& root, Model& m) {
  const Value* sample = root.find("sample");
  if (!sample || sample->isNull()) return;
  if (!sample->isObject()) fail("'sample' must be an object");
  const Value& inputs = requireArray(*sample, "inputs", "sample.");
  const Value& outputs = requireObject(*sample, "outputs", "sample.");
  const size_t rows = inputs.size();
  Sample& s = m.sample;
  s.rows = rows;
  s.inputs.reserve(rows * m.numFeatures());
  for (size_t r = 0; r < rows; ++r) {
    const std::string path = "sample.inputs[" + std::to_string(r) + "]";
    if (!elementIsObject(inputs, r)) fail("'" + path + "' must be an object");
    const Value& row = inputs.at(r);
    for (const auto& f : m.features) {
      const Value* v = row.find(f.name);
      if (!v) fail("'" + path + "' has no '" + f.name + "'");
      if (v->isNull()) {
        s.inputs.push_back(std::nan(""));
      } else if (v->type() == Value::Type::Number) {
        s.inputs.push_back(v->number());
      } else {
        fail("'" + path + "." + f.name + "' must be a number or null");
      }
    }
  }

  for (const auto& kv : outputs.members()) {
    const std::string& name = kv.first;
    const Value& values = kv.second;
    if (!knownMethods().count(name)) fail("'sample.outputs' has unknown method '" + name + "'");
    bool declared = false;
    for (const auto& d : m.methods) declared = declared || d == name;
    if (!declared) fail("'sample.outputs." + name + "' is not one of 'output.methods'");
    if (!values.isArray() || values.size() != rows) {
      fail("'sample.outputs." + name + "' must have one entry per sample input");
    }
    SampleOutput out;
    methodFromName(name, &out.method);  // checkMethods() already accepted it
    out.width = outputWidth(m, out.method);
    out.values.reserve(rows * out.width);
    const bool flat = out.method == Method::Predict || (out.method == Method::DecisionFunction && out.width == 1);
    for (size_t r = 0; r < rows; ++r) {
      const std::string path = "sample.outputs." + name + "[" + std::to_string(r) + "]";
      if (out.method == Method::Predict && m.task == Task::Classification) {
        const Value* entry = values.type() == Value::Type::Array ? &values.at(r) : nullptr;
        double index = -1;
        for (size_t c = 0; c < m.classes.size(); ++c) {
          const bool match = entry ? sameLabel(m.classes[c], *entry)
                                   : (m.classes[c].isNumber && m.classes[c].number == values.numberAt(r));
          if (match) {
            index = static_cast<double>(c);
            break;
          }
        }
        if (index < 0) fail("'" + path + "' is not one of 'output.classes'");
        out.values.push_back(index);
      } else if (values.type() == Value::Type::NumberArray) {
        if (!flat) fail("'" + path + "' must be an array of " + std::to_string(out.width) + " numbers");
        out.values.push_back(values.numberAt(r));
      } else {
        readSampleRow(values.at(r), path, out.width, flat, out.values);
      }
    }
    s.outputs.push_back(std::move(out));
  }
  m.hasSample = true;
}

}  // namespace

const char* taskName(Task t) {
  switch (t) {
    case Task::Classification:
      return "classification";
    case Task::Regression:
      return "regression";
    case Task::AnomalyDetection:
      return "anomaly_detection";
    case Task::Transform:
      return "transform";
  }
  return "unknown";
}

const char* featureTypeName(FeatureType t) {
  return t == FeatureType::Category ? "category" : "number";
}

const std::vector<std::string>& supportedSteps() {
  static const std::vector<std::string> steps = [] {
    std::vector<std::string> names;
    for (const auto& k : stepKinds()) names.push_back(k.type);
    return names;
  }();
  return steps;
}

std::shared_ptr<Model> loadModel(const char* data, size_t size) {
  if (size == 0) fail("model file is empty");
  const Value root = parseJson(data, size);
  if (!root.isObject()) fail("model file must be a JSON object");
  auto m = std::make_shared<Model>();
  readHeader(root, *m);
  readInput(root, *m);
  readOutput(root, *m);
  readSteps(root, *m);
  checkMethods(*m);
  readSample(root, *m);
  return m;
}

}  // namespace learnkit

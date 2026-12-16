#include "Model.h"

#include <cmath>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_set>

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
      feature.type = FeatureType::Category;
    } else {
      fail("'" + path + "type' must be 'number' or 'category' (got '" + type + "')");
    }
    m.features.push_back(std::move(feature));
  }
}

void readSteps(const Value& root, Model& m) {
  const Value& steps = requireArray(root, "steps", "");
  const auto& supported = supportedSteps();
  for (size_t i = 0; i < steps.size(); ++i) {
    const std::string index = std::to_string(i);
    if (!elementIsObject(steps, i)) fail("'steps[" + index + "]' must be an object");
    Step step;
    step.type = requireString(steps.at(i), "type", "steps[" + index + "].");
    bool known = false;
    for (const auto& s : supported) known = known || s == step.type;
    if (!known) {
      fail("step " + index + " (" + step.type +
           ") is not supported by this version of react-native-learnkit; see docs/supported-models.md");
    }
    m.steps.push_back(std::move(step));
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

void readSample(const Value& root, Model& m) {
  const Value* sample = root.find("sample");
  if (!sample || sample->isNull()) return;
  if (!sample->isObject()) fail("'sample' must be an object");
  const Value& inputs = requireArray(*sample, "inputs", "sample.");
  const Value& outputs = requireObject(*sample, "outputs", "sample.");
  for (const auto& kv : outputs.members()) {
    if (!knownMethods().count(kv.first)) fail("'sample.outputs' has unknown method '" + kv.first + "'");
    if (!kv.second.isArray() || kv.second.size() != inputs.size()) {
      fail("'sample.outputs." + kv.first + "' must have one entry per sample input");
    }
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
  // Filled in from M1 on (docs/supported-models.md lists the plan).
  static const std::vector<std::string> steps;
  return steps;
}

std::shared_ptr<Model> loadModel(const char* data, size_t size) {
  if (size == 0) fail("model file is empty");
  const Value root = parseJson(data, size);
  if (!root.isObject()) fail("model file must be a JSON object");
  auto m = std::make_shared<Model>();
  readHeader(root, *m);
  readInput(root, *m);
  readSteps(root, *m);
  readOutput(root, *m);
  readSample(root, *m);
  return m;
}

}  // namespace learnkit

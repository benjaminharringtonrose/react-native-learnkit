// learnkit::Model: a parsed and validated .lk.json model file.
//
// The file format is specified in docs/model-format.md. This header is the C++
// side of that spec: loadModel() checks every field it reads and throws
// std::runtime_error with a message that names the offending field.
//
// M0 status: the loader reads and validates the header, the input schema, the
// output description and the list of steps. No step kinds are registered yet,
// so a file with any step is refused with an "unsupported step" error. M1 adds
// the first transformers and estimators, and the predict methods.
//
// Core files are C++17 (test/cpp builds them that way); only the JSI layer may
// use C++20.
#pragma once

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

namespace learnkit {

// The schema_version this runtime reads. Bump together with the exporter's
// SCHEMA_VERSION (python/learnkit_export/_format.py) and docs/model-format.md.
constexpr int kSchemaVersion = 1;

enum class FeatureType { Number, Category };

struct Feature {
  std::string name;
  FeatureType type = FeatureType::Number;
};

enum class Task { Classification, Regression, AnomalyDetection, Transform };

// A class label as sklearn stores it in classes_: a string or a number.
struct Label {
  bool isNumber = false;
  double number = 0;
  std::string text;
};

// One pipeline step, as written by the exporter. M1 adds the fitted
// parameters; for now only the sklearn class name is kept.
struct Step {
  std::string type;
};

struct Model {
  int schemaVersion = 0;
  std::string exporterVersion;
  std::string sklearnVersion;

  std::vector<Feature> features;
  std::vector<Step> steps;

  Task task = Task::Regression;
  std::vector<Label> classes;        // classification only
  std::vector<std::string> methods;  // sklearn method names, e.g. "predict_proba"
  bool hasSample = false;            // a parity sample is embedded

  size_t numFeatures() const { return features.size(); }
};

const char* taskName(Task t);
const char* featureTypeName(FeatureType t);

// Parses and validates a .lk.json document. Throws std::runtime_error.
std::shared_ptr<Model> loadModel(const char* data, size_t size);

// The step kinds this runtime can run (sklearn class names). Empty in M0.
const std::vector<std::string>& supportedSteps();

}  // namespace learnkit

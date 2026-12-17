// What a model file is, without loading it: its header, task, methods and
// steps, and whether this runtime can run it. Skips the large arrays
// (trees, coefficients, the sample) without parsing them, so it is much
// cheaper than loading.
//
// Core file: C++17.
#pragma once

#include <cstddef>
#include <string>
#include <vector>

namespace learnkit {

struct ModelInfo {
  size_t bytes = 0;
  int schemaVersion = 0;  // 0 when missing or not a whole number
  std::string exporterVersion;
  std::string sklearnVersion;
  std::string task;
  std::vector<std::string> methods;
  std::vector<std::string> steps;             // the pipeline's step types, in order
  std::vector<std::string> unsupportedSteps;  // step types (nested ones too) this runtime lacks
  size_t numFeatures = 0;
  bool hasSample = false;
  std::string metadata;  // JSON text, "" when absent
  // Why this runtime can't load the file; empty when it should. A file with
  // no problems here can still fail to load if its contents are invalid.
  std::vector<std::string> problems;
  bool supported() const { return problems.empty(); }
};

// Never throws for the file's content: what is wrong goes in `problems`.
ModelInfo inspectModel(const char* data, size_t size);

// Reads the file at `pathOrUri` (as loadModelFile does). Throws
// std::runtime_error when the file can't be read.
ModelInfo inspectModelFile(const std::string& pathOrUri);

}  // namespace learnkit

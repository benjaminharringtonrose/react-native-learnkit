// Running a loaded model: predict, predict_proba, decision_function and
// transform over a batch of rows, and the parity self-test.
//
// Input is a row-major matrix of numFeatures() doubles per row, NaN for a
// missing value. Every method fills a row-major output of
// outputWidth(model, method) doubles per row. Rows are computed one at a time
// by the same code whatever the batch size, so results are bit-identical
// across single-row, batch and async calls.
//
// Core file: C++17.
#pragma once

#include <cstddef>
#include <string>
#include <vector>

#include "Model.h"

namespace learnkit {

// Whether the model computes `m` (scikit-learn would have the method).
bool supports(const Model& model, Method m);

// Values per row that `m` writes: 1 for predict (the class index for a
// classifier, the value for a regressor), one per class for predict_proba,
// the decision width for decision_function (1 for binary classifiers), the
// pipeline's output columns for transform.
size_t outputWidth(const Model& model, Method m);

// Computes `m` for `rows` rows of `X` into `out`. Throws std::runtime_error,
// naming the row and feature, on an infinite value or a missing value that
// reaches a step that doesn't accept one.
void run(const Model& model, Method m, const double* X, size_t rows, double* out);

// Parity tolerances (docs/model-format.md, "Parity"): a value matches when
// |expected - actual| <= kRelTol * max(|expected|, |actual|) + kAbsTol * scale,
// where scale is the estimator's magnitude() for the row (1 for transforms).
constexpr double kRelTol = 1e-9;
constexpr double kAbsTol = 1e-12;
bool closeEnough(double expected, double actual, double scale);

struct SelfTestFailure {
  std::string method;  // sklearn name
  size_t row = 0;
  size_t column = 0;
  double expected = 0;  // class index for a classifier's predict
  double actual = 0;
};

struct SelfTestResult {
  bool passed = false;
  size_t rows = 0;                   // sample rows
  size_t values = 0;                 // values compared
  std::vector<std::string> methods;  // methods compared
  size_t failureCount = 0;
  std::vector<SelfTestFailure> failures;  // the first kMaxReportedFailures
};

constexpr size_t kMaxReportedFailures = 10;

// Runs the embedded parity sample through the model and compares every
// output with what scikit-learn gave. A classifier's predicted label may
// differ from sklearn's only where the decision values are tied within the
// tolerance. Throws if the model has no sample.
SelfTestResult selfTest(const Model& model);

}  // namespace learnkit

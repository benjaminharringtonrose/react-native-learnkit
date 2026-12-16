// Fitted pipeline steps: the transformers and final estimators the runtime
// runs, built from the "steps" entries of a .lk.json file.
//
// Every step works on one row at a time, so a row's result never depends on
// the batch it arrives in: single-row, batch, typed-array, object-row and
// async calls give bit-identical results. The arithmetic follows
// scikit-learn's own, operation by operation (docs/model-format.md lists each
// step's parameters and formula).
//
// Core file: C++17.
#pragma once

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

namespace learnkit {

class Value;

// The scikit-learn methods the runtime computes.
enum class Method { Predict, PredictProba, DecisionFunction, Transform, ScoreSamples, Apply };

// scikit-learn's name for `m`, e.g. "predict_proba".
const char* methodName(Method m);
// Reads a scikit-learn method name. Returns false for names the runtime
// doesn't compute (including valid ones from later milestones, like "apply").
bool methodFromName(const std::string& name, Method* out);

// A fitted transformer: maps a row of inputWidth() values to outputWidth().
class Transformer {
 public:
  virtual ~Transformer() = default;
  size_t inputWidth() const { return nIn_; }
  size_t outputWidth() const { return nOut_; }
  // Whether NaN (a missing value) may reach this step, as in scikit-learn.
  virtual bool acceptsMissing() const { return true; }
  // `in` and `out` do not overlap.
  virtual void transform(const double* in, double* out) const = 0;
  // Names of the output columns, given the input names (for error messages).
  virtual std::vector<std::string> outputNames(const std::vector<std::string>& in) const { return in; }

 protected:
  size_t nIn_ = 0;
  size_t nOut_ = 0;
};

// The final estimator of a pipeline.
class Estimator {
 public:
  virtual ~Estimator() = default;
  size_t inputWidth() const { return nIn_; }
  virtual bool isClassifier() const = 0;
  virtual bool acceptsMissing() const { return false; }
  // Whether infinite values may reach this step (sklearn's
  // ensure_all_finite=False).
  virtual bool acceptsInfinite() const { return false; }
  // Whether sklearn casts the input to float32 first (the tree models). The
  // runtime then rounds each value to float32 before compute() sees it.
  virtual bool float32Input() const { return false; }
  virtual bool supports(Method m) const = 0;
  // Values per row that `m` writes.
  virtual size_t width(Method m) const = 0;
  // Computes `m` for one row. Predict on a classifier writes the index of the
  // class in classes_.
  virtual void compute(Method m, const double* x, double* out) const = 0;
  // The size of the terms summed for row `x` (for a linear model,
  // max over outputs of |intercept| + sum |coef * x|). Parity tolerances scale
  // with it, since the summation order is all that differs from sklearn.
  virtual double magnitude(const double* x) const = 0;

 protected:
  size_t nIn_ = 0;
};

// Factories, one per step kind. Each reads the step's parameters from `json`
// (one element of "steps"), checks them against `width`, the number of
// columns the step receives, and throws std::runtime_error naming the field
// at fault. `path` is the step's location for messages, e.g. "steps[1].".
// The registry that maps sklearn class names to these is in Model.cpp.
std::unique_ptr<Transformer> makeStandardScaler(const Value& json, size_t width, const std::string& path);
std::unique_ptr<Transformer> makeMinMaxScaler(const Value& json, size_t width, const std::string& path);
std::unique_ptr<Transformer> makeMaxAbsScaler(const Value& json, size_t width, const std::string& path);
std::unique_ptr<Transformer> makeRobustScaler(const Value& json, size_t width, const std::string& path);
std::unique_ptr<Transformer> makeSimpleImputer(const Value& json, size_t width, const std::string& path);

// Linear regressors: LinearRegression, Ridge, Lasso, ElasticNet, SGDRegressor.
std::unique_ptr<Estimator> makeLinearRegressor(const Value& json, size_t width, const std::string& path,
                                               size_t numClasses);
// Linear classifiers: LogisticRegression, SGDClassifier, LinearSVC.
std::unique_ptr<Estimator> makeLinearClassifier(const Value& json, size_t width, const std::string& path,
                                                size_t numClasses);

// Trees (Trees.cpp). Classifier factories take the number of classes; the
// regressors and IsolationForest are passed 0.
// DecisionTree*, RandomForest*, ExtraTrees*: the average of the trees.
std::unique_ptr<Estimator> makeForestClassifier(const Value& json, size_t width, const std::string& path,
                                                size_t numClasses);
std::unique_ptr<Estimator> makeForestRegressor(const Value& json, size_t width, const std::string& path,
                                               size_t numClasses);
// GradientBoosting*: init + learning_rate * the sum of the stages.
std::unique_ptr<Estimator> makeGradientBoostingClassifier(const Value& json, size_t width, const std::string& path,
                                                          size_t numClasses);
std::unique_ptr<Estimator> makeGradientBoostingRegressor(const Value& json, size_t width, const std::string& path,
                                                         size_t numClasses);
// HistGradientBoosting*: baseline + the sum of the iterations.
std::unique_ptr<Estimator> makeHistGradientBoostingClassifier(const Value& json, size_t width, const std::string& path,
                                                              size_t numClasses);
std::unique_ptr<Estimator> makeHistGradientBoostingRegressor(const Value& json, size_t width, const std::string& path,
                                                             size_t numClasses);
std::unique_ptr<Estimator> makeIsolationForest(const Value& json, size_t width, const std::string& path,
                                               size_t numClasses);

}  // namespace learnkit

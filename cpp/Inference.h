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
#include <functional>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "Model.h"

namespace learnkit {

// Whether the model computes `m` (scikit-learn would have the method).
bool supports(const Model& model, Method m);

// Values per row that `m` reads: the model's features, or for
// inverse_transform, transform's output columns.
size_t inputWidth(const Model& model, Method m);

// Values per row that `m` writes: 1 for predict (the class index for a
// classifier, the value for a regressor), one per class for predict_proba,
// the decision width for decision_function (1 for binary classifiers), the
// pipeline's output columns for transform, the features for
// inverse_transform (a category feature's value as a string id).
size_t outputWidth(const Model& model, Method m);

// transform's output columns: their names and kinds. A pipeline of
// transformers gives its last step's; a clusterer gives its distances
// (numbers). Empty when the model has no transform.
std::vector<std::string> transformNames(const Model& model);
std::vector<ColumnKind> transformKinds(const Model& model);

// Computes `m` for `rows` rows of `X` into `out`. Throws std::runtime_error,
// naming the row and feature, on an infinite value or a missing value that
// reaches a step that doesn't accept one.
// `strings` are the call's input strings (RowStrings), which text features
// need; without them only the model's own strings can be read.
void run(const Model& model, Method m, const double* X, size_t rows, double* out, const CallStrings* strings = nullptr);

// scikit-learn's score(X, y, sample_weight) for `rows` rows of X (0.20),
// as model.score says (Model::score): accuracy, R^2, a GLM's D^2, -inertia,
// the mean or sum of score_samples, or a covariance estimator's
// log-likelihood. `y` holds model.targets values per row (a classifier's
// class indices, -1 for a label it doesn't know), and is ignored (may be
// null) where scikit-learn's score takes no y. `weights` (one per row, or
// null) are sample_weight, for the scores that take it. Throws on a model
// without score, bad targets or weights, and what run() throws.
double score(const Model& model, const double* X, size_t rows, const double* y, const double* weights,
             const CallStrings* strings = nullptr);
// Whether model's score reads y, and whether it takes sample weights.
bool scoreTakesTargets(const Model& model);
bool scoreTakesWeights(const Model& model);

class WorkerPool;

// For a ragged method (isRagged(), as RadiusNeighbors): each row at its own
// length (raggedLength()), one after another. With `pool`, the rows are
// split as in runParallel(), and the output is the same.
std::vector<double> runRagged(const Model& model, Method m, const double* X, size_t rows,
                              const CallStrings* strings = nullptr, WorkerPool* pool = nullptr);

// For a packed method (isPacked()): a ragged method's rows as runRagged()
// gives them, or PredictCov's value for every pair of the rows (row i's
// with row j's at (i * rows + j) * width), which depend on each other and
// so can't come from run().
std::vector<double> runPacked(const Model& model, Method m, const double* X, size_t rows,
                              const CallStrings* strings = nullptr, WorkerPool* pool = nullptr);

// A fixed set of worker threads shared by every async call, so that however
// many calls run at once, at most size() threads compute.
class WorkerPool {
 public:
  // Starts up to `threads` workers (fewer if the system refuses some).
  explicit WorkerPool(size_t threads);
  ~WorkerPool();
  WorkerPool(const WorkerPool&) = delete;
  WorkerPool& operator=(const WorkerPool&) = delete;

  size_t size() const { return workers_.size(); }

  // Runs fn(0) ... fn(tasks - 1) on the workers and waits for all of them.
  // fn must not throw. Runs on the calling thread when the pool has no
  // workers.
  void run(size_t tasks, const std::function<void(size_t)>& fn);

 private:
  struct Shared;
  std::shared_ptr<Shared> shared_;
  std::vector<std::thread> workers_;
};

// Fewest rows worth a range of their own in runParallel().
constexpr size_t kMinRowsPerThread = 1000;

// Ranges runParallel() splits `rows` rows into: at most `threads`, and at
// least kMinRowsPerThread rows each (so 1 below 2 * kMinRowsPerThread).
size_t threadsFor(size_t rows, size_t threads);

// run(), with the rows split into contiguous ranges computed on `pool`. Each
// row is computed by the same code as in run(), so the output is
// bit-identical, and an error is the one run() would throw: the first failing
// row's. The model is only read.
void runParallel(const Model& model, Method m, const double* X, size_t rows, double* out, WorkerPool& pool,
                 const CallStrings* strings = nullptr);

// Parity tolerances (docs/model-format.md, "Parity"): a value matches when
// |expected - actual| <= kRelTol * max(|expected|, |actual|) + kAbsTol * scale,
// where scale is the estimator's magnitude() for the row (1 for transforms).
constexpr double kRelTol = 1e-9;
constexpr double kAbsTol = 1e-12;
// A model with a step fitted on float32 data (0.22, a step's "fit_dtype";
// Model::float32) is held to float32's precision instead: scikit-learn
// scores float32 rows in float32, and the runtime computes in float64.
constexpr double kFloat32RelTol = 1e-5;
constexpr double kFloat32AbsTol = 1e-5;
bool closeEnough(double expected, double actual, double scale);

// While one is alive, closeEnough() on this thread uses the float32
// tolerances if `float32` (selfTest() makes one for the model it checks; a
// test harness comparing a model's outputs makes its own).
class Float32Tolerance {
 public:
  explicit Float32Tolerance(bool float32);
  ~Float32Tolerance();
  Float32Tolerance(const Float32Tolerance&) = delete;
  Float32Tolerance& operator=(const Float32Tolerance&) = delete;

 private:
  bool previous_;
};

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

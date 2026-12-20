#include "Inference.h"

#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <deque>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <vector>

namespace learnkit {

namespace {

[[noreturn]] void fail(const std::string& msg) {
  throw std::runtime_error(msg);
}

// A dense row buffer, sized on first use: a model whose wide rows stay
// sparse (a 2^20 column HashingVectorizer into a linear model) never
// allocates one. While only sparse rows are written into it, it remembers
// their columns, so the next one zeroes just those, not the whole width.
struct DenseBuffer {
  std::vector<double> v;
  bool sparseOnly = false;     // holds zeros but at `stored`
  std::vector<size_t> stored;  // the columns the last sparse row set

  double* data(size_t width) {
    if (v.size() < width) {
      v.assign(width, 0.0);
      sparseOnly = true;
      stored.clear();
    }
    return v.data();
  }
  // For a step's dense output.
  double* overwrite(size_t width) {
    double* d = data(width);
    sparseOnly = false;
    return d;
  }
  // Writes `row` out in full.
  const double* write(const SparseRow& row) {
    double* d = data(row.width);
    if (sparseOnly) {
      for (size_t j : stored) d[j] = 0.0;
    } else {
      // All of it, not row.width: after this it counts as zeros but at
      // `stored`, and a wider sparse row may use it next.
      std::fill(v.begin(), v.end(), 0.0);
    }
    for (size_t k = 0; k < row.index.size(); ++k) d[row.index[k]] = row.value[k];
    stored = row.index;
    sparseOnly = true;
    return d;
  }
};

// Buffers for one thread's rows: dense rows alternate between a and b,
// sparse ones between s1 and s2.
struct Scratch {
  size_t width;
  DenseBuffer a, b;
  SparseRow s1, s2;
  explicit Scratch(size_t w) : width(w) {}
};

// A row between steps: dense (`dense`, the step's input width) or sparse.
struct RowRef {
  const double* dense = nullptr;
  const SparseRow* sparse = nullptr;
};

// Runs the transformers on one row and prepares the estimator's input. A
// sparse row stays sparse through the steps that read one and is written out
// densely before any other, after the step's checks (and float32 rounding)
// on its stored values: its other values are zeros.
// With `beforeLast`, the last transformer isn't run (apply on a model with
// no estimator, which the last step computes).
RowRef forwardRow(const Model& m, const double* x, Scratch& sc, bool beforeLast = false) {
  RowRef cur{x, nullptr};
  auto nextBuffer = [&]() -> DenseBuffer& { return (!sc.a.v.empty() && cur.dense == sc.a.v.data()) ? sc.b : sc.a; };
  auto nextSparse = [&] { return (cur.sparse == &sc.s1) ? &sc.s2 : &sc.s1; };
  auto densify = [&] { cur = {nextBuffer().write(*cur.sparse), nullptr}; };
  const size_t steps = m.transformers.size() - (beforeLast ? 1 : 0);
  for (size_t k = 0; k < steps; ++k) {
    const auto& t = m.transformers[k];
    if (cur.sparse) {
      t->checkSparse(*cur.sparse);
      if (t->sparseInput()) {
        SparseRow* out = nextSparse();
        t->transformSparse(*cur.sparse, *out);
        cur = {nullptr, out};
        continue;
      }
      densify();
    } else {
      t->check(cur.dense);
    }
    if (t->sparseOutput()) {
      SparseRow* out = nextSparse();
      t->transformToSparse(cur.dense, *out);
      cur = {nullptr, out};
    } else {
      double* out = nextBuffer().overwrite(sc.width);
      t->transform(cur.dense, out);
      cur = {out, nullptr};
    }
  }
  if (m.estimator) {
    const Estimator& e = *m.estimator;
    if (cur.sparse) {
      e.checkSparse(*cur.sparse);
      if (e.sparseInput()) return cur;
      if (e.float32Input()) {
        SparseRow* out = nextSparse();
        *out = *cur.sparse;
        for (double& v : out->value) v = toFloat32(v);
        cur = {nullptr, out};
      }
      densify();
      return cur;
    }
    const size_t width = e.inputWidth();
    e.check(cur.dense);
    if (e.float32Input()) {
      double* out = nextBuffer().overwrite(sc.width);
      for (size_t j = 0; j < width; ++j) out[j] = toFloat32(cur.dense[j]);
      cur = {out, nullptr};
    }
  } else if (cur.sparse) {
    densify();  // a transform's output is dense
  }
  return cur;
}

// forwardRow(), with "row R: " in front of a step's ValueError.
RowRef forward(const Model& m, const double* x, size_t row, Scratch& sc) {
  try {
    return forwardRow(m, x, sc);
  } catch (const ValueError& e) {
    throw ValueError("row " + std::to_string(row) + ": " + e.what());
  }
}

// Whether `method` is the last transformer's apply or score_samples (a
// model with no estimator).
bool transformerMethod(const Model& m, Method method) {
  if (m.estimator || m.transformers.empty()) return false;
  if (method == Method::Apply) return m.transformers.back()->applyWidth() > 0;
  return method == Method::ScoreSamples && m.transformers.back()->hasScoreSamples();
}

// The last transformer's apply or score_samples on input row `x`, into
// `out`; with `magnitude`, also the score's tolerance scale.
void transformerRow(const Model& m, Method method, const double* x, size_t row, Scratch& sc, double* out,
                    double* magnitude = nullptr) {
  try {
    const RowRef z = forwardRow(m, x, sc, true);
    const Transformer& last = *m.transformers.back();
    last.check(z.dense);
    if (method == Method::Apply) {
      last.apply(z.dense, out);
    } else {
      out[0] = last.scoreSample(z.dense);
      if (magnitude) *magnitude = last.scoreSampleMagnitude(z.dense);
    }
  } catch (const ValueError& e) {
    throw ValueError("row " + std::to_string(row) + ": " + e.what());
  }
}

// The estimator's method on a row from forward().
void compute(const Estimator& e, Method method, const RowRef& z, double* out) {
  if (z.sparse) {
    e.computeSparse(method, *z.sparse, out);
  } else {
    e.compute(method, z.dense, out);
  }
}

// The model's method on a row from forward(): predict_log_proba as
// np.log(predict_proba) where scikit-learn computes it so (log(0) is -inf,
// as in numpy).
void computeModel(const Model& m, Method method, const RowRef& z, double* out) {
  if (method == Method::PredictLogProba && m.logProba == Model::LogProba::LogOfProba) {
    compute(*m.estimator, Method::PredictProba, z, out);
    const size_t width = m.estimator->width(Method::PredictProba);
    for (size_t k = 0; k < width; ++k) out[k] = std::log(out[k]);
    return;
  }
  compute(*m.estimator, method, z, out);
}

// computeModel() for row `row` of a call: a step's ValueError gets "row R: ".
void computeRow(const Model& m, Method method, const RowRef& z, size_t row, double* out) {
  try {
    computeModel(m, method, z, out);
  } catch (const ValueError& e) {
    throw ValueError("row " + std::to_string(row) + ": " + e.what());
  }
}

// inverse_transform on one row: the transformers' inverses, last step
// first, through sc's buffers into `out`. A step's ValueError gets "row R: ".
void inverseRow(const Model& m, const double* x, size_t row, Scratch& sc, double* out) {
  try {
    const double* cur = x;
    for (size_t k = m.transformers.size(); k-- > 0;) {
      double* next = k == 0 ? out : (cur == sc.a.v.data() ? sc.b : sc.a).overwrite(sc.width);
      m.transformers[k]->checkInverse(cur);
      m.transformers[k]->inverseTransform(cur, next);
      cur = next;
    }
  } catch (const ValueError& e) {
    throw ValueError("row " + std::to_string(row) + ": " + e.what());
  }
}

// The tolerance scale of inverse_transform's output for row `x`: the first
// step's inverseMagnitude(), on what the later steps' inverses give it.
double inverseMagnitude(const Model& m, const double* x, Scratch& sc) {
  const double* cur = x;
  for (size_t k = m.transformers.size(); k-- > 1;) {
    double* next = (cur == sc.a.v.data() ? sc.b : sc.a).overwrite(sc.width);
    m.transformers[k]->inverseTransform(cur, next);
    cur = next;
  }
  return m.transformers[0]->inverseMagnitude(cur);
}

size_t maxWidth(const Model& m) {
  size_t w = m.numFeatures();
  for (const auto& t : m.transformers) w = std::max(w, t->outputWidth());
  return w;
}

// The last transformer's magnitude for row `x`: the tolerance scale of a
// transform's output. Runs the steps densely, in `a` and `b`.
double transformMagnitude(const Model& m, const double* x, std::vector<double>& a, std::vector<double>& b) {
  const double* cur = x;
  for (size_t k = 0; k < m.transformers.size(); ++k) {
    const auto& t = m.transformers[k];
    if (k + 1 == m.transformers.size()) return t->magnitude(cur);
    double* out = cur == a.data() ? b.data() : a.data();
    t->transform(cur, out);
    cur = out;
  }
  return 1.0;
}

// How much of an earlier step's rounding the steps after it see, for row
// `x`: an inexact transformer's output is right to within its magnitude
// (the terms it sums), which can be far above the output itself where the
// terms cancel (Nystroem's normalization of a nearly singular kernel
// matrix). The largest magnitude / max(1, |output|) over the inexact
// transformers that have a step after them, at least 1: the later steps'
// tolerance scales with it. Runs the steps densely, in `a` and `b`.
double carriedRounding(const Model& m, const double* x, std::vector<double>& a, std::vector<double>& b) {
  const size_t followed = m.estimator ? m.transformers.size() : m.transformers.size() - 1;
  double carried = 1;
  const double* cur = x;
  for (size_t k = 0; k < followed; ++k) {
    const auto& t = m.transformers[k];
    double* out = cur == a.data() ? b.data() : a.data();
    t->transform(cur, out);
    if (!t->exact()) {
      double most = 1;
      for (size_t j = 0; j < t->outputWidth(); ++j) {
        if (std::isfinite(out[j])) most = std::fmax(most, std::fabs(out[j]));
      }
      const double size = t->magnitude(cur);
      if (std::isfinite(size)) carried = std::fmax(carried, size / most);
    }
    cur = out;
  }
  return carried;
}

// Whether a transformer's own rounding in scikit-learn decides row `x`
// (Transformer::unsettled). Runs the steps densely, in `a` and `b`.
bool transformUnsettled(const Model& m, const double* x, std::vector<double>& a, std::vector<double>& b) {
  const double* cur = x;
  for (const auto& t : m.transformers) {
    if (t->unsettled(cur)) return true;
    double* out = cur == a.data() ? b.data() : a.data();
    t->transform(cur, out);
    cur = out;
  }
  return false;
}

// Row `z` written out densely in `buffer` if it is sparse.
const double* denseRow(const RowRef& z, std::vector<double>& buffer) {
  if (!z.sparse) return z.dense;
  buffer.resize(z.sparse->width);
  z.sparse->toDense(buffer.data());
  return buffer.data();
}

// Whether a classifier's predicted class `actual` and sklearn's `expected`
// are tied within the tolerance in the decision values of row `z`.
bool tiedClasses(const Estimator& e, const double* z, size_t expected, size_t actual) {
  std::vector<double> d;
  if (!e.predictScores(z, d)) return false;
  const double scale = e.magnitude(z);
  if (d.size() == 1) return closeEnough(0.0, d[0], scale);
  if (expected >= d.size() || actual >= d.size()) return false;
  return closeEnough(d[expected], d[actual], scale);
}

}  // namespace

bool supports(const Model& m, Method method) {
  if (method == Method::InverseTransform) return m.inverse;
  if (method == Method::Transform && !m.estimator) return !m.transformers.empty();
  if (transformerMethod(m, method)) return true;
  if (method == Method::PredictLogProba) return m.logProba != Model::LogProba::None;
  return m.estimator && m.estimator->supports(method);
}

size_t inputWidth(const Model& m, Method method) {
  if (method == Method::InverseTransform && m.inverse) return m.transformers.back()->outputWidth();
  return m.numFeatures();
}

size_t outputWidth(const Model& m, Method method) {
  if (!supports(m, method)) return 0;
  if (method == Method::InverseTransform) return m.numFeatures();
  if (method == Method::Transform && !m.estimator) return m.transformers.back()->outputWidth();
  if (transformerMethod(m, method)) return method == Method::Apply ? m.transformers.back()->applyWidth() : 1;
  if (method == Method::PredictLogProba && m.logProba == Model::LogProba::LogOfProba) {
    return m.estimator->width(Method::PredictProba);
  }
  return m.estimator->width(method);
}

std::vector<std::string> transformNames(const Model& m) {
  if (!supports(m, Method::Transform)) return {};
  if (m.estimator) return m.estimator->transformNames();
  return m.transformers.back()->outputNames().toVector();
}

std::vector<ColumnKind> transformKinds(const Model& m) {
  if (!supports(m, Method::Transform)) return {};
  if (m.estimator) return std::vector<ColumnKind>(m.estimator->width(Method::Transform), ColumnKind::Number);
  return m.transformers.back()->outputKinds();
}

namespace {

void checkSupported(const Model& m, Method method) {
  if (!supports(m, method)) {
    fail(std::string("this model has no ") + methodName(method) + " (it supports: " + [&] {
      std::string list;
      for (const auto& name : m.methods) list += (list.empty() ? "" : ", ") + name;
      return list;
    }() + ")");
  }
}

// Computes rows [begin, end) of X into the same rows of out; errors name
// the row by its index in the whole batch.
void runRows(const Model& m, Method method, const double* X, size_t begin, size_t end, double* out,
             const CallStrings* strings) {
  const CallStringsScope scope(strings);
  const size_t nf = inputWidth(m, method);
  const size_t width = outputWidth(m, method);
  Scratch sc(maxWidth(m));
  if (method == Method::InverseTransform) {
    for (size_t r = begin; r < end; ++r) inverseRow(m, X + r * nf, r, sc, out + r * width);
    return;
  }
  if (transformerMethod(m, method)) {
    for (size_t r = begin; r < end; ++r) transformerRow(m, method, X + r * nf, r, sc, out + r * width);
    return;
  }
  for (size_t r = begin; r < end; ++r) {
    const RowRef z = forward(m, X + r * nf, r, sc);
    double* o = out + r * width;
    if (method == Method::Transform && !m.estimator) {
      std::copy(z.dense, z.dense + width, o);
    } else {
      computeRow(m, method, z, r, o);
    }
  }
}

// Rows [begin, end) of a ragged method, each at its own length, appended
// to `out`.
void runRaggedRows(const Model& m, Method method, const double* X, size_t begin, size_t end, std::vector<double>& out,
                   const CallStrings* strings) {
  const CallStringsScope scope(strings);
  const size_t nf = inputWidth(m, method);
  Scratch sc(maxWidth(m));
  std::vector<double> row(outputWidth(m, method));
  for (size_t r = begin; r < end; ++r) {
    computeRow(m, method, forward(m, X + r * nf, r, sc), r, row.data());
    out.insert(out.end(), row.begin(), row.begin() + static_cast<std::ptrdiff_t>(raggedLength(row.data())));
  }
}

// PredictCov's per-row parts: each row's estimator input, written out
// densely, and its covariance terms.
struct CovarianceRows {
  size_t zw = 0, tw = 0;
  std::vector<double> z, t;
};

CovarianceRows covarianceRows(const Model& m, const double* X, size_t rows, const CallStrings* strings) {
  const CallStringsScope scope(strings);
  const size_t nf = m.numFeatures();
  CovarianceRows c;
  c.zw = m.estimator->inputWidth();
  c.tw = m.estimator->covarianceTerms();
  c.z.resize(rows * c.zw);
  c.t.resize(rows * c.tw);
  Scratch sc(maxWidth(m));
  std::vector<double> dense;
  for (size_t r = 0; r < rows; ++r) {
    const double* z = denseRow(forward(m, X + r * nf, r, sc), dense);
    std::copy(z, z + c.zw, c.z.begin() + static_cast<std::ptrdiff_t>(r * c.zw));
    m.estimator->covarianceRow(&c.z[r * c.zw], &c.t[r * c.tw]);
  }
  return c;
}

void checkPerRow(Method method) {
  if (method == Method::PredictCov) {
    fail("predict_cov gives a value for each pair of a call's rows, not rows of their own: use runPacked()");
  }
}

}  // namespace

std::vector<double> runPacked(const Model& m, Method method, const double* X, size_t rows, const CallStrings* strings,
                              WorkerPool* pool) {
  if (method != Method::PredictCov) return runRagged(m, method, X, rows, strings, pool);
  checkSupported(m, method);
  const CovarianceRows c = covarianceRows(m, X, rows, strings);
  const size_t w = outputWidth(m, method);
  std::vector<double> out(rows * rows * w);
  for (size_t i = 0; i < rows; ++i) {
    for (size_t j = 0; j < rows; ++j) {
      m.estimator->covariance(&c.z[i * c.zw], &c.t[i * c.tw], &c.z[j * c.zw], &c.t[j * c.tw], i == j,
                              &out[(i * rows + j) * w]);
    }
  }
  return out;
}

void run(const Model& m, Method method, const double* X, size_t rows, double* out, const CallStrings* strings) {
  checkSupported(m, method);
  checkPerRow(method);
  runRows(m, method, X, 0, rows, out, strings);
}

std::vector<double> runRagged(const Model& m, Method method, const double* X, size_t rows, const CallStrings* strings,
                              WorkerPool* pool) {
  checkSupported(m, method);
  if (!isRagged(method)) fail(std::string(methodName(method)) + " has rows of one width: use run()");
  const size_t n = pool ? threadsFor(rows, std::max<size_t>(1, pool->size())) : 1;
  std::vector<size_t> bounds(n + 1);
  for (size_t i = 0; i <= n; ++i) bounds[i] = rows * i / n;
  std::vector<std::vector<double>> parts(n);
  std::vector<std::exception_ptr> errors(n);
  const auto range = [&](size_t i) {
    try {
      runRaggedRows(m, method, X, bounds[i], bounds[i + 1], parts[i], strings);
    } catch (...) {
      errors[i] = std::current_exception();
    }
  };
  if (pool && n > 1) {
    pool->run(n, range);
  } else {
    for (size_t i = 0; i < n; ++i) range(i);
  }
  for (const auto& e : errors) {
    if (e) std::rethrow_exception(e);
  }
  if (n == 1) return std::move(parts[0]);
  std::vector<double> out;
  for (const auto& p : parts) out.insert(out.end(), p.begin(), p.end());
  return out;
}

struct WorkerPool::Shared {
  std::mutex mu;
  std::condition_variable wake;
  std::deque<std::function<void()>> tasks;
  bool stop = false;
};

WorkerPool::WorkerPool(size_t threads) : shared_(std::make_shared<Shared>()) {
  for (size_t i = 0; i < threads; ++i) {
    try {
      workers_.emplace_back([s = shared_] {
        std::unique_lock<std::mutex> lock(s->mu);
        while (true) {
          s->wake.wait(lock, [&] { return s->stop || !s->tasks.empty(); });
          if (s->tasks.empty()) return;  // stopping
          std::function<void()> task = std::move(s->tasks.front());
          s->tasks.pop_front();
          lock.unlock();
          task();
          lock.lock();
        }
      });
    } catch (const std::system_error&) {
      break;  // run with the workers there are
    }
  }
}

WorkerPool::~WorkerPool() {
  {
    std::lock_guard<std::mutex> lock(shared_->mu);
    shared_->stop = true;
  }
  shared_->wake.notify_all();
  for (auto& w : workers_) w.join();
}

void WorkerPool::run(size_t tasks, const std::function<void(size_t)>& fn) {
  if (workers_.empty()) {
    for (size_t i = 0; i < tasks; ++i) fn(i);
    return;
  }
  struct Batch {
    std::mutex mu;
    std::condition_variable done;
    size_t left;
  };
  auto batch = std::make_shared<Batch>();
  batch->left = tasks;
  {
    std::lock_guard<std::mutex> lock(shared_->mu);
    for (size_t i = 0; i < tasks; ++i) {
      shared_->tasks.emplace_back([batch, &fn, i] {
        fn(i);
        std::lock_guard<std::mutex> l(batch->mu);
        if (--batch->left == 0) batch->done.notify_all();
      });
    }
  }
  shared_->wake.notify_all();
  std::unique_lock<std::mutex> lock(batch->mu);
  batch->done.wait(lock, [&] { return batch->left == 0; });
}

size_t threadsFor(size_t rows, size_t threads) {
  return std::max<size_t>(1, std::min(threads, rows / kMinRowsPerThread));
}

void runParallel(const Model& m, Method method, const double* X, size_t rows, double* out, WorkerPool& pool,
                 const CallStrings* strings) {
  checkSupported(m, method);
  checkPerRow(method);
  const size_t n = threadsFor(rows, std::max<size_t>(1, pool.size()));
  // Range i is [bounds[i], bounds[i + 1]).
  std::vector<size_t> bounds(n + 1);
  for (size_t i = 0; i <= n; ++i) bounds[i] = rows * i / n;
  std::vector<std::exception_ptr> errors(n);
  pool.run(n, [&](size_t i) {
    try {
      runRows(m, method, X, bounds[i], bounds[i + 1], out, strings);
    } catch (...) {
      errors[i] = std::current_exception();
    }
  });
  // The lowest range's error is the first failing row's, as in run().
  for (const auto& e : errors) {
    if (e) std::rethrow_exception(e);
  }
}

bool scoreTakesTargets(const Model& m) {
  return m.score == ScoreKind::Accuracy || m.score == ScoreKind::R2 || m.score == ScoreKind::Deviance;
}

bool scoreTakesWeights(const Model& m) {
  return scoreTakesTargets(m) || m.score == ScoreKind::NegInertia;
}

namespace {

// np.average(a, weights=w) of a 1-D array: sum(a * w) / sum(w), or mean(a).
double average(const std::vector<double>& a, const double* weights) {
  if (!weights) return numpySum(a.data(), a.size()) / static_cast<double>(a.size());
  std::vector<double> aw(a.size());
  for (size_t i = 0; i < a.size(); ++i) aw[i] = a[i] * weights[i];
  return numpySum(aw.data(), aw.size()) / numpySum(weights, a.size());
}

// numpy's sum along axis 0 of a rows x k C-contiguous array, column j: a
// pairwise sum when k is 1 (one contiguous run), row after row otherwise.
double columnSum(const std::vector<double>& a, size_t rows, size_t k, size_t j) {
  if (k == 1) return numpySum(a.data(), rows);
  double s = 0;
  for (size_t i = 0; i < rows; ++i) s += a[i * k + j];
  return s;
}

// r2_score(y, pred, sample_weight), multioutput="uniform_average".
double r2(const double* y, const std::vector<double>& pred, size_t rows, size_t k, const double* w) {
  if (rows < 2) return std::numeric_limits<double>::quiet_NaN();  // not well-defined, scikit-learn's nan
  std::vector<double> t(rows * k);
  double wsum = 1;
  if (w) wsum = numpySum(w, rows);
  // np.average(y, axis=0, weights=w).
  std::vector<double> mean(k);
  for (size_t i = 0; i < rows * k; ++i) t[i] = w ? y[i] * w[i / k] : y[i];
  for (size_t j = 0; j < k; ++j) mean[j] = columnSum(t, rows, k, j) / (w ? wsum : static_cast<double>(rows));
  std::vector<double> scores(k);
  for (size_t j = 0; j < k; ++j) {
    for (size_t i = 0; i < rows; ++i) {
      const double d = y[i * k + j] - pred[i * k + j];
      t[i * k + j] = (w ? w[i] : 1.0) * (d * d);
    }
    const double numerator = columnSum(t, rows, k, j);
    for (size_t i = 0; i < rows; ++i) {
      const double d = y[i * k + j] - mean[j];
      t[i * k + j] = (w ? w[i] : 1.0) * (d * d);
    }
    const double denominator = columnSum(t, rows, k, j);
    // force_finite: 1 for a perfect fit, 0 for a constant target missed.
    scores[j] = numerator == 0 ? 1.0 : denominator == 0 ? 0.0 : 1 - numerator / denominator;
  }
  return numpySum(scores.data(), k) / static_cast<double>(k);
}

// A GLM's half deviance per row (sklearn/_loss: closs_half_tweedie and
// closs_half_tweedie_identity) and constant_to_optimal_zero.
double halfDeviance(double y, double raw, double p, bool logLink) {
  if (logLink) {
    if (p == 0) {
      const double d = std::exp(raw) - y;
      return 0.5 * d * d;
    }
    if (p == 1) return std::exp(raw) - y * raw;
    if (p == 2) return raw + y * std::exp(-raw);
    return std::exp((2. - p) * raw) / (2. - p) - y * std::exp((1. - p) * raw) / (1. - p);
  }
  if (p == 0) return 0.5 * (raw - y) * (raw - y);
  if (p == 1) return y == 0 ? raw : y * std::log(y / raw) + raw - y;
  if (p == 2) return std::log(raw / y) + y / raw - 1.;
  double tmp = std::pow(raw, 1. - p);
  tmp = raw * tmp / (2. - p) - y * tmp / (1. - p);
  if (y > 0) tmp += std::pow(y, 2. - p) / ((1. - p) * (2. - p));
  return tmp;
}

double devianceConstant(double y, double p, bool logLink) {
  if (!logLink || p == 0) return 0;
  if (p == 1) return (y == 0 ? 0.0 : y * std::log(y)) - y;  // xlogy(y, y) - y
  if (p == 2) return -std::log(y) - 1;
  return std::pow(std::max(y, 0.0), 2 - p) / (1 - p) / (2 - p);
}

}  // namespace

double score(const Model& m, const double* X, size_t rows, const double* y, const double* weights,
             const CallStrings* strings) {
  if (m.score == ScoreKind::None) fail("this model has no score");
  if (rows == 0) fail("score needs at least one row");
  const size_t k = m.targets;
  if (scoreTakesTargets(m)) {
    if (!y) fail("score needs y, the targets for each row");
    for (size_t i = 0; i < rows * k; ++i) {
      if (!std::isfinite(y[i])) fail("y[" + std::to_string(i / k) + "] must hold finite numbers");
    }
  }
  if (weights) {
    if (!scoreTakesWeights(m)) fail("this model's score doesn't take sample weights");
    for (size_t i = 0; i < rows; ++i) {
      if (!std::isfinite(weights[i])) fail("sampleWeight[" + std::to_string(i) + "] must be a finite number");
    }
    if (numpySum(weights, rows) == 0) fail("sample weights sum to zero, so they can't be normalized");
  }
  switch (m.score) {
    case ScoreKind::Accuracy: {
      std::vector<double> pred(rows * outputWidth(m, Method::Predict));
      run(m, Method::Predict, X, rows, pred.data(), strings);
      // Several outputs: accuracy_score takes them only as 0/1 columns
      // (multilabel), MultiOutputClassifier.score any labels.
      if (!m.outputClasses.empty() && !m.estimator->scoresEveryLabel()) {
        for (size_t i = 0; i < rows * k; ++i) {
          for (double index : {pred[i], y[i]}) {
            const auto& classes = m.outputClasses[i % k];
            const bool binary =
                index >= 0 && index < static_cast<double>(classes.size()) &&
                (classes[static_cast<size_t>(index)].isNumber || classes[static_cast<size_t>(index)].isBool) &&
                (classes[static_cast<size_t>(index)].number == 0 || classes[static_cast<size_t>(index)].number == 1);
            if (!binary) {
              fail(
                  "scikit-learn's score (accuracy_score) takes several outputs only as 0/1 columns; y or the "
                  "predictions hold other labels (multiclass-multioutput isn't supported)");
            }
          }
        }
      }
      std::vector<double> right(rows);
      for (size_t i = 0; i < rows; ++i) {
        bool all = true;
        for (size_t j = 0; j < k; ++j) all = all && pred[i * k + j] == y[i * k + j];
        right[i] = all ? 1 : 0;
      }
      return average(right, weights);
    }
    case ScoreKind::R2: {
      std::vector<double> pred(rows * k);
      run(m, Method::Predict, X, rows, pred.data(), strings);
      // r2_score refuses NaN (a radius regressor's row without neighbours,
      // an isotonic regressor's out_of_bounds="nan").
      for (size_t i = 0; i < rows * k; ++i) {
        if (std::isnan(pred[i])) {
          fail("row " + std::to_string(i / k) + "'s prediction is NaN, which scikit-learn's score (r2_score) refuses");
        }
      }
      return r2(y, pred, rows, k, weights);
    }
    case ScoreKind::Deviance: {
      double p = 0;
      bool logLink = false;
      m.estimator->glmFamily(&p, &logLink);
      // The loss's y_true range (base_loss.in_y_true_range).
      for (size_t i = 0; i < rows; ++i) {
        const bool ok = p <= 0 ? true : p < 2 ? y[i] >= 0 : y[i] > 0;
        if (!ok) {
          fail("y[" + std::to_string(i) +
               "] is out of this model's range: " + (p < 2 ? "it must be at least 0" : "it must be above 0"));
        }
      }
      std::vector<double> raw(rows);
      run(m, Method::ScoreTerm, X, rows, raw.data(), strings);
      std::vector<double> loss(rows), constant(rows), nullLoss(rows);
      for (size_t i = 0; i < rows; ++i) {
        loss[i] = halfDeviance(y[i], raw[i], p, logLink);
        constant[i] = devianceConstant(y[i], p, logLink);
      }
      const double c = average(constant, weights);
      const double deviance = average(loss, weights);
      std::vector<double> yv(y, y + rows);
      const double yMean = average(yv, weights);
      const double rawMean = logLink ? std::log(yMean) : yMean;
      for (size_t i = 0; i < rows; ++i) nullLoss[i] = halfDeviance(y[i], rawMean, p, logLink);
      const double devianceNull = average(nullLoss, weights);
      return 1 - (deviance + c) / (devianceNull + c);
    }
    case ScoreKind::NegInertia: {
      std::vector<double> d(rows);
      run(m, Method::ScoreTerm, X, rows, d.data(), strings);
      double inertia = 0;
      for (size_t i = 0; i < rows; ++i) inertia += d[i] * (weights ? weights[i] : 1.0);
      return -inertia;
    }
    case ScoreKind::MeanScoreSamples:
    case ScoreKind::SumScoreSamples: {
      std::vector<double> s(rows);
      run(m, Method::ScoreSamples, X, rows, s.data(), strings);
      const double sum = numpySum(s.data(), rows);
      return m.score == ScoreKind::SumScoreSamples ? sum : sum / static_cast<double>(rows);
    }
    case ScoreKind::LogLikelihood: {
      const size_t p = outputWidth(m, Method::ScoreTerm);
      std::vector<double> c(rows * p);
      run(m, Method::ScoreTerm, X, rows, c.data(), strings);
      // empirical_covariance(X - location, assume_centered=True): X'X / n.
      std::vector<double> cov(p * p);
      for (size_t a = 0; a < p; ++a) {
        for (size_t b = 0; b < p; ++b) {
          double s = 0;
          for (size_t i = 0; i < rows; ++i) s += c[i * p + a] * c[i * p + b];
          cov[a * p + b] = s / static_cast<double>(rows);
        }
      }
      return m.estimator->logLikelihood(cov);
    }
    case ScoreKind::Default:
    case ScoreKind::None:
      break;
  }
  fail("this model has no score");
}

namespace {
thread_local bool tlFloat32Tolerance = false;
}  // namespace

Float32Tolerance::Float32Tolerance(bool float32) : previous_(tlFloat32Tolerance) {
  tlFloat32Tolerance = previous_ || float32;
}

Float32Tolerance::~Float32Tolerance() { tlFloat32Tolerance = previous_; }

bool closeEnough(double expected, double actual, double scale) {
  if (std::isnan(expected) || std::isnan(actual)) return std::isnan(expected) && std::isnan(actual);
  if (expected == actual) return true;  // includes equal infinities
  const double diff = std::fabs(expected - actual);
  const double rel = tlFloat32Tolerance ? kFloat32RelTol : kRelTol;
  const double abs = tlFloat32Tolerance ? kFloat32AbsTol : kAbsTol;
  return diff <= rel * std::max(std::fabs(expected), std::fabs(actual)) + abs * scale;
}

SelfTestResult selfTest(const Model& m) {
  if (!m.hasSample) fail("model has no parity sample; export it with sample=... to use selfTest()");
  const Float32Tolerance tolerance(m.float32);
  const Sample& s = m.sample;
  const size_t nf = m.numFeatures();
  SelfTestResult result;
  result.rows = s.rows;
  Scratch sc(maxWidth(m));
  std::vector<double> zDense;  // a sparse row written out, for the tolerance scale

  auto record = [&](const SampleOutput& o, size_t row, size_t col, double expected, double actual) {
    ++result.failureCount;
    if (result.failures.size() < kMaxReportedFailures) {
      result.failures.push_back({methodName(o.method), row, col, expected, actual});
    }
  };

  // Transformers that may leave a row to scikit-learn's rounding: only
  // those rows' steps are run twice.
  bool anyUnsettled = false;
  for (const auto& t : m.transformers) anyUnsettled = anyUnsettled || t->mayBeUnsettled();
  // Inexact transformers with a step after them: their rounding carries
  // into it (carriedRounding()).
  bool anyCarried = false;
  for (size_t k = 0; k + (m.estimator ? 0 : 1) < m.transformers.size(); ++k) {
    anyCarried = anyCarried || !m.transformers[k]->exact();
  }
  std::vector<double> carryA(anyCarried ? sc.width : 0), carryB(anyCarried ? sc.width : 0);
  std::vector<double> carried(anyCarried ? s.rows : 0, 0.0);  // per row, once: 0 until computed
  for (const SampleOutput& o : s.outputs) {
    result.methods.push_back(methodName(o.method));
    std::vector<double> actual(o.width);
    if (o.method == Method::InverseTransform) {
      // Of scikit-learn's transform output, from the sample.
      const SampleOutput* t = nullptr;
      for (const SampleOutput& other : s.outputs) {
        if (other.method == Method::Transform) t = &other;
      }
      if (!t) fail("the parity sample has inverse_transform but no transform output to invert");
      for (size_t r = 0; r < s.rows; ++r) {
        const double* x = &t->values[r * t->width];
        inverseRow(m, x, r, sc, actual.data());
        const double* expected = &o.values[r * o.width];
        result.values += o.width;
        const double scale = inverseMagnitude(m, x, sc);
        for (size_t k = 0; k < o.width; ++k) {
          if (!closeEnough(expected[k], actual[k], scale)) record(o, r, k, expected[k], actual[k]);
        }
      }
      continue;
    }
    if (o.method == Method::PredictCov) {
      // Each sample row holds its covariance with every sample row.
      const CovarianceRows c = covarianceRows(m, s.inputs.data(), s.rows, nullptr);
      const size_t w = outputWidth(m, o.method);
      std::vector<double> pair(w);
      for (size_t i = 0; i < s.rows; ++i) {
        for (size_t j = 0; j < s.rows; ++j) {
          const double *zi = &c.z[i * c.zw], *ti = &c.t[i * c.tw], *zj = &c.z[j * c.zw], *tj = &c.t[j * c.tw];
          m.estimator->covariance(zi, ti, zj, tj, i == j, pair.data());
          const double scale = m.estimator->covarianceScale(zi, ti, zj, tj);
          const double* expected = &o.values[i * o.width + j * w];
          result.values += w;
          for (size_t k = 0; k < w; ++k) {
            if (!closeEnough(expected[k], pair[k], scale)) record(o, i, j * w + k, expected[k], pair[k]);
          }
        }
      }
      continue;
    }
    if (transformerMethod(m, o.method)) {
      // Leaf ids: equal or not; a score within the tolerance.
      for (size_t r = 0; r < s.rows; ++r) {
        double scale = 1;
        transformerRow(m, o.method, &s.inputs[r * nf], r, sc, actual.data(), &scale);
        const double* expected = &o.values[r * o.width];
        result.values += o.width;
        for (size_t k = 0; k < o.width; ++k) {
          const bool same = o.method == Method::Apply ? expected[k] == actual[k]
                                                      : closeEnough(expected[k], actual[k], scale);
          if (!same) record(o, r, k, expected[k], actual[k]);
        }
      }
      continue;
    }
    for (size_t r = 0; r < s.rows; ++r) {
      // A transformer's rounding in scikit-learn may decide the row too
      // (before forward(): this reuses a and b).
      if (anyUnsettled) {
        sc.a.overwrite(sc.width);
        sc.b.overwrite(sc.width);
        if (transformUnsettled(m, &s.inputs[r * nf], sc.a.v, sc.b.v)) continue;
      }
      // The same path as a call's rows, sparse rows included.
      const RowRef zr = forward(m, &s.inputs[r * nf], r, sc);
      if (o.method == Method::Transform && !m.estimator) {
        std::copy(zr.dense, zr.dense + o.width, actual.begin());
      } else {
        computeModel(m, o.method, zr, actual.data());
      }
      const double* z = denseRow(zr, zDense);
      const double* expected = &o.values[r * o.width];
      // A row whose answer sklearn's own arithmetic can't settle (neighbours
      // tied at the cut-off) isn't compared, or counted.
      if (m.estimator && m.estimator->unsettled(z)) continue;
      if (m.estimator) m.estimator->alignOutput(o.method, z, expected, actual.data());
      if (isRagged(o.method)) {
        // Each row over its own length; a count that differs fails it.
        const size_t length = raggedLength(expected);
        result.values += length;
        if (expected[0] != actual[0]) {
          record(o, r, 0, expected[0], actual[0]);
          continue;
        }
        const double scale = m.estimator->magnitude(z);
        for (size_t k = 1; k < length; ++k) {
          if (!closeEnough(expected[k], actual[k], scale)) record(o, r, k, expected[k], actual[k]);
        }
        continue;
      }
      result.values += o.width;
      // Labels and clusters must match, unless the two are tied.
      if (o.method == Method::Predict && !m.outputClasses.empty()) {
        // A class per output: each must match.
        for (size_t k = 0; k < o.width; ++k) {
          if (expected[k] != actual[k]) record(o, r, k, expected[k], actual[k]);
        }
        continue;
      }
      if (o.method == Method::Predict && (m.estimator->isClassifier() || m.task == Task::Clustering)) {
        const auto e = static_cast<size_t>(expected[0]);
        const auto got = static_cast<size_t>(actual[0]);
        if (e != got && !tiedClasses(*m.estimator, z, e, got)) record(o, r, 0, expected[0], actual[0]);
        continue;
      }
      double scale = 1;
      if (m.estimator) {
        scale = m.estimator->scaleFor(o.method, z);
      } else {
        // After `actual` is copied: this reuses a and b.
        sc.a.overwrite(sc.width);
        sc.b.overwrite(sc.width);
        scale = transformMagnitude(m, &s.inputs[r * nf], sc.a.v, sc.b.v);
      }
      if (anyCarried) {
        if (carried[r] == 0) carried[r] = carriedRounding(m, &s.inputs[r * nf], carryA, carryB);
        scale *= carried[r];
      }
      for (size_t k = 0; k < o.width; ++k) {
        // A float32 model's log-probability is held to the tolerance of its
        // probability: scikit-learn forms a small one as 1 - p in float32,
        // whose rounding (float32's epsilon) its log magnifies by 1 / p.
        const double s = m.float32 && o.method == Method::PredictLogProba
                             ? scale * std::exp(std::fmin(-std::fmin(expected[k], actual[k]), 700.0))
                             : scale;
        if (!closeEnough(expected[k], actual[k], s)) record(o, r, k, expected[k], actual[k]);
      }
    }
  }
  result.passed = result.failureCount == 0 && result.values > 0;
  return result;
}

}  // namespace learnkit

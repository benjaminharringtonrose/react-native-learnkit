#include "Inference.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace learnkit {

namespace {

[[noreturn]] void fail(const std::string& msg) {
  throw std::runtime_error(msg);
}

// Rejects values the step at `index` can't take, as sklearn's input checks
// do: infinities anywhere, NaN where the step doesn't accept missing values.
void checkRow(const Model& m, size_t index, bool acceptsMissing, const double* x, size_t width, size_t row) {
  for (size_t j = 0; j < width; ++j) {
    const double v = x[j];
    if (std::isfinite(v)) continue;
    const std::string& column = m.stepInputNames[index][j];
    const std::string step = "step " + std::to_string(index) + " (" + m.steps[index].type + ")";
    if (std::isinf(v)) {
      fail("row " + std::to_string(row) + ": '" + column + "' is infinite; " + step + " needs finite values");
    }
    if (!acceptsMissing) {
      fail("row " + std::to_string(row) + ": '" + column + "' is missing (null or NaN), and " + step +
           " doesn't accept missing values; add a SimpleImputer before it");
    }
  }
}

// Runs the transformers on one row. Returns the transformed row, which lives
// in `a` or `b` (or is `x` itself when there are no transformers).
const double* forward(const Model& m, const double* x, size_t row, std::vector<double>& a, std::vector<double>& b) {
  const double* cur = x;
  for (size_t i = 0; i < m.transformers.size(); ++i) {
    const Transformer& t = *m.transformers[i];
    checkRow(m, i, t.acceptsMissing(), cur, t.inputWidth(), row);
    double* out = (cur == a.data()) ? b.data() : a.data();
    t.transform(cur, out);
    cur = out;
  }
  if (m.estimator) {
    checkRow(m, m.transformers.size(), m.estimator->acceptsMissing(), cur, m.estimator->inputWidth(), row);
  }
  return cur;
}

size_t maxWidth(const Model& m) {
  size_t w = m.numFeatures();
  for (const auto& t : m.transformers) w = std::max(w, t->outputWidth());
  return w;
}

// Whether a classifier's predicted class `actual` and sklearn's `expected`
// are tied within the tolerance in the decision values of row `z`.
bool tiedClasses(const Estimator& e, const double* z, size_t expected, size_t actual) {
  if (!e.supports(Method::DecisionFunction)) return false;
  std::vector<double> d(e.width(Method::DecisionFunction));
  e.compute(Method::DecisionFunction, z, d.data());
  const double scale = e.magnitude(z);
  if (d.size() == 1) return closeEnough(0.0, d[0], scale);
  if (expected >= d.size() || actual >= d.size()) return false;
  return closeEnough(d[expected], d[actual], scale);
}

}  // namespace

bool supports(const Model& m, Method method) {
  if (method == Method::Transform) return !m.estimator && !m.transformers.empty();
  return m.estimator && m.estimator->supports(method);
}

size_t outputWidth(const Model& m, Method method) {
  if (!supports(m, method)) return 0;
  if (method == Method::Transform) return m.transformers.back()->outputWidth();
  return m.estimator->width(method);
}

void run(const Model& m, Method method, const double* X, size_t rows, double* out) {
  if (!supports(m, method)) {
    fail(std::string("this model has no ") + methodName(method) + " (it supports: " + [&] {
      std::string list;
      for (const auto& name : m.methods) list += (list.empty() ? "" : ", ") + name;
      return list;
    }() + ")");
  }
  const size_t nf = m.numFeatures();
  const size_t width = outputWidth(m, method);
  std::vector<double> a(maxWidth(m));
  std::vector<double> b(a.size());
  for (size_t r = 0; r < rows; ++r) {
    const double* z = forward(m, X + r * nf, r, a, b);
    double* o = out + r * width;
    if (method == Method::Transform) {
      std::copy(z, z + width, o);
    } else {
      m.estimator->compute(method, z, o);
    }
  }
}

bool closeEnough(double expected, double actual, double scale) {
  if (std::isnan(expected) || std::isnan(actual)) return std::isnan(expected) && std::isnan(actual);
  if (expected == actual) return true;  // includes equal infinities
  const double diff = std::fabs(expected - actual);
  return diff <= kRelTol * std::max(std::fabs(expected), std::fabs(actual)) + kAbsTol * scale;
}

SelfTestResult selfTest(const Model& m) {
  if (!m.hasSample) fail("model has no parity sample; export it with sample=... to use selfTest()");
  const Sample& s = m.sample;
  const size_t nf = m.numFeatures();
  SelfTestResult result;
  result.rows = s.rows;
  std::vector<double> a(maxWidth(m));
  std::vector<double> b(a.size());

  auto record = [&](const SampleOutput& o, size_t row, size_t col, double expected, double actual) {
    ++result.failureCount;
    if (result.failures.size() < kMaxReportedFailures) {
      result.failures.push_back({methodName(o.method), row, col, expected, actual});
    }
  };

  for (const SampleOutput& o : s.outputs) {
    result.methods.push_back(methodName(o.method));
    std::vector<double> actual(o.width);
    for (size_t r = 0; r < s.rows; ++r) {
      const double* z = forward(m, &s.inputs[r * nf], r, a, b);
      if (o.method == Method::Transform) {
        std::copy(z, z + o.width, actual.begin());
      } else {
        m.estimator->compute(o.method, z, actual.data());
      }
      const double* expected = &o.values[r * o.width];
      result.values += o.width;
      if (o.method == Method::Predict && m.estimator->isClassifier()) {
        const auto e = static_cast<size_t>(expected[0]);
        const auto got = static_cast<size_t>(actual[0]);
        if (e != got && !tiedClasses(*m.estimator, z, e, got)) record(o, r, 0, expected[0], actual[0]);
        continue;
      }
      double scale = 1;
      if (m.estimator) scale = m.estimator->magnitude(z);
      for (size_t k = 0; k < o.width; ++k) {
        if (!closeEnough(expected[k], actual[k], scale)) record(o, r, k, expected[k], actual[k]);
      }
    }
  }
  result.passed = result.failureCount == 0 && result.values > 0;
  return result;
}

}  // namespace learnkit

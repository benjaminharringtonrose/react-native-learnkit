// Probabilistic models (0.19): GaussianMixture and BayesianGaussianMixture,
// QuadraticDiscriminantAnalysis, EllipticEnvelope, KernelRidge,
// KernelDensity, LabelPropagation and LabelSpreading.
//
// scikit-learn computes each through matrix products (BLAS) or a tree's own
// summation order, so they match within the parity tolerance, scaled by the
// size of the terms summed (magnitude()).
//
// Core file: C++17.
#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "Metrics.h"
#include "Model.h"
#include "Params.h"
#include "Steps.h"

// Same operations in the same order as scikit-learn, never fused.
#if defined(__clang__)
#pragma clang fp contract(off)
#endif

namespace learnkit {

namespace {

using namespace params;

constexpr double kPi = 3.14159265358979323846;
constexpr double kInf = std::numeric_limits<double>::infinity();

// The most stored points (KernelDensity, the label propagation models).
constexpr size_t kMaxPoints = size_t(1) << 20;

// `rows` rows of `cols` finite numbers, row-major, under `key`.
std::vector<double> finiteMatrix(const Value& obj, const char* key, const std::string& path, size_t rows, size_t cols) {
  std::vector<double> m = matrix(obj, key, path, rows, cols);
  for (size_t i = 0; i < m.size(); ++i) {
    if (!std::isfinite(m[i])) {
      fail("'" + path + key + "[" + std::to_string(i / cols) + "][" + std::to_string(i % cols) +
           "]' must be a finite number");
    }
  }
  return m;
}

// `rows` rows of `cols` finite numbers, row-major, from the array `v`.
std::vector<double> finiteRows(const Value& v, const std::string& name, size_t rows, size_t cols) {
  if (!v.isArray() || v.size() != rows || (rows > 0 && v.type() != Value::Type::Array)) {
    fail("'" + name + "' must be an array of " + std::to_string(rows) + " rows");
  }
  std::vector<double> out;
  out.reserve(rows * cols);
  for (size_t r = 0; r < rows; ++r) {
    const std::string rowName = name + "[" + std::to_string(r) + "]";
    const std::vector<double> row = numbersOf(v.at(r), rowName, cols, "the step receives columns:");
    for (size_t j = 0; j < cols; ++j) {
      if (!std::isfinite(row[j])) fail("'" + rowName + "[" + std::to_string(j) + "]' must be a finite number");
    }
    out.insert(out.end(), row.begin(), row.end());
  }
  return out;
}

// The number of rows of the array under `key` (1 to `most`).
size_t rowCount(const Value& obj, const char* key, const std::string& path, size_t most) {
  const Value& v = member(obj, key, path);
  if (!v.isArray() || v.size() == 0) fail("'" + path + key + "' must be a non-empty array");
  if (v.size() > most) fail("'" + path + key + "' has more than " + std::to_string(most) + " rows");
  return v.size();
}

std::vector<double> finiteNumbers(const Value& obj, const char* key, const std::string& path, size_t n) {
  std::vector<double> v = numbers(obj, key, path, n);
  for (size_t i = 0; i < v.size(); ++i) {
    if (!std::isfinite(v[i])) fail("'" + path + key + "[" + std::to_string(i) + "]' must be a finite number");
  }
  return v;
}

double positive(const Value& obj, const char* key, const std::string& path) {
  const double v = number(obj, key, path);
  if (!(v > 0) || !std::isfinite(v)) fail("'" + path + key + "' must be a positive number");
  return v;
}

// log(sum exp(v)), as scipy's logsumexp: shifted by the largest value
// (-inf when every value is).
double logSumExp(const double* v, size_t n) {
  double top = -kInf;
  for (size_t k = 0; k < n; ++k) top = std::fmax(top, v[k]);
  if (!std::isfinite(top)) return top;
  double sum = 0;
  for (size_t k = 0; k < n; ++k) sum += std::exp(v[k] - top);
  return std::log(sum) + top;
}

size_t argmax(const double* v, size_t n) {
  size_t best = 0;
  for (size_t k = 1; k < n; ++k) {
    if (v[k] > v[best]) best = k;
  }
  return best;
}

// ---------------------------------------------------------------------------
// GaussianMixture, BayesianGaussianMixture (task clustering): predict (the
// component), predict_proba, score_samples.
// ---------------------------------------------------------------------------

enum class Covariance { Full, Tied, Diag, Spherical };

// "covariance_type", "means" [k][d], "precisions_cholesky" (full: [k][d][d],
// tied: [d][d], diag: [k][d], spherical: [k]) and "log_weights" [k]: each
// component's log weight, plus BayesianGaussianMixture's own terms. The
// weighted log probability of component k is
// -0.5 * (d log(2 pi) + |(x - mean_k) @ P_k|^2) + log det P_k + log_weights[k].
class GaussianMixture : public Estimator {
 public:
  explicit GaussianMixture(const StepInput& in) : Estimator(in), d_(in.width()) {
    const std::string& path = in.path;
    const std::string& type = string(in.json, "covariance_type", path);
    if (type == "full") {
      cov_ = Covariance::Full;
    } else if (type == "tied") {
      cov_ = Covariance::Tied;
    } else if (type == "diag") {
      cov_ = Covariance::Diag;
    } else if (type == "spherical") {
      cov_ = Covariance::Spherical;
    } else {
      fail("'" + path + "covariance_type' must be full, tied, diag or spherical (got '" + type + "')");
    }
    k_ = rowCount(in.json, "means", path, kMaxOutputColumns);
    means_ = finiteMatrix(in.json, "means", path, k_, d_);
    const std::string pc = path + "precisions_cholesky";
    const Value& chol = member(in.json, "precisions_cholesky", path);
    switch (cov_) {
      case Covariance::Full: {
        if (!chol.isArray() || chol.type() != Value::Type::Array || chol.size() != k_) {
          fail("'" + pc + "' must be an array of " + std::to_string(k_) + " matrices");
        }
        for (size_t c = 0; c < k_; ++c) {
          const std::vector<double> m = finiteRows(chol.at(c), pc + "[" + std::to_string(c) + "]", d_, d_);
          prec_.insert(prec_.end(), m.begin(), m.end());
        }
        break;
      }
      case Covariance::Tied:
        prec_ = finiteMatrix(in.json, "precisions_cholesky", path, d_, d_);
        break;
      case Covariance::Diag:
        prec_ = finiteMatrix(in.json, "precisions_cholesky", path, k_, d_);
        break;
      case Covariance::Spherical:
        prec_ = finiteNumbers(in.json, "precisions_cholesky", path, k_);
        break;
    }
    logWeights_ = numbers(in.json, "log_weights", path, k_);
    for (size_t c = 0; c < k_; ++c) {
      if (std::isnan(logWeights_[c]) || logWeights_[c] == kInf) {
        fail("'" + path + "log_weights[" + std::to_string(c) + "]' must be a number below infinity");
      }
    }
    // log det of each component's precision Cholesky factor.
    logDet_.assign(k_, 0.0);
    for (size_t c = 0; c < k_; ++c) {
      double s = 0;
      switch (cov_) {
        case Covariance::Full:
        case Covariance::Tied: {
          const double* m = cov_ == Covariance::Full ? &prec_[c * d_ * d_] : prec_.data();
          for (size_t j = 0; j < d_; ++j) s += std::log(m[j * d_ + j]);
          break;
        }
        case Covariance::Diag:
          for (size_t j = 0; j < d_; ++j) s += std::log(prec_[c * d_ + j]);
          break;
        case Covariance::Spherical:
          s = static_cast<double>(d_) * std::log(prec_[c]);
          break;
      }
      if (std::isnan(s)) fail("'" + pc + "' must have a positive diagonal (component " + std::to_string(c) + ")");
      logDet_[c] = s;
    }
  }

  bool isClassifier() const override { return false; }
  ScoreKind scoreKind() const override { return ScoreKind::MeanScoreSamples; }  // mean(score_samples(X))
  bool supports(Method m) const override {
    return m == Method::Predict || m == Method::PredictProba || m == Method::ScoreSamples;
  }
  size_t width(Method m) const override { return m == Method::PredictProba ? k_ : 1; }

  void compute(Method m, const double* x, double* out) const override {
    std::vector<double> w(k_);
    weighted(x, w.data(), nullptr);
    if (m == Method::Predict) {
      out[0] = static_cast<double>(argmax(w.data(), k_));
      return;
    }
    const double norm = logSumExp(w.data(), k_);
    if (m == Method::ScoreSamples) {
      out[0] = norm;
      return;
    }
    for (size_t c = 0; c < k_; ++c) out[c] = std::exp(w[c] - norm);
  }

  double magnitude(const double* x) const override {
    std::vector<double> w(k_), size(k_);
    weighted(x, w.data(), size.data());
    double most = 1;
    for (double s : size) most = std::fmax(most, s);
    return most;
  }

  bool predictScores(const double* x, std::vector<double>& out) const override {
    out.assign(k_, 0.0);
    weighted(x, out.data(), nullptr);
    return true;
  }

 private:
  // Each component's weighted log probability; `size`, when given, the size
  // of the terms behind it.
  void weighted(const double* x, double* w, double* size) const {
    const double base = static_cast<double>(d_) * std::log(2 * kPi);
    std::vector<double> y(d_);
    for (size_t c = 0; c < k_; ++c) {
      const double* mu = &means_[c * d_];
      double q = 0, qs = 0;
      switch (cov_) {
        case Covariance::Full:
        case Covariance::Tied: {
          const double* p = cov_ == Covariance::Full ? &prec_[c * d_ * d_] : prec_.data();
          for (size_t l = 0; l < d_; ++l) {
            double v = 0, s = 0;
            for (size_t j = 0; j < d_; ++j) {
              v += (x[j] - mu[j]) * p[j * d_ + l];
              s += (std::fabs(x[j]) + std::fabs(mu[j])) * std::fabs(p[j * d_ + l]);
            }
            q += v * v;
            qs += s * s;
          }
          break;
        }
        case Covariance::Diag:
          for (size_t j = 0; j < d_; ++j) {
            const double prec = prec_[c * d_ + j] * prec_[c * d_ + j];
            const double diff = x[j] - mu[j];
            q += diff * diff * prec;
            const double s = std::fabs(x[j]) + std::fabs(mu[j]);
            qs += s * s * prec;
          }
          break;
        case Covariance::Spherical: {
          const double prec = prec_[c] * prec_[c];
          double sq = 0, ss = 0;
          for (size_t j = 0; j < d_; ++j) {
            const double diff = x[j] - mu[j];
            sq += diff * diff;
            const double s = std::fabs(x[j]) + std::fabs(mu[j]);
            ss += s * s;
          }
          q = sq * prec;
          qs = ss * prec;
          break;
        }
      }
      w[c] = -0.5 * (base + q) + logDet_[c] + logWeights_[c];
      if (size) size[c] = 0.5 * (base + qs) + std::fabs(logDet_[c]) + std::fabs(logWeights_[c]);
    }
  }

  size_t d_, k_ = 0;
  Covariance cov_ = Covariance::Full;
  std::vector<double> means_, prec_, logWeights_, logDet_;
};

// ---------------------------------------------------------------------------
// QuadraticDiscriminantAnalysis: "means" [c][d], "rotations" [c][d][r_c],
// "scalings" [c][r_c] (positive), "priors" [c]. Each class's score is
// -0.5 * (|(x - mean) @ (R * S^-0.5)|^2 + sum log S) + log prior.
// ---------------------------------------------------------------------------

class QuadraticDiscriminantAnalysis : public Estimator {
 public:
  explicit QuadraticDiscriminantAnalysis(const StepInput& in) : Estimator(in), d_(in.width()) {
    const std::string& path = in.path;
    c_ = in.numClasses;
    if (c_ < 2) fail(in.label + " needs at least two classes");
    means_ = finiteMatrix(in.json, "means", path, c_, d_);
    const Value& rot = member(in.json, "rotations", path);
    const Value& sc = member(in.json, "scalings", path);
    if (!rot.isArray() || rot.type() != Value::Type::Array || rot.size() != c_) {
      fail("'" + path + "rotations' must be an array of " + std::to_string(c_) + " matrices (one per class)");
    }
    if (!sc.isArray() || sc.type() != Value::Type::Array || sc.size() != c_) {
      fail("'" + path + "scalings' must be an array of " + std::to_string(c_) + " arrays (one per class)");
    }
    const std::vector<double> priors = numbers(in.json, "priors", path, c_);
    for (size_t k = 0; k < c_; ++k) {
      const std::string key = std::to_string(k);
      const std::string sPath = path + "scalings[" + key + "]";
      std::vector<double> s = numberArray(sc.at(k), sPath);
      if (s.empty() || s.size() > d_) {
        fail("'" + sPath + "' must have 1 to " + std::to_string(d_) + " values");
      }
      double u = 0;
      for (size_t l = 0; l < s.size(); ++l) {
        if (!(s[l] > 0) || !std::isfinite(s[l])) {
          fail("'" + sPath + "[" + std::to_string(l) + "]' must be a positive number");
        }
        u += std::log(s[l]);
      }
      Class cl;
      cl.r = s.size();
      cl.u = u;
      // R * S ** -0.5, as scikit-learn computes it.
      const std::vector<double> r = finiteRows(rot.at(k), path + "rotations[" + key + "]", d_, cl.r);
      cl.w.resize(d_ * cl.r);
      for (size_t j = 0; j < d_; ++j) {
        for (size_t l = 0; l < cl.r; ++l) cl.w[j * cl.r + l] = r[j * cl.r + l] * std::pow(s[l], -0.5);
      }
      if (!(priors[k] >= 0) || !std::isfinite(priors[k])) {
        fail("'" + path + "priors[" + key + "]' must be a number from 0");
      }
      cl.logPrior = std::log(priors[k]);
      classes_.push_back(std::move(cl));
    }
  }

  bool isClassifier() const override { return true; }
  bool supports(Method m) const override {
    return m == Method::Predict || m == Method::PredictProba || m == Method::PredictLogProba ||
           m == Method::DecisionFunction;
  }
  size_t width(Method m) const override {
    if (m == Method::Predict) return 1;
    if (m == Method::DecisionFunction && c_ == 2) return 1;
    return c_;
  }

  void compute(Method m, const double* x, double* out) const override {
    std::vector<double> s(c_);
    scores(x, s.data(), nullptr);
    if (m == Method::Predict) {
      out[0] = static_cast<double>(argmax(s.data(), c_));
    } else if (m == Method::DecisionFunction) {
      if (c_ == 2) {
        out[0] = s[1] - s[0];
      } else {
        std::copy(s.begin(), s.end(), out);
      }
    } else {
      // log_likelihood = scores - max; minus log(sum exp(log_likelihood)).
      double top = s[0];
      for (double v : s) top = std::fmax(top, v);
      double sum = 0;
      for (size_t k = 0; k < c_; ++k) {
        out[k] = s[k] - top;
        sum += std::exp(out[k]);
      }
      const double logSum = std::log(sum);
      for (size_t k = 0; k < c_; ++k) {
        out[k] -= logSum;
        if (m == Method::PredictProba) out[k] = std::exp(out[k]);
      }
    }
  }

  double magnitude(const double* x) const override {
    std::vector<double> s(c_), size(c_);
    scores(x, s.data(), size.data());
    double most = 1;
    for (double v : size) most = std::fmax(most, v);
    return most;
  }

  bool predictScores(const double* x, std::vector<double>& out) const override {
    out.assign(c_, 0.0);
    scores(x, out.data(), nullptr);
    return true;
  }

 private:
  struct Class {
    size_t r = 0;
    std::vector<double> w;  // d x r
    double u = 0, logPrior = 0;
  };

  void scores(const double* x, double* s, double* size) const {
    for (size_t k = 0; k < c_; ++k) {
      const Class& cl = classes_[k];
      const double* mu = &means_[k * d_];
      double norm2 = 0, ns = 0;
      for (size_t l = 0; l < cl.r; ++l) {
        double v = 0, e = 0;
        for (size_t j = 0; j < d_; ++j) {
          const double xm = x[j] - mu[j];
          v += xm * cl.w[j * cl.r + l];
          e += (std::fabs(x[j]) + std::fabs(mu[j])) * std::fabs(cl.w[j * cl.r + l]);
        }
        norm2 += v * v;
        ns += e * e;
      }
      s[k] = -0.5 * (norm2 + cl.u) + cl.logPrior;
      if (size) size[k] = 0.5 * (ns + std::fabs(cl.u)) + (std::isfinite(cl.logPrior) ? std::fabs(cl.logPrior) : 0);
    }
  }

  size_t d_, c_ = 0;
  std::vector<double> means_;
  std::vector<Class> classes_;
};

// ---------------------------------------------------------------------------
// EllipticEnvelope (anomaly detection): "location" [d], "precision" [d][d],
// "offset". score_samples is minus the squared Mahalanobis distance,
// decision_function that - offset, predict 1 where the decision is >= 0,
// else -1.
// ---------------------------------------------------------------------------

// The covariance estimators (EmpiricalCovariance, ShrunkCovariance,
// LedoitWolf, OAS, MinCovDet, GraphicalLasso, GraphicalLassoCV; task
// covariance) are the same without "offset": mahalanobis only, which
// EllipticEnvelope has too.
class EllipticEnvelope : public Estimator {
 public:
  EllipticEnvelope(const StepInput& in, bool detector) : Estimator(in), d_(in.width()), detector_(detector) {
    location_ = finiteNumbers(in.json, "location", in.path, d_);
    precision_ = finiteMatrix(in.json, "precision", in.path, d_, d_);
    if (detector_) {
      offset_ = number(in.json, "offset", in.path);
      if (!std::isfinite(offset_)) fail("'" + in.path + "offset' must be a finite number");
    }
  }

  bool isClassifier() const override { return false; }
  bool supports(Method m) const override {
    if (m == Method::Mahalanobis || m == Method::ScoreTerm) return true;
    return detector_ && (m == Method::Predict || m == Method::DecisionFunction || m == Method::ScoreSamples);
  }
  size_t width(Method m) const override { return m == Method::ScoreTerm ? d_ : 1; }

  // EllipticEnvelope's score is accuracy (OutlierMixin); the covariance
  // estimators' is the test data's log-likelihood (EmpiricalCovariance.score).
  ScoreKind scoreKind() const override { return detector_ ? ScoreKind::Accuracy : ScoreKind::LogLikelihood; }

  // log_likelihood(test_cov, precision): (-sum(test_cov * precision) +
  // fast_logdet(precision) - p log(2 pi)) / 2.
  double logLikelihood(const std::vector<double>& testCov) const override {
    std::vector<double> product(d_ * d_);
    for (size_t i = 0; i < d_ * d_; ++i) product[i] = testCov[i] * precision_[i];
    double ll = -numpySum(product.data(), product.size()) + logDet();
    ll -= static_cast<double>(d_) * std::log(2 * M_PI);
    ll /= 2.0;
    return ll;
  }

  void compute(Method m, const double* x, double* out) const override {
    if (m == Method::ScoreTerm) {  // x - location, empirical_covariance's centred row
      for (size_t i = 0; i < d_; ++i) out[i] = x[i] - location_[i];
      return;
    }
    if (m == Method::Mahalanobis) {
      out[0] = distance(x, nullptr);
      return;
    }
    const double score = -distance(x, nullptr);
    if (m == Method::ScoreSamples) {
      out[0] = score;
      return;
    }
    const double dec = score - offset_;
    out[0] = m == Method::DecisionFunction ? dec : (dec >= 0 ? 1 : -1);
  }

  double magnitude(const double* x) const override {
    double size = 0;
    distance(x, &size);
    return size + std::fabs(offset_) + 1;
  }

  // predict where the decision is within the tolerance of 0.
  bool unsettled(const double* x) const override {
    if (!detector_) return false;
    const double dec = -distance(x, nullptr) - offset_;
    return std::fabs(dec) <= 1e-9 * magnitude(x);
  }

 private:
  // fast_logdet(precision): log |det| by LU with partial pivoting (LAPACK's
  // getrf, which numpy's slogdet calls), -inf unless the determinant is
  // positive.
  double logDet() const {
    std::vector<double> a = precision_;
    double logAbs = 0;
    bool negative = false;
    for (size_t k = 0; k < d_; ++k) {
      size_t pivot = k;
      for (size_t i = k + 1; i < d_; ++i) {
        if (std::fabs(a[i * d_ + k]) > std::fabs(a[pivot * d_ + k])) pivot = i;
      }
      if (a[pivot * d_ + k] == 0) return -std::numeric_limits<double>::infinity();
      if (pivot != k) {
        for (size_t j = 0; j < d_; ++j) std::swap(a[k * d_ + j], a[pivot * d_ + j]);
        negative = !negative;
      }
      const double diag = a[k * d_ + k];
      if (diag < 0) negative = !negative;
      logAbs += std::log(std::fabs(diag));
      for (size_t i = k + 1; i < d_; ++i) {
        const double f = a[i * d_ + k] / diag;
        for (size_t j = k + 1; j < d_; ++j) a[i * d_ + j] -= f * a[k * d_ + j];
      }
    }
    return negative ? -std::numeric_limits<double>::infinity() : logAbs;
  }

  // The squared Mahalanobis distance (x - location) P (x - location).
  double distance(const double* x, double* size) const {
    double m = 0, s = 0;
    for (size_t i = 0; i < d_; ++i) {
      const double di = x[i] - location_[i];
      const double ai = std::fabs(x[i]) + std::fabs(location_[i]);
      double row = 0, rs = 0;
      for (size_t j = 0; j < d_; ++j) {
        row += precision_[i * d_ + j] * (x[j] - location_[j]);
        rs += std::fabs(precision_[i * d_ + j]) * (std::fabs(x[j]) + std::fabs(location_[j]));
      }
      m += di * row;
      s += ai * rs;
    }
    if (size) *size = s;
    return m;
  }

  size_t d_;
  bool detector_;
  std::vector<double> location_, precision_;
  double offset_ = 0;
};

// ---------------------------------------------------------------------------
// KernelRidge: K(x, points) @ dual_coef, with the pairwise kernels
// (Projections.cpp). "dual_coef": [points][targets].
// ---------------------------------------------------------------------------

class KernelRidge : public Estimator {
 public:
  explicit KernelRidge(const StepInput& in) : Estimator(in), kernel_(makePairwiseKernel(in.json, in.path, in.width())) {
    const size_t n = kernel_->points();
    const Value& dual = member(in.json, "dual_coef", in.path);
    if (!dual.isArray() || dual.size() == 0) fail("'" + in.path + "dual_coef' must be a non-empty array");
    if (dual.type() != Value::Type::Array || !dual.at(0).isArray())
      fail("'" + in.path + "dual_coef' must be an array of rows (a value per target)");
    targets_ = dual.at(0).size();
    if (targets_ == 0 || targets_ > kMaxOutputColumns) {
      fail("'" + in.path + "dual_coef' must have 1 to " + std::to_string(kMaxOutputColumns) + " targets");
    }
    dual_ = finiteMatrix(in.json, "dual_coef", in.path, n, targets_);
  }

  bool isClassifier() const override { return false; }
  bool supports(Method m) const override { return m == Method::Predict; }
  size_t width(Method) const override { return targets_; }

  void compute(Method, const double* x, double* out) const override { predict(x, out, nullptr); }

  double magnitude(const double* x) const override {
    std::vector<double> out(targets_);
    double size = 0;
    predict(x, out.data(), &size);
    return size;
  }

 private:
  void predict(const double* x, double* out, double* size) const {
    const size_t n = kernel_->points();
    std::vector<double> K(n), E(n);
    kernel_->values(x, K.data(), E.data());
    double most = 0;
    for (size_t t = 0; t < targets_; ++t) {
      double v = 0, s = 0;
      for (size_t i = 0; i < n; ++i) {
        v += K[i] * dual_[i * targets_ + t];
        s += E[i] * std::fabs(dual_[i * targets_ + t]);
      }
      out[t] = v;
      most = std::fmax(most, s);
    }
    if (size) *size = most;
  }

  std::unique_ptr<PairwiseKernel> kernel_;
  size_t targets_ = 1;
  std::vector<double> dual_;
};

// ---------------------------------------------------------------------------
// KernelDensity (task density): score_samples, the log density at x:
// log(sum over points of w_i K(dist_i / h)) + the kernel's log norm - log N.
// ---------------------------------------------------------------------------

enum class DensityKernel { Gaussian, Tophat, Epanechnikov, Exponential, Linear, Cosine };
// SEuclidean, Mahalanobis and Haversine (0.22): scikit-learn's DistanceMetric
// (its ball tree; the kd tree takes none of them).
// Also from 0.22: the ball tree's other metrics (Metrics.h: Bray-Curtis,
// Canberra, Hamming, the boolean ones), and Minkowski's weights "w" and p
// below 1.
enum class DensityMetric { Euclidean, Manhattan, Chebyshev, Minkowski, SEuclidean, Mahalanobis, Haversine, Ratio };

class KernelDensity : public Estimator {
 public:
  explicit KernelDensity(const StepInput& in) : Estimator(in), d_(in.width()) {
    const std::string& path = in.path;
    n_ = rowCount(in.json, "points", path, kMaxPoints);
    points_ = finiteMatrix(in.json, "points", path, n_, d_);
    h_ = positive(in.json, "bandwidth", path);
    const std::string& kernel = string(in.json, "kernel", path);
    if (kernel == "gaussian") {
      kernel_ = DensityKernel::Gaussian;
    } else if (kernel == "tophat") {
      kernel_ = DensityKernel::Tophat;
    } else if (kernel == "epanechnikov") {
      kernel_ = DensityKernel::Epanechnikov;
    } else if (kernel == "exponential") {
      kernel_ = DensityKernel::Exponential;
    } else if (kernel == "linear") {
      kernel_ = DensityKernel::Linear;
    } else if (kernel == "cosine") {
      kernel_ = DensityKernel::Cosine;
    } else {
      fail("'" + path + "kernel' must be gaussian, tophat, epanechnikov, exponential, linear or cosine (got '" +
           kernel + "')");
    }
    const std::string& metric = string(in.json, "metric", path);
    if (metric == "euclidean") {
      metric_ = DensityMetric::Euclidean;
    } else if (metric == "manhattan") {
      metric_ = DensityMetric::Manhattan;
    } else if (metric == "chebyshev") {
      metric_ = DensityMetric::Chebyshev;
    } else if (metric == "minkowski") {
      metric_ = DensityMetric::Minkowski;
      p_ = number(in.json, "p", path);
      if (!(p_ > 0) || !std::isfinite(p_)) fail("'" + path + "p' must be a finite number above 0");
      if (const Value* wv = in.json.find("w"); wv && !wv->isNull()) {
        w_ = columns(in.json, "w", path, d_);
        for (double v : w_) {
          if (!(v >= 0) || !std::isfinite(v)) fail("'" + path + "w' must hold finite numbers of at least 0");
        }
      }
    } else if (metrics::ratioOf(metric) != metrics::Ratio::None && metric != "yule") {
      metric_ = DensityMetric::Ratio;  // yule: scipy's, which no tree takes
      ratio_ = metrics::ratioOf(metric);
    } else if (metric == "seuclidean") {
      metric_ = DensityMetric::SEuclidean;
      v_ = columns(in.json, "V", path, d_);
      for (double v : v_) {
        if (!(v > 0) || !std::isfinite(v)) fail("'" + path + "V' must hold positive finite numbers");
      }
    } else if (metric == "mahalanobis") {
      metric_ = DensityMetric::Mahalanobis;
      vi_ = finiteMatrix(in.json, "VI", path, d_, d_);
    } else if (metric == "haversine") {
      metric_ = DensityMetric::Haversine;
      if (d_ != 2) fail("'" + path + "metric' haversine needs 2 columns (latitude, longitude), not " +
                        std::to_string(d_));
    } else {
      fail("'" + path + "metric' must be euclidean, manhattan, chebyshev, minkowski, seuclidean, mahalanobis, " +
           "haversine, braycurtis, canberra, hamming, jaccard, dice, rogerstanimoto, russellrao, sokalmichener " +
           "or sokalsneath (got '" + metric + "')");
    }
    const Value* w = in.json.find("weights");
    double total = static_cast<double>(n_);
    if (w && !w->isNull()) {
      const std::vector<double> weights = numbersOf(*w, path + "weights", n_, "'points' has rows:");
      total = 0;
      for (size_t i = 0; i < n_; ++i) {
        if (!(weights[i] >= 0) || !std::isfinite(weights[i])) {
          fail("'" + path + "weights[" + std::to_string(i) + "]' must be a finite number from 0");
        }
        logWeights_.push_back(std::log(weights[i]));
        total += weights[i];
      }
    }
    logN_ = std::log(total);
    logNorm_ = logKernelNorm();

    // The tree's root: a box around the points (kd_tree), or a ball around
    // their mean (ball_tree). "tree" (from 0.19) says which; without it
    // farFromData() takes the nearer.
    if (const Value* tree = in.json.find("tree"); tree && !tree->isNull()) {
      const std::string& name = string(in.json, "tree", path);
      if (name != "kd_tree" && name != "ball_tree") fail("'" + path + "tree' must be kd_tree or ball_tree");
      box_ = name == "kd_tree";
      ball_ = !box_;
    }
    low_.assign(d_, kInf);
    high_.assign(d_, -kInf);
    centre_.assign(d_, 0.0);
    for (size_t i = 0; i < n_; ++i) {
      for (size_t j = 0; j < d_; ++j) {
        const double v = points_[i * d_ + j];
        low_[j] = std::fmin(low_[j], v);
        high_[j] = std::fmax(high_[j], v);
        centre_[j] += v;
      }
    }
    for (double& v : centre_) v /= static_cast<double>(n_);
    for (size_t i = 0; i < n_; ++i) radius_ = std::fmax(radius_, between(centre_.data(), &points_[i * d_]));
  }

  bool isClassifier() const override { return false; }
  ScoreKind scoreKind() const override { return ScoreKind::SumScoreSamples; }  // sum(score_samples(X))
  bool supports(Method m) const override { return m == Method::ScoreSamples; }
  size_t width(Method) const override { return 1; }

  void compute(Method, const double* x, double* out) const override { out[0] = density(x, nullptr); }

  double magnitude(const double* x) const override {
    double size = 0;
    density(x, &size);
    return size;
  }

  // A row far from the data (farFromData()), or a point at the bandwidth of
  // a compact kernel: in or out by rounding.
  bool unsettled(const double* x) const override {
    if (farFromData(x)) return true;
    if (kernel_ == DensityKernel::Gaussian || kernel_ == DensityKernel::Exponential) return false;
    for (size_t i = 0; i < n_; ++i) {
      if (std::fabs(distance(x, i) - h_) <= 1e-12 * h_) return true;
    }
    return false;
  }

 private:
  // scikit-learn sums the kernels through a tree: it starts from the bounds
  // of the root (every point at the root's nearest and farthest distance)
  // and replaces them node by node, subtracting each bound as it goes. Its
  // result so carries an error of about the root's upper bound times the
  // machine epsilon, which swamps a density far below that bound: a row
  // well outside the data, whose nearest points are much farther than the
  // root's edge. Measured against the exact sum, scikit-learn is within
  // 1e-10 of it while the density is above e^-12 of the bound, and off by
  // whole units of the log density below e^-36. The runtime sums exactly,
  // so selfTest() leaves those rows out.
  bool farFromData(const double* x) const {
    double nearest = kInf;
    if (box_) {
      std::vector<double> edge(d_);
      for (size_t j = 0; j < d_; ++j) edge[j] = std::fmin(std::fmax(x[j], low_[j]), high_[j]);
      nearest = std::fmin(nearest, between(x, edge.data()));
    }
    if (ball_) nearest = std::fmin(nearest, std::fmax(0.0, between(x, centre_.data()) - radius_));
    const double bound = logKernel(nearest) + logN_;
    const double sum = density(x, nullptr) - logNorm_ + logN_;
    return std::isfinite(bound) && std::isfinite(sum) && sum < bound - 12.0;
  }

  double distance(const double* x, size_t i) const { return between(x, &points_[i * d_]); }

  double between(const double* x, const double* p) const {
    double s = 0;
    switch (metric_) {
      case DensityMetric::Euclidean:
        for (size_t j = 0; j < d_; ++j) {
          const double t = x[j] - p[j];
          s += t * t;
        }
        return std::sqrt(s);
      case DensityMetric::Manhattan:
        for (size_t j = 0; j < d_; ++j) s += std::fabs(x[j] - p[j]);
        return s;
      case DensityMetric::Chebyshev:
        for (size_t j = 0; j < d_; ++j) s = std::fmax(s, std::fabs(x[j] - p[j]));
        return s;
      case DensityMetric::Minkowski:
        return std::pow(metrics::minkowskiReduced(x, p, d_, p_, w_.empty() ? nullptr : w_.data()), 1.0 / p_);
      case DensityMetric::Ratio:
        return metrics::ratioDistance(ratio_, x, p, d_);
      case DensityMetric::SEuclidean:
        for (size_t j = 0; j < d_; ++j) {
          const double t = x[j] - p[j];
          s += (t * t / v_[j]);
        }
        return std::sqrt(s);
      case DensityMetric::Mahalanobis:
        for (size_t i = 0; i < d_; ++i) {
          double t = 0;
          for (size_t j = 0; j < d_; ++j) t += vi_[i * d_ + j] * (x[j] - p[j]);
          s += t * (x[i] - p[i]);
        }
        return std::sqrt(s);
      case DensityMetric::Haversine: {
        const double s0 = std::sin(0.5 * (x[0] - p[0]));
        const double s1 = std::sin(0.5 * (x[1] - p[1]));
        return 2 * std::asin(std::sqrt((s0 * s0 + std::cos(x[0]) * std::cos(p[0]) * s1 * s1)));
      }
    }
    return s;
  }

  // scikit-learn's compute_log_kernel (unnormalized).
  double logKernel(double dist) const {
    switch (kernel_) {
      case DensityKernel::Gaussian:
        return -0.5 * (dist * dist) / (h_ * h_);
      case DensityKernel::Exponential:
        return -dist / h_;
      case DensityKernel::Tophat:
        return dist < h_ ? 0.0 : -kInf;
      case DensityKernel::Epanechnikov:
        return dist < h_ ? std::log(1.0 - (dist * dist) / (h_ * h_)) : -kInf;
      case DensityKernel::Linear:
        return dist < h_ ? std::log(1 - dist / h_) : -kInf;
      case DensityKernel::Cosine:
        return dist < h_ ? std::log(std::cos(0.5 * kPi * dist / h_)) : -kInf;
    }
    return -kInf;
  }

  // scikit-learn's _log_kernel_norm(h, d, kernel).
  double logKernelNorm() const {
    const double d = static_cast<double>(d_);
    auto logVn = [](double n) { return 0.5 * n * std::log(kPi) - std::lgamma(0.5 * n + 1); };
    auto logSn = [&](double n) { return std::log(2 * kPi) + logVn(n - 1); };
    double factor = 0;
    switch (kernel_) {
      case DensityKernel::Gaussian:
        factor = 0.5 * d * std::log(2 * kPi);
        break;
      case DensityKernel::Tophat:
        factor = logVn(d);
        break;
      case DensityKernel::Epanechnikov:
        factor = logVn(d) + std::log(2. / (d + 2.));
        break;
      case DensityKernel::Exponential:
        factor = logSn(d - 1) + std::lgamma(d);
        break;
      case DensityKernel::Linear:
        factor = logVn(d) - std::log(d + 1.);
        break;
      case DensityKernel::Cosine: {
        // NaN where scikit-learn's sum is negative (d = 4, ...), as there.
        double tmp = 2. / kPi;
        for (size_t k = 1; k <= d_; k += 2) {
          factor += tmp;
          const double dk = static_cast<double>(d_ - k);
          tmp *= -dk * (dk - 1) * ((2. / kPi) * (2. / kPi));
        }
        factor = std::log(factor) + logSn(d - 1);
        break;
      }
    }
    return -factor - d * std::log(h_);
  }

  double density(const double* x, double* size) const {
    std::vector<double> l(n_);
    double top = -kInf;
    for (size_t i = 0; i < n_; ++i) {
      l[i] = logKernel(distance(x, i));
      if (!logWeights_.empty()) l[i] += logWeights_[i];
      top = std::fmax(top, l[i]);
    }
    double result = -kInf;
    if (std::isfinite(top)) {
      double sum = 0;
      for (size_t i = 0; i < n_; ++i) sum += std::exp(l[i] - top);
      result = std::log(sum) + top;
    }
    if (size) {
      *size = 1 + std::fabs(logNorm_) + std::fabs(logN_) + (std::isfinite(top) ? std::fabs(top) : 0);
    }
    return result + logNorm_ - logN_;
  }

  size_t d_, n_ = 0;
  std::vector<double> points_, logWeights_;
  double h_ = 1, p_ = 2, logN_ = 0, logNorm_ = 0;
  // The root of scikit-learn's tree (farFromData()).
  bool box_ = true, ball_ = true;
  std::vector<double> low_, high_, centre_;
  double radius_ = 0;
  DensityKernel kernel_ = DensityKernel::Gaussian;
  DensityMetric metric_ = DensityMetric::Euclidean;
  std::vector<double> v_, vi_;  // seuclidean's variances, mahalanobis's inverse covariance
  std::vector<double> w_;       // Minkowski's weights (empty: none)
  metrics::Ratio ratio_ = metrics::Ratio::None;
};

// ---------------------------------------------------------------------------
// LabelPropagation, LabelSpreading: "label_distributions" [points][classes]
// weighted by the rbf kernel between x and the points (the kernel's fields),
// or summed over x's n_neighbors nearest points ("kernel": "knn", the
// neighbour search's fields), then normalized to sum to 1.
// ---------------------------------------------------------------------------

class LabelPropagation : public Estimator {
 public:
  explicit LabelPropagation(const StepInput& in) : Estimator(in), c_(in.numClasses) {
    const std::string& kind = string(in.json, "kernel", in.path);
    size_t n = 0;
    if (kind == "knn") {
      search_ = makeNeighbourSearch(in);
      n = search_->points();
    } else if (kind == "rbf") {
      kernel_ = makePairwiseKernel(in.json, in.path, in.width());
      n = kernel_->points();
    } else {
      fail("'" + in.path + "kernel' must be rbf or knn (got '" + kind + "')");
    }
    if (n > kMaxPoints) fail("'" + in.path + "points' has more than " + std::to_string(kMaxPoints) + " rows");
    dist_ = finiteMatrix(in.json, "label_distributions", in.path, n, c_);
  }

  bool isClassifier() const override { return true; }
  bool supports(Method m) const override { return m == Method::Predict || m == Method::PredictProba; }
  size_t width(Method m) const override { return m == Method::Predict ? 1 : c_; }

  void compute(Method m, const double* x, double* out) const override {
    std::vector<double> p(c_);
    proba(x, p.data());
    if (m == Method::Predict) {
      out[0] = static_cast<double>(argmax(p.data(), c_));
    } else {
      std::copy(p.begin(), p.end(), out);
    }
  }

  double magnitude(const double* x) const override {
    if (search_) return search_->distanceScale(x);
    // exp(-gamma d): its relative error is gamma times d's.
    const size_t n = kernel_->points();
    std::vector<double> K(n), E(n);
    kernel_->values(x, K.data(), E.data());
    double most = 1;
    for (size_t i = 0; i < n; ++i) {
      if (K[i] > 0) most = std::fmax(most, E[i] / K[i]);
    }
    return most;
  }

  bool unsettled(const double* x) const override { return search_ && search_->unsettled(x); }

  bool predictScores(const double* x, std::vector<double>& out) const override {
    out.assign(c_, 0.0);
    proba(x, out.data());
    return true;
  }

 private:
  void proba(const double* x, double* p) const {
    std::fill(p, p + c_, 0.0);
    if (search_) {
      std::vector<std::pair<double, size_t>> hits;
      search_->search(x, hits);
      for (const auto& h : hits) {
        for (size_t k = 0; k < c_; ++k) p[k] += dist_[h.second * c_ + k];
      }
    } else {
      const size_t n = kernel_->points();
      std::vector<double> K(n);
      kernel_->values(x, K.data(), nullptr);
      for (size_t i = 0; i < n; ++i) {
        for (size_t k = 0; k < c_; ++k) p[k] += K[i] * dist_[i * c_ + k];
      }
    }
    double sum = 0;
    for (size_t k = 0; k < c_; ++k) sum += p[k];
    for (size_t k = 0; k < c_; ++k) p[k] /= sum;
  }

  size_t c_;
  std::unique_ptr<NeighbourSearch> search_;
  std::unique_ptr<PairwiseKernel> kernel_;
  std::vector<double> dist_;
};

}  // namespace

std::unique_ptr<Estimator> makeGaussianMixture(const StepInput& in) {
  return std::make_unique<GaussianMixture>(in);
}
std::unique_ptr<Estimator> makeQuadraticDiscriminantAnalysis(const StepInput& in) {
  return std::make_unique<QuadraticDiscriminantAnalysis>(in);
}
std::unique_ptr<Estimator> makeEllipticEnvelope(const StepInput& in) {
  return std::make_unique<EllipticEnvelope>(in, true);
}
std::unique_ptr<Estimator> makeCovarianceEstimator(const StepInput& in) {
  return std::make_unique<EllipticEnvelope>(in, false);
}
std::unique_ptr<Estimator> makeKernelRidge(const StepInput& in) {
  return std::make_unique<KernelRidge>(in);
}
std::unique_ptr<Estimator> makeKernelDensity(const StepInput& in) {
  return std::make_unique<KernelDensity>(in);
}
std::unique_ptr<Estimator> makeLabelPropagation(const StepInput& in) {
  return std::make_unique<LabelPropagation>(in);
}

}  // namespace learnkit

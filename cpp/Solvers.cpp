// Transforms that run a solver on each row: NMF and MiniBatchNMF (their W
// for the row, H fixed), sparse coding (SparseCoder, DictionaryLearning,
// MiniBatchDictionaryLearning: threshold, OMP, LARS, lasso LARS) and
// LatentDirichletAllocation (its variational E-step).
//
// Each repeats scikit-learn's algorithm on one row: the same start, updates,
// iteration limit and stopping rule. scikit-learn runs NMF's on the whole
// batch (its start and its stopping test take every row), so the runtime's
// answer is scikit-learn's for the row alone; the others are per row in
// scikit-learn too. Products go through BLAS there, so outputs match within
// the solver tolerance (docs/model-format.md, "Parity"): 1e-6 of the row's
// largest output. A row whose stopping test, or a choice the algorithm makes
// (the next atom, the next variable), comes within a hair of going the
// other way is unsettled: scikit-learn's rounding may take the other branch.
//
// Core file: C++17.
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <memory>
#include <string>
#include <vector>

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

// Two numbers a solver's choice compares are within this of each other
// (relative): scikit-learn's rounding may order them the other way.
constexpr double kClose = 1e-9;
// A stopping test within this of its threshold (relative) may stop an
// iteration earlier or later in scikit-learn.
constexpr double kCloseStop = 1e-6;

bool close(double a, double b) {
  return std::fabs(a - b) <= kClose * std::fmax(std::fabs(a), std::fabs(b));
}
bool closeStop(double v, double threshold) {
  return std::fabs(v - threshold) <= kCloseStop * std::fabs(threshold);
}

double finiteNumber(const Value& json, const char* key, const std::string& path) {
  const double v = number(json, key, path);
  if (!std::isfinite(v)) fail("'" + path + key + "' must be a finite number");
  return v;
}

size_t count(const Value& json, const char* key, const std::string& path, int64_t lo, int64_t hi) {
  return static_cast<size_t>(wholeNumber(number(json, key, path), path + key, lo, hi));
}

// Rows of `cols` finite numbers; at most kMaxOutputColumns rows.
std::vector<double> readMatrix(const Value& json, const char* key, const std::string& path, size_t cols, size_t& rows) {
  const Value& v = member(json, key, path);
  if (!v.isArray() || v.size() == 0) fail("'" + path + key + "' must be a non-empty array of rows");
  if (v.size() > kMaxOutputColumns)
    fail("'" + path + key + "' has more than " + std::to_string(kMaxOutputColumns) + " rows");
  rows = v.size();
  std::vector<double> out;
  out.reserve(rows * cols);
  for (size_t i = 0; i < rows; ++i) {
    const std::string name = path + key + "[" + std::to_string(i) + "]";
    std::vector<double> row = numberArray(v.at(i), name);
    if (row.size() != cols) fail("'" + name + "' must have " + std::to_string(cols) + " values");
    for (double x : row) {
      if (!std::isfinite(x)) fail("'" + name + "' must hold finite numbers");
    }
    out.insert(out.end(), row.begin(), row.end());
  }
  return out;
}

// numpy's array ** scalar: its fast paths for -1, 0, 0.5, 1 and 2.
double npPow(double x, double e) {
  if (e == -1) return 1.0 / x;
  if (e == 0) return 1.0;
  if (e == 0.5) return std::sqrt(x);
  if (e == 1) return x;
  if (e == 2) return x * x;
  return std::pow(x, e);
}

// A transformer whose output for a row comes from a solver. solve() writes
// the output and says whether a close call decided it.
class SolverTransformer : public Transformer {
 public:
  using Transformer::Transformer;

  bool acceptsMissing() const override { return false; }
  bool exact() const override { return false; }
  bool mayBeUnsettled() const override { return true; }
  bool unsettled(const double* in) const override {
    std::vector<double> out(outputWidth());
    bool closeCall = false;
    solve(in, out.data(), &closeCall);
    return closeCall;
  }
  void transform(const double* in, double* out) const override { solve(in, out, nullptr); }
  // The solver tolerance: 1e-6 of the row's largest output (the parity
  // rule's 1e-12 of this).
  double magnitude(const double* in) const override {
    std::vector<double> out(outputWidth());
    solve(in, out.data(), nullptr);
    double m = 0;
    for (double v : out) m = std::fmax(m, std::fabs(v));
    return 1e6 * m;
  }

 protected:
  virtual void solve(const double* x, double* out, bool* closeCall) const = 0;

  void nameOutputs(const StepInput& in, size_t n) {
    std::string prefix;
    for (char c : string(in.json, "type", in.path))
      prefix += static_cast<char>(c >= 'A' && c <= 'Z' ? c - 'A' + 'a' : c);
    for (size_t i = 0; i < n; ++i) {
      outputNames_.push_back(prefix + std::to_string(i));
      outputKinds_.push_back(ColumnKind::Number);
    }
  }

  void requireNonNegative(const double* x, const char* step) const {
    for (size_t j = 0; j < inputWidth(); ++j) {
      if (x[j] < 0)
        throw ValueError(std::string(step) + " takes no negative values (column " + std::to_string(j) + ")");
    }
  }
};

// ---------------------------------------------------------------------------
// NMF, MiniBatchNMF: W for the row, with H ("components", k x w) fixed.
// ---------------------------------------------------------------------------

class Nmf : public SolverTransformer {
 public:
  explicit Nmf(const StepInput& in) : SolverTransformer(in) {
    const size_t w = in.width();
    h_ = readMatrix(in.json, "components", in.path, w, k_);
    for (double v : h_) {
      if (v < 0) fail("'" + in.path + "components' must hold no negative values");
    }
    miniBatch_ = string(in.json, "type", in.path) == "MiniBatchNMF";
    const std::string& solver = miniBatch_ ? std::string("mu") : string(in.json, "solver", in.path);
    if (solver != "cd" && solver != "mu") fail("'" + in.path + "solver' must be 'cd' or 'mu' (got '" + solver + "')");
    cd_ = solver == "cd";
    beta_ = finiteNumber(in.json, "beta_loss", in.path);
    if (cd_ && beta_ != 2) fail("'" + in.path + "beta_loss' must be 2 (frobenius) with the 'cd' solver");
    gamma_ = beta_ < 1 ? 1.0 / (2.0 - beta_) : beta_ > 2 ? 1.0 / (beta_ - 1.0) : 1.0;
    tol_ = finiteNumber(in.json, "tol", in.path);
    if (tol_ < 0) fail("'" + in.path + "tol' must be at least 0");
    maxIter_ = count(in.json, "max_iter", in.path, 0, 1000000);
    l1_ = finiteNumber(in.json, "l1_reg", in.path);
    l2_ = finiteNumber(in.json, "l2_reg", in.path);
    if (l1_ < 0 || l2_ < 0) fail("'" + in.path + "l1_reg' and 'l2_reg' must be at least 0");
    // cd with shuffle: each iteration's order of the components, as
    // scikit-learn's random_state gives them.
    const Value* perms = in.json.find("permutations");
    if (cd_ && perms && !perms->isNull()) {
      if (!perms->isArray() || perms->size() < maxIter_) {
        fail("'" + in.path + "permutations' must have an order for each of the " + std::to_string(maxIter_) +
             " iterations");
      }
      for (size_t t = 0; t < maxIter_; ++t) {
        const std::string name = in.path + "permutations[" + std::to_string(t) + "]";
        const std::vector<double> order = numberArray(perms->at(t), name);
        std::vector<bool> seen(k_, false);
        if (order.size() != k_) fail("'" + name + "' must order the " + std::to_string(k_) + " components");
        for (double d : order) {
          const auto c = static_cast<size_t>(wholeNumber(d, name, 0, static_cast<int64_t>(k_) - 1));
          if (seen[c]) fail("'" + name + "' must name each component once");
          seen[c] = true;
          permutations_.push_back(c);
        }
      }
    }
    // H H^T and H's row sums, as each update recomputes them.
    hht_.assign(k_ * k_, 0.0);
    hSum_.assign(k_, 0.0);
    for (size_t a = 0; a < k_; ++a) {
      for (size_t b = 0; b < k_; ++b) {
        double s = 0;
        for (size_t j = 0; j < w; ++j) s += h_[a * w + j] * h_[b * w + j];
        hht_[a * k_ + b] = s;
      }
      double s = 0;
      for (size_t j = 0; j < w; ++j) s += h_[a * w + j];
      hSum_[a] = s;
    }
    nameOutputs(in, k_);
  }

  // inverse_transform: W @ H.
  bool hasInverse() const override { return true; }
  bool inverseExact() const override { return false; }
  void inverseTransform(const double* in, double* out) const override {
    const size_t w = inputWidth();
    for (size_t j = 0; j < w; ++j) {
      double s = 0;
      for (size_t a = 0; a < k_; ++a) s += in[a] * h_[a * w + j];
      out[j] = s;
    }
  }
  double inverseMagnitude(const double* in) const override {
    const size_t w = inputWidth();
    double m = 1;
    for (size_t j = 0; j < w; ++j) {
      double s = 0;
      for (size_t a = 0; a < k_; ++a) s += std::fabs(in[a] * h_[a * w + j]);
      m = std::fmax(m, s);
    }
    return m;
  }

 protected:
  void solve(const double* x, double* W, bool* closeCall) const override {
    if (!miniBatch_) requireNonNegative(x, "NMF");
    if (cd_) return coordinateDescent(x, W, closeCall);
    if (!miniBatch_ && beta_ <= 0) {
      double lo = x[0];
      for (size_t j = 1; j < inputWidth(); ++j) lo = std::fmin(lo, x[j]);
      if (lo == 0) {
        throw ValueError("NMF with beta_loss <= 0 takes no zeros (the solver may diverge); the row has one");
      }
    }
    multiplicative(x, W, closeCall);
  }

 private:
  // X H^T, less l1.
  std::vector<double> xht(const double* x) const {
    const size_t w = inputWidth();
    std::vector<double> out(k_);
    for (size_t a = 0; a < k_; ++a) {
      double s = 0;
      for (size_t j = 0; j < w; ++j) s += x[j] * h_[a * w + j];
      out[a] = s;
    }
    return out;
  }

  // _fit_coordinate_descent(update_H=False) with _update_cdnmf_fast.
  void coordinateDescent(const double* x, double* W, bool* closeCall) const {
    std::vector<double> HHt = hht_, XHt = xht(x);
    if (l2_ != 0) {
      for (size_t a = 0; a < k_; ++a) HHt[a * k_ + a] += l2_;
    }
    if (l1_ != 0) {
      for (double& v : XHt) v -= l1_;
    }
    std::fill(W, W + k_, 0.0);
    double violationInit = 0;
    for (size_t iter = 1; iter <= maxIter_; ++iter) {
      double violation = 0;
      for (size_t s = 0; s < k_; ++s) {
        const size_t t = permutations_.empty() ? s : permutations_[(iter - 1) * k_ + s];
        double grad = -XHt[t];
        for (size_t r = 0; r < k_; ++r) grad += HHt[t * k_ + r] * W[r];
        const double pg = W[t] == 0 ? std::fmin(0.0, grad) : grad;
        violation += std::fabs(pg);
        const double hess = HHt[t * k_ + t];
        if (hess != 0) W[t] = std::fmax(W[t] - grad / hess, 0.0);
      }
      if (iter == 1) violationInit = violation;
      if (violationInit == 0) break;
      const double ratio = violation / violationInit;
      if (closeCall && closeStop(ratio, tol_)) *closeCall = true;
      if (ratio <= tol_) break;
    }
  }

  // _multiplicative_update_w for one row.
  void updateW(const double* x, double* W) const {
    const size_t w = inputWidth();
    std::vector<double> numerator(k_), denominator(k_);
    if (beta_ == 2) {
      numerator = xht(x);
      for (size_t a = 0; a < k_; ++a) {
        double s = 0;
        for (size_t b = 0; b < k_; ++b) s += W[b] * hht_[b * k_ + a];
        denominator[a] = s;
      }
    } else {
      std::vector<double> wh(w), safe(w);
      for (size_t j = 0; j < w; ++j) {
        double s = 0;
        for (size_t a = 0; a < k_; ++a) s += W[a] * h_[a * w + j];
        wh[j] = s;
        safe[j] = s;
      }
      if (beta_ - 1.0 < 0) {
        for (double& v : wh) v = v < kEps ? kEps : v;
      }
      if (beta_ - 2.0 < 0) {
        for (double& v : safe) v = v < kEps ? kEps : v;
      }
      for (size_t j = 0; j < w; ++j) {
        if (beta_ == 1) {
          safe[j] = x[j] / safe[j];
        } else if (beta_ == 0) {
          safe[j] = npPow(safe[j], -1);
          safe[j] = npPow(safe[j], 2);
          safe[j] *= x[j];
        } else {
          safe[j] = npPow(safe[j], beta_ - 2);
          safe[j] *= x[j];
        }
      }
      for (size_t a = 0; a < k_; ++a) {
        double s = 0;
        for (size_t j = 0; j < w; ++j) s += safe[j] * h_[a * w + j];
        numerator[a] = s;
      }
      if (beta_ == 1) {
        denominator = hSum_;
      } else {
        for (double& v : wh) v = npPow(v, beta_ - 1);
        for (size_t a = 0; a < k_; ++a) {
          double s = 0;
          for (size_t j = 0; j < w; ++j) s += wh[j] * h_[a * w + j];
          denominator[a] = s;
        }
      }
    }
    for (size_t a = 0; a < k_; ++a) {
      double d = denominator[a];
      if (l1_ > 0) d += l1_;
      if (l2_ > 0) d = d + l2_ * W[a];
      if (d == 0) d = kEps;
      double delta = numerator[a] / d;
      if (gamma_ != 1) delta = npPow(delta, gamma_);
      W[a] *= delta;
    }
  }

  // _beta_divergence(x, W, H, beta, square_root=True).
  double divergence(const double* x, const double* W) const {
    const size_t w = inputWidth();
    std::vector<double> wh(w);
    for (size_t j = 0; j < w; ++j) {
      double s = 0;
      for (size_t a = 0; a < k_; ++a) s += W[a] * h_[a * w + j];
      wh[j] = s;
    }
    double res = 0;
    if (beta_ == 2) {
      for (size_t j = 0; j < w; ++j) {
        const double d = x[j] - wh[j];
        res += d * d;
      }
      res /= 2.0;
      return std::sqrt(res * 2);
    }
    if (beta_ == 1) {
      double sumWH = 0, dot = 0, xSum = 0;
      for (size_t a = 0; a < k_; ++a) sumWH += W[a] * hSum_[a];
      for (size_t j = 0; j < w; ++j) {
        if (!(x[j] > kEps)) continue;
        const double v = wh[j] < kEps ? kEps : wh[j];
        dot += x[j] * std::log(x[j] / v);
        xSum += x[j];
      }
      res = dot;
      res += sumWH - xSum;
    } else if (beta_ == 0) {
      double divSum = 0, logSum = 0;
      for (size_t j = 0; j < w; ++j) {
        if (!(x[j] > kEps)) continue;
        const double v = wh[j] < kEps ? kEps : wh[j];
        const double div = x[j] / v;
        divSum += div;
        logSum += std::log(div);
      }
      res = divSum - static_cast<double>(w) - logSum;
    } else {
      double sumWHBeta = 0, sumXWH = 0, xBeta = 0;
      for (size_t j = 0; j < w; ++j) sumWHBeta += npPow(wh[j], beta_);
      for (size_t j = 0; j < w; ++j) {
        if (!(x[j] > kEps)) continue;
        const double v = wh[j] < kEps ? kEps : wh[j];
        sumXWH += x[j] * npPow(v, beta_ - 1);
        xBeta += npPow(x[j], beta_);
      }
      res = xBeta - beta_ * sumXWH;
      res += sumWHBeta * (beta_ - 1);
      res /= beta_ * (beta_ - 1);
    }
    res = std::fmax(res, 0.0);
    return std::sqrt(2 * res);
  }

  void multiplicative(const double* x, double* W, bool* closeCall) const {
    const size_t w = inputWidth();
    double mean = 0;
    for (size_t j = 0; j < w; ++j) mean += x[j];
    mean /= static_cast<double>(w);
    const double avg = std::sqrt(mean / static_cast<double>(k_));
    std::fill(W, W + k_, avg);
    if (miniBatch_) {
      // _solve_W: stop when |W - W_before| / |W| <= tol.
      std::vector<double> before(W, W + k_);
      for (size_t iter = 0; iter < maxIter_; ++iter) {
        updateW(x, W);
        double diff = 0, norm = 0;
        for (size_t a = 0; a < k_; ++a) {
          const double d = W[a] - before[a];
          diff += d * d;
          norm += W[a] * W[a];
        }
        const double change = std::sqrt(diff) / std::sqrt(norm);
        if (tol_ > 0 && closeCall && closeStop(change, tol_)) *closeCall = true;
        if (tol_ > 0 && change <= tol_) break;
        std::copy(W, W + k_, before.begin());
      }
      return;
    }
    // _fit_multiplicative_update(update_H=False): every 10 iterations, stop
    // when the divergence fell by less than tol of where it started.
    const double atInit = divergence(x, W);
    double previous = atInit;
    for (size_t iter = 1; iter <= maxIter_; ++iter) {
      updateW(x, W);
      if (beta_ < 1) {
        for (size_t a = 0; a < k_; ++a) {
          if (W[a] < DBL_EPSILON) W[a] = 0.0;
        }
      }
      if (tol_ > 0 && iter % 10 == 0) {
        const double error = divergence(x, W);
        const double fall = (previous - error) / atInit;
        if (closeCall && closeStop(fall, tol_)) *closeCall = true;
        if (fall < tol_) break;
        previous = error;
      }
    }
  }

  static constexpr double kEps = static_cast<double>(FLT_EPSILON);  // scikit-learn's NMF EPSILON
  size_t k_ = 0;
  std::vector<double> h_, hht_, hSum_;
  std::vector<size_t> permutations_;
  bool miniBatch_ = false, cd_ = false;
  double beta_ = 2, gamma_ = 1, tol_ = 1e-4, l1_ = 0, l2_ = 0;
  size_t maxIter_ = 200;
};

// ---------------------------------------------------------------------------
// Sparse coding: sparse_encode of the row on the dictionary (k atoms x w).
// ---------------------------------------------------------------------------

enum class Coding { Threshold, Omp, Lars, LassoLars };

class SparseCoder : public SolverTransformer {
 public:
  explicit SparseCoder(const StepInput& in) : SolverTransformer(in) {
    const size_t w = in.width();
    d_ = readMatrix(in.json, "dictionary", in.path, w, k_);
    const std::string& algorithm = string(in.json, "algorithm", in.path);
    if (algorithm == "threshold") {
      coding_ = Coding::Threshold;
    } else if (algorithm == "omp") {
      coding_ = Coding::Omp;
    } else if (algorithm == "lars") {
      coding_ = Coding::Lars;
    } else if (algorithm == "lasso_lars") {
      coding_ = Coding::LassoLars;
    } else {
      fail("'" + in.path + "algorithm' must be 'threshold', 'omp', 'lars' or 'lasso_lars' (got '" + algorithm + "')");
    }
    if (coding_ == Coding::Omp || coding_ == Coding::Lars) {
      nonZero_ = count(in.json, "n_nonzero_coefs", in.path, 1, static_cast<int64_t>(k_));
    } else {
      alpha_ = finiteNumber(in.json, "alpha", in.path);
      if (alpha_ < 0) fail("'" + in.path + "alpha' must be at least 0");
    }
    if (coding_ == Coding::LassoLars) maxIter_ = count(in.json, "max_iter", in.path, 0, 1000000);
    positive_ = boolean(in.json, "positive", in.path);
    if (positive_ && (coding_ == Coding::Omp || coding_ == Coding::Lars)) {
      fail("'" + in.path + "positive' is not available with '" + algorithm + "'");
    }
    splitSign_ = boolean(in.json, "split_sign", in.path);
    gram_.assign(k_ * k_, 0.0);
    for (size_t a = 0; a < k_; ++a) {
      for (size_t b = 0; b < k_; ++b) {
        double s = 0;
        for (size_t j = 0; j < w; ++j) s += d_[a * w + j] * d_[b * w + j];
        gram_[a * k_ + b] = s;
      }
    }
    nameOutputs(in, splitSign_ ? 2 * k_ : k_);
  }

  // inverse_transform: the code (with split_sign, its positive part less its
  // negative part) @ dictionary.
  bool hasInverse() const override { return true; }
  bool inverseExact() const override { return false; }
  void inverseTransform(const double* in, double* out) const override {
    const size_t w = inputWidth();
    std::vector<double> code(k_);
    for (size_t a = 0; a < k_; ++a) code[a] = splitSign_ ? in[a] - in[k_ + a] : in[a];
    for (size_t j = 0; j < w; ++j) {
      double s = 0;
      for (size_t a = 0; a < k_; ++a) s += code[a] * d_[a * w + j];
      out[j] = s;
    }
  }
  double inverseMagnitude(const double* in) const override {
    const size_t w = inputWidth();
    double m = 1;
    for (size_t j = 0; j < w; ++j) {
      double s = 0;
      for (size_t a = 0; a < k_; ++a) {
        s += std::fabs((splitSign_ ? std::fabs(in[a]) + std::fabs(in[k_ + a]) : in[a]) * d_[a * w + j]);
      }
      m = std::fmax(m, s);
    }
    return m;
  }

 protected:
  void solve(const double* x, double* out, bool* closeCall) const override {
    const size_t w = inputWidth();
    std::vector<double> cov(k_), code(k_, 0.0);
    for (size_t a = 0; a < k_; ++a) {
      double s = 0;
      for (size_t j = 0; j < w; ++j) s += d_[a * w + j] * x[j];
      cov[a] = s;
    }
    switch (coding_) {
      case Coding::Threshold:
        for (size_t a = 0; a < k_; ++a) {
          const double c = cov[a];
          const double sign = c > 0 ? 1.0 : c < 0 ? -1.0 : 0.0;
          double v = sign * std::fmax(std::fabs(c) - alpha_, 0.0);
          if (positive_) v = std::fmax(v, 0.0);
          code[a] = v;
        }
        break;
      case Coding::Omp:
        omp(cov, code, closeCall);
        break;
      case Coding::Lars:
        lars(cov, 0.0, nonZero_, false, code, closeCall);
        break;
      case Coding::LassoLars:
        lars(cov, alpha_ / static_cast<double>(w), maxIter_, true, code, closeCall);
        break;
    }
    if (!splitSign_) {
      std::copy(code.begin(), code.end(), out);
      return;
    }
    for (size_t a = 0; a < k_; ++a) {
      out[a] = std::fmax(code[a], 0.0);
      out[k_ + a] = -std::fmin(code[a], 0.0);
    }
  }

 private:
  // argmax of |v| (or of v), the first on a tie, as numpy's; a close
  // second marks the row.
  static size_t argmax(const std::vector<double>& v, size_t from, bool signedValues, bool* closeCall) {
    size_t best = from;
    for (size_t i = from + 1; i < v.size(); ++i) {
      const double a = signedValues ? v[i] : std::fabs(v[i]);
      const double b = signedValues ? v[best] : std::fabs(v[best]);
      if (a > b) best = i;
    }
    if (closeCall) {
      const double top = signedValues ? v[best] : std::fabs(v[best]);
      for (size_t i = from; i < v.size(); ++i) {
        if (i != best && close(signedValues ? v[i] : std::fabs(v[i]), top)) *closeCall = true;
      }
    }
    return best;
  }

  // Solves L L^T g = b for lower-triangular L (n x n, row stride `stride`).
  static void cholSolve(const std::vector<double>& L, size_t stride, size_t n, std::vector<double>& g) {
    for (size_t i = 0; i < n; ++i) {
      double s = g[i];
      for (size_t c = 0; c < i; ++c) s -= L[i * stride + c] * g[c];
      g[i] = s / L[i * stride + i];
    }
    for (size_t i = n; i-- > 0;) {
      double s = g[i];
      for (size_t c = i + 1; c < n; ++c) s -= L[c * stride + i] * g[c];
      g[i] = s / L[i * stride + i];
    }
  }

  // Solves L y = b in place (forward substitution).
  static void lowerSolve(const std::vector<double>& L, size_t stride, size_t n, double* b) {
    for (size_t i = 0; i < n; ++i) {
      double s = b[i];
      for (size_t c = 0; c < i; ++c) s -= L[i * stride + c] * b[c];
      b[i] = s / L[i * stride + i];
    }
  }

  // _gram_omp with n_nonzero_coefs and no tol.
  void omp(const std::vector<double>& cov, std::vector<double>& code, bool* closeCall) const {
    const size_t n = k_, maxFeatures = nonZero_;
    std::vector<double> G = gram_, xy = cov, alpha = cov, gamma, L(maxFeatures * maxFeatures, 0.0);
    std::vector<size_t> indices(n);
    for (size_t i = 0; i < n; ++i) indices[i] = i;
    size_t active = 0;
    L[0] = 1.0;
    while (true) {
      const size_t lam = argmax(alpha, 0, false, closeCall);
      if (lam < active || alpha[lam] * alpha[lam] < DBL_EPSILON) break;
      if (active > 0) {
        double* row = &L[active * maxFeatures];
        for (size_t c = 0; c < active; ++c) row[c] = G[lam * n + c];
        lowerSolve(L, maxFeatures, active, row);
        double v = 0;
        for (size_t c = 0; c < active; ++c) v += row[c] * row[c];
        const double lkk = G[lam * n + lam] - v;
        if (lkk <= DBL_EPSILON) break;
        row[active] = std::sqrt(lkk);
      } else {
        L[0] = std::sqrt(G[lam * n + lam]);
      }
      swapRowCol(G, n, active, lam);
      std::swap(indices[active], indices[lam]);
      std::swap(xy[active], xy[lam]);
      ++active;
      gamma.assign(xy.begin(), xy.begin() + static_cast<std::ptrdiff_t>(active));
      cholSolve(L, maxFeatures, active, gamma);
      for (size_t i = 0; i < n; ++i) {
        double s = 0;
        for (size_t c = 0; c < active; ++c) s += G[i * n + c] * gamma[c];
        alpha[i] = xy[i] - s;
      }
      if (active == maxFeatures) break;
    }
    for (size_t c = 0; c < active; ++c) code[indices[c]] = gamma[c];
  }

  static void swapRowCol(std::vector<double>& G, size_t n, size_t a, size_t b) {
    if (a == b) return;
    for (size_t j = 0; j < n; ++j) std::swap(G[a * n + j], G[b * n + j]);
    for (size_t i = 0; i < n; ++i) std::swap(G[i * n + a], G[i * n + b]);
  }

  // BLAS drotg (the reference form) and drot.
  static void rotg(double& a, double& b, double& c, double& s) {
    const double roe = std::fabs(a) > std::fabs(b) ? a : b;
    const double scale = std::fabs(a) + std::fabs(b);
    if (scale == 0) {
      c = 1;
      s = 0;
      a = 0;
      b = 0;
      return;
    }
    double r = scale * std::sqrt((a / scale) * (a / scale) + (b / scale) * (b / scale));
    if (roe < 0) r = -r;
    c = a / r;
    s = b / r;
    double z = 1;
    if (std::fabs(a) > std::fabs(b)) {
      z = s;
    } else if (c != 0) {
      z = 1 / c;
    }
    a = r;
    b = z;
  }

  // sklearn.utils.arrayfuncs.cholesky_delete on the n x n block of L.
  static void choleskyDelete(std::vector<double>& L, size_t stride, size_t n, size_t out) {
    for (size_t i = out; i + 1 < n; ++i) {
      for (size_t c = 0; c < i + 2; ++c) L[i * stride + c] = L[(i + 1) * stride + c];
    }
    for (size_t i = out; i + 1 < n; ++i) {
      double c = 0, s = 0;
      double a = L[i * stride + i], b = L[i * stride + i + 1];
      rotg(a, b, c, s);
      L[i * stride + i] = a;
      if (L[i * stride + i] < 0) {
        L[i * stride + i] = std::fabs(L[i * stride + i]);
        c = -c;
        s = -s;
      }
      L[i * stride + i + 1] = 0.;
      for (size_t r = i + 1; r < n; ++r) {
        const double x = L[r * stride + i], y = L[r * stride + i + 1];
        L[r * stride + i] = c * x + s * y;
        L[r * stride + i + 1] = c * y - s * x;
      }
    }
  }

  // smallest positive value, DBL_MAX when none (arrayfuncs.min_pos).
  static double minPos(const std::vector<double>& v) {
    double m = DBL_MAX;
    for (double x : v) {
      if (0. < x && x < m) m = x;
    }
    return m;
  }

  // numpy.around(x, 15): x * 1e15, rint, / 1e15.
  static double around15(double x) {
    double y = x * 1e15;
    y = std::nearbyint(y);
    return y / 1e15;
  }

  // _lars_path_solver with the Gram matrix, return_path=False: method "lar"
  // (lasso = false, alpha_min 0) or "lasso".
  void lars(const std::vector<double>& xy, double alphaMin, size_t maxIter, bool lasso, std::vector<double>& coef,
            bool* closeCall) const {
    const size_t n = k_, nSamples = inputWidth();
    const size_t maxFeatures = std::min(maxIter, n);
    const double eps = DBL_EPSILON, tiny32 = static_cast<double>(FLT_MIN), eqTol = static_cast<double>(FLT_EPSILON);
    std::vector<double> G = gram_, cov = xy;  // cov: the inactive positions' correlations
    std::vector<size_t> indices(n), active;
    for (size_t i = 0; i < n; ++i) indices[i] = i;
    std::vector<double> L(std::max<size_t>(maxFeatures, 1) * std::max<size_t>(maxFeatures, 1), 0.0);
    const size_t ls = std::max<size_t>(maxFeatures, 1);
    std::vector<double> signActive(std::max<size_t>(maxFeatures, 1), 0.0);
    std::vector<double> prevCoef(n, 0.0);
    std::fill(coef.begin(), coef.end(), 0.0);
    double alpha = 0, prevAlpha = 0;
    size_t nIter = 0, nActive = 0;
    bool drop = false;
    size_t covStart = 0;  // cov[covStart..] are positions nActive.. of the permuted space
    std::vector<double> leastSquares;

    while (true) {
      double C = 0, Cval = 0;
      size_t cIdx = 0;
      std::vector<double> live(cov.begin() + static_cast<std::ptrdiff_t>(covStart), cov.end());
      if (!live.empty()) {
        cIdx = argmax(live, 0, positive_, closeCall);
        Cval = live[cIdx];
        C = positive_ ? Cval : std::fabs(Cval);
      }
      alpha = C / static_cast<double>(nSamples);
      if (closeCall && alphaMin > 0 && closeStop(alpha, alphaMin + eqTol)) *closeCall = true;
      if (alpha <= alphaMin + eqTol) {
        if (std::fabs(alpha - alphaMin) > eqTol) {
          if (nIter > 0) {
            const double ss = (prevAlpha - alphaMin) / (prevAlpha - alpha);
            for (size_t i = 0; i < n; ++i) coef[i] = prevCoef[i] + ss * (coef[i] - prevCoef[i]);
          }
        }
        break;
      }
      if (nIter >= maxIter || nActive >= n) break;
      if (!drop) {
        signActive[nActive] = positive_ ? 1.0 : (Cval > 0 ? 1.0 : Cval < 0 ? -1.0 : 0.0);
        const size_t m = nActive, p = cIdx + nActive;
        std::swap(cov[covStart + cIdx], cov[covStart]);
        std::swap(indices[p], indices[m]);
        ++covStart;
        swapRowCol(G, n, m, p);
        const double c = G[nActive * n + nActive];
        double* row = &L[nActive * ls];
        for (size_t j = 0; j < nActive; ++j) row[j] = G[nActive * n + j];
        if (nActive) lowerSolve(L, ls, nActive, row);
        double v = 0;
        for (size_t j = 0; j < nActive; ++j) v += row[j] * row[j];
        const double diag = std::fmax(std::sqrt(std::fabs(c - v)), eps);
        row[nActive] = diag;
        if (diag < 1e-7) {
          // Degenerate: scikit-learn zeroes the correlation and tries again.
          --covStart;
          cov[covStart] = 0;
          std::swap(cov[covStart + cIdx], cov[covStart]);
          continue;
        }
        active.push_back(indices[nActive]);
        ++nActive;
      }
      if (lasso && nIter > 0 && prevAlpha < alpha) break;
      // least_squares: L L^T ls = sign_active.
      leastSquares.assign(signActive.begin(), signActive.begin() + static_cast<std::ptrdiff_t>(nActive));
      cholSolve(L, ls, nActive, leastSquares);
      double AA;
      if (nActive == 1 && leastSquares[0] == 0) {
        leastSquares[0] = 1;
        AA = 1.0;
      } else {
        double s = 0;
        for (size_t j = 0; j < nActive; ++j) s += leastSquares[j] * signActive[j];
        AA = 1.0 / std::sqrt(s);
        if (!std::isfinite(AA)) {
          std::vector<double> L2(L);
          for (int i = 0; !std::isfinite(AA); ++i) {
            for (size_t j = 0; j < nActive; ++j) L2[j * ls + j] += std::ldexp(1.0, i) * eps;
            leastSquares.assign(signActive.begin(), signActive.begin() + static_cast<std::ptrdiff_t>(nActive));
            cholSolve(L2, ls, nActive, leastSquares);
            double t = 0;
            for (size_t j = 0; j < nActive; ++j) t += leastSquares[j] * signActive[j];
            AA = 1.0 / std::sqrt(std::fmax(t, eps));
            if (i > 1100) break;
          }
        }
        for (double& v : leastSquares) v *= AA;
      }
      // corr_eq_dir over the inactive positions, rounded to 15 decimals.
      const size_t inactive = n - nActive;
      std::vector<double> corr(inactive);
      for (size_t q = 0; q < inactive; ++q) {
        double s = 0;
        for (size_t j = 0; j < nActive; ++j) s += G[j * n + nActive + q] * leastSquares[j];
        corr[q] = around15(s);
      }
      std::vector<double> t1(inactive), t2(inactive);
      for (size_t q = 0; q < inactive; ++q) {
        const double cq = cov[covStart + q];
        t1[q] = (C - cq) / (AA - corr[q] + tiny32);
        t2[q] = (C + cq) / (AA + corr[q] + tiny32);
      }
      const double g1 = minPos(t1);
      double gamma = positive_ ? std::fmin(g1, C / AA) : std::fmin(std::fmin(g1, minPos(t2)), C / AA);
      drop = false;
      std::vector<double> z(nActive);
      for (size_t j = 0; j < nActive; ++j) z[j] = -coef[active[j]] / (leastSquares[j] + tiny32);
      const double zPos = minPos(z);
      if (closeCall && zPos != DBL_MAX && close(zPos, gamma)) *closeCall = true;
      std::vector<size_t> idx;
      if (zPos < gamma) {
        for (size_t j = nActive; j-- > 0;) {
          if (z[j] == zPos) idx.push_back(j);
        }
        for (size_t j : idx) signActive[j] = -signActive[j];
        if (lasso) gamma = zPos;
        drop = true;
        if (closeCall && idx.size() > 1) *closeCall = true;
      }
      ++nIter;
      prevCoef = coef;
      prevAlpha = alpha;
      std::fill(coef.begin(), coef.end(), 0.0);
      for (size_t j = 0; j < nActive; ++j) coef[active[j]] = prevCoef[active[j]] + gamma * leastSquares[j];
      for (size_t q = 0; q < inactive; ++q) cov[covStart + q] -= gamma * corr[q];
      if (drop && lasso) {
        for (size_t j : idx) choleskyDelete(L, ls, nActive, j);
        --nActive;
        std::vector<size_t> dropped;
        for (size_t j : idx) {
          dropped.push_back(active[j]);
          active.erase(active.begin() + static_cast<std::ptrdiff_t>(j));
        }
        for (size_t j : idx) {
          for (size_t i = j; i < nActive; ++i) {
            std::swap(indices[i], indices[i + 1]);
            swapRowCol(G, n, i, i + 1);
          }
        }
        // The dropped correlations, recomputed, go back in front.
        std::vector<double> front;
        for (size_t f : dropped) {
          double s = 0;
          for (size_t i = 0; i < n; ++i) s += gram_[f * n + i] * coef[i];
          front.push_back(xy[f] - s);
        }
        std::vector<double> rest(cov.begin() + static_cast<std::ptrdiff_t>(covStart), cov.end());
        cov.assign(covStart - front.size(), 0.0);
        cov.insert(cov.end(), front.begin(), front.end());
        cov.insert(cov.end(), rest.begin(), rest.end());
        covStart -= front.size();
        for (size_t j : idx) {
          signActive.erase(signActive.begin() + static_cast<std::ptrdiff_t>(j));
          signActive.push_back(0.0);
        }
      }
    }
  }

  size_t k_ = 0;
  std::vector<double> d_, gram_;
  Coding coding_ = Coding::Omp;
  size_t nonZero_ = 1, maxIter_ = 1000;
  double alpha_ = 1;
  bool positive_ = false, splitSign_ = false;
};

// ---------------------------------------------------------------------------
// LatentDirichletAllocation: _update_doc_distribution for the row (from
// ones, random_init=False), normalized.
// ---------------------------------------------------------------------------

// scikit-learn's psi (_online_lda_fast.pyx, after Algorithm AS 103).
double ldaPsi(double x) {
  const double euler = 0.577215664901532860606512090082402431;
  if (x <= 1e-6) return -euler - 1. / x;
  double r, result = 0;
  while (x < 6) {
    result -= 1. / x;
    x += 1;
  }
  r = 1. / x;
  result += std::log(x) - .5 * r;
  r = r * r;
  result -= r * ((1. / 12.) - r * ((1. / 120.) - r * (1. / 252.)));
  return result;
}

class LatentDirichletAllocation : public SolverTransformer {
 public:
  explicit LatentDirichletAllocation(const StepInput& in) : SolverTransformer(in) {
    e_ = readMatrix(in.json, "exp_dirichlet_component", in.path, in.width(), k_);
    for (double v : e_) {
      if (v < 0) fail("'" + in.path + "exp_dirichlet_component' must hold no negative values");
    }
    prior_ = finiteNumber(in.json, "doc_topic_prior", in.path);
    if (!(prior_ > 0)) fail("'" + in.path + "doc_topic_prior' must be above 0");
    maxIter_ = count(in.json, "max_doc_update_iter", in.path, 0, 1000000);
    tol_ = finiteNumber(in.json, "mean_change_tol", in.path);
    nameOutputs(in, k_);
  }

 protected:
  void solve(const double* x, double* out, bool* closeCall) const override {
    requireNonNegative(x, "LatentDirichletAllocation");
    const size_t w = inputWidth();
    std::vector<size_t> ids;
    for (size_t j = 0; j < w; ++j) {
      if (x[j] != 0) ids.push_back(j);
    }
    const size_t m = ids.size();
    std::vector<double> doc(k_, 1.0), expDoc(k_), last(k_), normPhi(m), next(k_);
    // _dirichlet_expectation_2d of ones, exp'd.
    double total = 0;
    for (size_t t = 0; t < k_; ++t) total += doc[t];
    const double psiTotal = ldaPsi(total);
    for (size_t t = 0; t < k_; ++t) expDoc[t] = std::exp(ldaPsi(doc[t]) - psiTotal);
    for (size_t iter = 0; iter < maxIter_; ++iter) {
      last = doc;
      for (size_t i = 0; i < m; ++i) {
        double s = 0;
        for (size_t t = 0; t < k_; ++t) s += expDoc[t] * e_[t * w + ids[i]];
        normPhi[i] = s + DBL_EPSILON;
      }
      for (size_t t = 0; t < k_; ++t) {
        double s = 0;
        for (size_t i = 0; i < m; ++i) s += (x[ids[i]] / normPhi[i]) * e_[t * w + ids[i]];
        next[t] = expDoc[t] * s;
      }
      // _dirichlet_expectation_1d: + prior, then exp(psi(d) - psi(sum)).
      double sum = 0;
      for (size_t t = 0; t < k_; ++t) {
        const double dt = next[t] + prior_;
        next[t] = dt;
        sum += dt;
      }
      const double psiSum = ldaPsi(sum);
      for (size_t t = 0; t < k_; ++t) expDoc[t] = std::exp(ldaPsi(next[t]) - psiSum);
      doc = next;
      double change = 0;
      for (size_t t = 0; t < k_; ++t) change += std::fabs(last[t] - doc[t]);
      change /= static_cast<double>(k_);
      if (closeCall && closeStop(change, tol_)) *closeCall = true;
      if (change < tol_) break;
    }
    double s = 0;
    for (size_t t = 0; t < k_; ++t) s += doc[t];
    for (size_t t = 0; t < k_; ++t) out[t] = doc[t] / s;
  }

 private:
  size_t k_ = 0;
  std::vector<double> e_;
  double prior_ = 0.1, tol_ = 1e-3;
  size_t maxIter_ = 100;
};

}  // namespace

std::unique_ptr<Transformer> makeNmf(const StepInput& in) {
  return std::make_unique<Nmf>(in);
}

std::unique_ptr<Transformer> makeSparseCoder(const StepInput& in) {
  return std::make_unique<SparseCoder>(in);
}

std::unique_ptr<Transformer> makeLatentDirichletAllocation(const StepInput& in) {
  return std::make_unique<LatentDirichletAllocation>(in);
}

}  // namespace learnkit

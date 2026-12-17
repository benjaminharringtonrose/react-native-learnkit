// Kernel SVMs: SVC, NuSVC, SVR, NuSVR, OneClassSVM, as scikit-learn's
// bundled libsvm predicts with them (sklearn/svm/src/libsvm/svm.cpp:
// k_function, predict_values, predict_probability, multiclass_probability).
//
// libsvm takes its dot products through BLAS (ddot), whose summation order
// depends on the library and CPU, so outputs match within the tolerance,
// as PCA's do; the sums over support vectors are in libsvm's order.
//
// Core file: C++17.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "JsonValue.h"
#include "Params.h"
#include "Steps.h"

#if defined(__clang__)
#pragma clang fp contract(off)
#endif

namespace learnkit {

namespace {

using namespace params;

enum class KernelType { Linear, Poly, Rbf, Sigmoid };

// libsvm's powi: square-and-multiply.
double powi(double base, int times) {
  double tmp = base, ret = 1.0;
  for (int t = times; t > 0; t /= 2) {
    if (t % 2 == 1) ret *= tmp;
    tmp = tmp * tmp;
  }
  return ret;
}

class Svm : public Estimator {
 public:
  explicit Svm(const StepInput& in) : Estimator(in) {
    const size_t w = in.width();
    const Value& sv = member(in.json, "support_vectors", in.path);
    if (!sv.isArray() || sv.size() == 0) {
      fail("'" + in.path + "support_vectors' must be a non-empty array of rows");
    }
    l_ = sv.size();
    sv_ = matrix(in.json, "support_vectors", in.path, l_, w);
    for (double v : sv_) {
      if (!std::isfinite(v)) fail("'" + in.path + "support_vectors' must hold finite numbers");
    }
    const std::string& kernel = string(in.json, "kernel", in.path);
    if (kernel == "linear") {
      kernel_ = KernelType::Linear;
    } else if (kernel == "poly") {
      kernel_ = KernelType::Poly;
    } else if (kernel == "rbf") {
      kernel_ = KernelType::Rbf;
    } else if (kernel == "sigmoid") {
      kernel_ = KernelType::Sigmoid;
    } else {
      fail("'" + in.path + "kernel' must be 'linear', 'poly', 'rbf' or 'sigmoid' (got '" + kernel + "')");
    }
    gamma_ = finite(in, "gamma");
    coef0_ = finite(in, "coef0");
    degree_ = static_cast<int>(wholeNumber(number(in.json, "degree", in.path), in.path + "degree", 0, 1000));
  }

  bool acceptsMissing() const override { return false; }

 protected:
  double finite(const StepInput& in, const char* name) const {
    const double v = number(in.json, name, in.path);
    if (!std::isfinite(v)) fail("'" + in.path + name + "' must be a finite number");
    return v;
  }

  // Kernel values K(x, sv_i) for every support vector, and, with `size`,
  // the size of the error each may carry (its terms' size, times how much
  // the kernel magnifies it), for tolerances.
  void kernels(const double* x, double* k, double* size) const {
    const size_t w = inputWidth();
    for (size_t i = 0; i < l_; ++i) {
      const double* y = &sv_[i * w];
      double s = 0, terms = 0;
      if (kernel_ == KernelType::Rbf) {
        for (size_t j = 0; j < w; ++j) {
          const double d = x[j] - y[j];
          s += d * d;
        }
        k[i] = std::exp(-gamma_ * s);
        if (size) size[i] = std::fabs(k[i]) * (1 + std::fabs(gamma_) * s);
        continue;
      }
      for (size_t j = 0; j < w; ++j) {
        s += x[j] * y[j];
        if (size) terms += std::fabs(x[j] * y[j]);
      }
      switch (kernel_) {
        case KernelType::Linear:
          k[i] = s;
          if (size) size[i] = terms;
          break;
        case KernelType::Poly: {
          const double base = gamma_ * s + coef0_;
          k[i] = powi(base, degree_);
          if (size) {
            // d(base^n) = n base^(n-1) d(base), and d(base) ~ |gamma| terms.
            const double grow = degree_ == 0 ? 0 : degree_ * std::fabs(powi(base, degree_ - 1));
            size[i] = std::fabs(k[i]) + grow * (std::fabs(gamma_) * terms + std::fabs(coef0_));
          }
          break;
        }
        case KernelType::Sigmoid:
          k[i] = std::tanh(gamma_ * s + coef0_);
          if (size) size[i] = std::fabs(k[i]) + std::fabs(gamma_) * terms + std::fabs(coef0_);
          break;
        case KernelType::Rbf:
          break;
      }
    }
  }

  size_t l_ = 0;
  std::vector<double> sv_;
  KernelType kernel_ = KernelType::Rbf;
  double gamma_ = 0, coef0_ = 0;
  int degree_ = 3;
};

// SVR, NuSVR, OneClassSVM: one decision, sum_i coef_i K(x, sv_i) - rho.
class SvmOneOutput : public Svm {
 public:
  SvmOneOutput(const StepInput& in, bool oneClass) : Svm(in), oneClass_(oneClass) {
    coef_ = numbersOf(member(in.json, "dual_coef", in.path), in.path + "dual_coef", l_, "support_vectors has");
    for (double v : coef_) {
      if (!std::isfinite(v)) fail("'" + in.path + "dual_coef' must hold finite numbers");
    }
    rho_ = finite(in, "rho");
    if (oneClass_) offset_ = finite(in, "offset");
  }

  bool isClassifier() const override { return false; }
  bool supports(Method m) const override {
    if (!oneClass_) return m == Method::Predict;
    return m == Method::Predict || m == Method::DecisionFunction || m == Method::ScoreSamples;
  }
  size_t width(Method) const override { return 1; }

  void compute(Method m, const double* x, double* out) const override {
    const double dec = decision(x, nullptr);
    if (!oneClass_ || m == Method::DecisionFunction) {
      out[0] = dec;
    } else if (m == Method::ScoreSamples) {
      out[0] = dec + offset_;
    } else {
      out[0] = dec > 0 ? 1 : -1;
    }
  }

  double magnitude(const double* x) const override {
    double scale = 0;
    decision(x, &scale);
    return scale + (oneClass_ ? std::fabs(offset_) : 0);
  }

 private:
  double decision(const double* x, double* scale) const {
    std::vector<double> k(l_), size(scale ? l_ : 0);
    kernels(x, k.data(), scale ? size.data() : nullptr);
    double sum = 0;
    for (size_t i = 0; i < l_; ++i) sum += coef_[i] * k[i];
    sum -= rho_;
    if (scale) {
      *scale = std::fabs(rho_);
      for (size_t i = 0; i < l_; ++i) *scale += std::fabs(coef_[i]) * size[i];
    }
    return sum;
  }

  bool oneClass_;
  std::vector<double> coef_;
  double rho_ = 0, offset_ = 0;
};

// SVC, NuSVC: one decision per pair of classes i < j (libsvm's order),
// predict by votes; scikit-learn's decision_function shapes them.
class SvmClassifier : public Svm {
 public:
  explicit SvmClassifier(const StepInput& in) : Svm(in), n_(in.numClasses) {
    if (n_ < 2) fail("'" + in.path + "' needs at least 2 classes");
    const std::vector<int64_t> counts = integers(in.json, "n_support", in.path, n_, 0, static_cast<int64_t>(l_));
    size_t total = 0;
    start_.resize(n_);
    nSv_.resize(n_);
    for (size_t c = 0; c < n_; ++c) {
      start_[c] = total;
      nSv_[c] = static_cast<size_t>(counts[c]);
      total += nSv_[c];
    }
    if (total != l_) {
      fail("'" + in.path + "n_support' adds up to " + std::to_string(total) + ", but support_vectors has " +
           std::to_string(l_) + " rows");
    }
    coef_ = matrix(in.json, "dual_coef", in.path, n_ - 1, l_);
    for (double v : coef_) {
      if (!std::isfinite(v)) fail("'" + in.path + "dual_coef' must hold finite numbers");
    }
    pairs_ = n_ * (n_ - 1) / 2;
    rho_ = numbersOf(member(in.json, "rho", in.path), in.path + "rho", pairs_, "the pairs of classes number");
    for (double v : rho_) {
      if (!std::isfinite(v)) fail("'" + in.path + "rho' must hold finite numbers");
    }
    const std::string& shape = string(in.json, "decision_function_shape", in.path);
    if (shape != "ovr" && shape != "ovo") {
      fail("'" + in.path + "decision_function_shape' must be 'ovr' or 'ovo' (got '" + shape + "')");
    }
    ovr_ = shape == "ovr";
    breakTies_ = boolean(in.json, "break_ties", in.path);
    if (breakTies_ && !ovr_) fail("'" + in.path + "break_ties' needs decision_function_shape 'ovr'");
    const Value& a = member(in.json, "prob_a", in.path);
    if (!a.isNull()) {
      probA_ = numbersOf(a, in.path + "prob_a", pairs_, "the pairs of classes number");
      probB_ = numbersOf(member(in.json, "prob_b", in.path), in.path + "prob_b", pairs_, "the pairs of classes number");
      for (size_t p = 0; p < pairs_; ++p) {
        if (!std::isfinite(probA_[p]) || !std::isfinite(probB_[p])) {
          fail("'" + in.path + "prob_a' and 'prob_b' must hold finite numbers");
        }
      }
    }
  }

  bool isClassifier() const override { return true; }
  bool supports(Method m) const override {
    return m == Method::Predict || m == Method::DecisionFunction || (m == Method::PredictProba && !probA_.empty());
  }
  size_t width(Method m) const override {
    if (m == Method::Predict) return 1;
    if (m == Method::PredictProba) return n_;
    if (n_ == 2) return 1;
    return ovr_ ? n_ : pairs_;
  }

  void compute(Method m, const double* x, double* out) const override {
    std::vector<double> dec(pairs_);
    decisions(x, dec.data(), nullptr);
    if (m == Method::PredictProba) {
      probabilities(dec.data(), out, nullptr);
    } else if (m == Method::DecisionFunction) {
      if (n_ == 2) {
        out[0] = -dec[0];
      } else if (ovr_) {
        ovrDecision(dec.data(), out);
      } else {
        std::copy(dec.begin(), dec.end(), out);
      }
    } else if (breakTies_ && n_ > 2) {
      std::vector<double> d(n_);
      ovrDecision(dec.data(), d.data());
      out[0] = static_cast<double>(std::max_element(d.begin(), d.end()) - d.begin());
    } else {
      // libsvm's votes: pair (i, j) votes i when its decision is above 0.
      std::vector<int> vote(n_);
      size_t p = 0;
      for (size_t i = 0; i < n_; ++i) {
        for (size_t j = i + 1; j < n_; ++j, ++p) ++vote[dec[p] > 0 ? i : j];
      }
      size_t best = 0;
      for (size_t c = 1; c < n_; ++c) {
        if (vote[c] > vote[best]) best = c;
      }
      out[0] = static_cast<double>(best);
    }
  }

  double magnitude(const double* x) const override {
    std::vector<double> dec(pairs_);
    double scale = 0;
    decisions(x, dec.data(), &scale);
    return scale;
  }

  // The decisions predict follows: two classes, the one decision (class 1
  // above 0, as -dec); more, the ovr decision.
  bool predictScores(const double* x, std::vector<double>& out) const override {
    std::vector<double> dec(pairs_);
    decisions(x, dec.data(), nullptr);
    if (n_ == 2) {
      out.assign(1, -dec[0]);
      return true;
    }
    out.resize(n_);
    ovrDecision(dec.data(), out.data());
    return true;
  }

  // Platt's coupling stops when its error drops below a threshold; when
  // one of its steps lands within a hair of the threshold, scikit-learn's
  // last bits decide how many steps it takes.
  bool unsettled(const double* x) const override {
    if (probA_.empty()) return false;
    std::vector<double> dec(pairs_), p(n_);
    decisions(x, dec.data(), nullptr);
    bool near = false;
    probabilities(dec.data(), p.data(), &near);
    return near;
  }

 private:
  void decisions(const double* x, double* dec, double* scale) const {
    std::vector<double> k(l_), size(scale ? l_ : 0);
    kernels(x, k.data(), scale ? size.data() : nullptr);
    if (scale) *scale = 0;
    size_t p = 0;
    for (size_t i = 0; i < n_; ++i) {
      for (size_t j = i + 1; j < n_; ++j, ++p) {
        const double* coef1 = &coef_[(j - 1) * l_];
        const double* coef2 = &coef_[i * l_];
        double sum = 0, s = std::fabs(rho_[p]);
        for (size_t t = start_[i]; t < start_[i] + nSv_[i]; ++t) {
          sum += coef1[t] * k[t];
          if (scale) s += std::fabs(coef1[t]) * size[t];
        }
        for (size_t t = start_[j]; t < start_[j] + nSv_[j]; ++t) {
          sum += coef2[t] * k[t];
          if (scale) s += std::fabs(coef2[t]) * size[t];
        }
        sum -= rho_[p];
        dec[p] = sum;
        if (scale) *scale = std::max(*scale, s);
      }
    }
  }

  // scikit-learn's _ovr_decision_function(dec < 0, -dec, n_classes).
  void ovrDecision(const double* dec, double* out) const {
    std::vector<double> votes(n_), conf(n_);
    size_t p = 0;
    for (size_t i = 0; i < n_; ++i) {
      for (size_t j = i + 1; j < n_; ++j, ++p) {
        const double c = -dec[p];
        conf[i] -= c;
        conf[j] += c;
        if (dec[p] < 0) {
          votes[j] += 1;
        } else {
          votes[i] += 1;
        }
      }
    }
    for (size_t c = 0; c < n_; ++c) out[c] = votes[c] + conf[c] / (3 * (std::fabs(conf[c]) + 1));
  }

  static double sigmoidPredict(double decision, double a, double b) {
    const double fApB = decision * a + b;
    if (fApB >= 0) return std::exp(-fApB) / (1.0 + std::exp(-fApB));
    return 1.0 / (1 + std::exp(fApB));
  }

  // libsvm's predict_probability and multiclass_probability. `near` reports
  // a stopping test within a hair of its threshold.
  void probabilities(const double* dec, double* p, bool* near) const {
    const size_t k = n_;
    const double minProb = 1e-7;
    std::vector<double> r(k * k);
    size_t q = 0;
    for (size_t i = 0; i < k; ++i) {
      for (size_t j = i + 1; j < k; ++j, ++q) {
        r[i * k + j] = std::min(std::max(sigmoidPredict(dec[q], probA_[q], probB_[q]), minProb), 1 - minProb);
        r[j * k + i] = 1 - r[i * k + j];
      }
    }
    const int maxIter = std::max(100, static_cast<int>(k));
    const double eps = 0.005 / static_cast<double>(k);
    std::vector<double> Q(k * k), Qp(k);
    for (size_t t = 0; t < k; ++t) {
      p[t] = 1.0 / static_cast<double>(k);
      Q[t * k + t] = 0;
      for (size_t j = 0; j < t; ++j) {
        Q[t * k + t] += r[j * k + t] * r[j * k + t];
        Q[t * k + j] = Q[j * k + t];
      }
      for (size_t j = t + 1; j < k; ++j) {
        Q[t * k + t] += r[j * k + t] * r[j * k + t];
        Q[t * k + j] = -r[j * k + t] * r[t * k + j];
      }
    }
    for (int iter = 0; iter < maxIter; ++iter) {
      double pQp = 0;
      for (size_t t = 0; t < k; ++t) {
        Qp[t] = 0;
        for (size_t j = 0; j < k; ++j) Qp[t] += Q[t * k + j] * p[j];
        pQp += p[t] * Qp[t];
      }
      double maxError = 0;
      for (size_t t = 0; t < k; ++t) maxError = std::max(maxError, std::fabs(Qp[t] - pQp));
      if (near && std::fabs(maxError - eps) <= 1e-6 * eps) *near = true;
      if (maxError < eps) break;
      for (size_t t = 0; t < k; ++t) {
        const double diff = (-Qp[t] + pQp) / Q[t * k + t];
        p[t] += diff;
        pQp = (pQp + diff * (diff * Q[t * k + t] + 2 * Qp[t])) / (1 + diff) / (1 + diff);
        for (size_t j = 0; j < k; ++j) {
          Qp[j] = (Qp[j] + diff * Q[t * k + j]) / (1 + diff);
          p[j] /= (1 + diff);
        }
      }
    }
  }

  size_t n_, pairs_ = 0;
  std::vector<size_t> start_, nSv_;
  std::vector<double> coef_, rho_, probA_, probB_;
  bool ovr_ = true;
  bool breakTies_ = false;
};

}  // namespace

std::unique_ptr<Estimator> makeSvmClassifier(const StepInput& in) {
  return std::make_unique<SvmClassifier>(in);
}
std::unique_ptr<Estimator> makeSvmRegressor(const StepInput& in) {
  return std::make_unique<SvmOneOutput>(in, false);
}
std::unique_ptr<Estimator> makeOneClassSvm(const StepInput& in) {
  return std::make_unique<SvmOneOutput>(in, true);
}

}  // namespace learnkit

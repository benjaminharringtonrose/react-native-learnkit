// Gaussian processes (0.19): GaussianProcessRegressor (predict, and
// predict(return_std=True) and return_cov=True) and
// GaussianProcessClassifier (the Laplace approximation; one-vs-rest for
// several classes), over scikit-learn's kernel objects: RBF, Matern,
// RationalQuadratic, ExpSineSquared, DotProduct, ConstantKernel,
// WhiteKernel, and their sums, products and powers.
//
// scikit-learn computes the kernels with scipy's cdist (in the runtime's
// order) but multiplies and solves through BLAS and LAPACK, so the outputs
// match within the parity tolerance. A triangular solve can magnify
// rounding by the factor's condition, so the tolerance scale follows the
// solve's terms (see Solve below).
//
// Core file: C++17.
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

constexpr double kPi = 3.14159265358979323846;
constexpr size_t kMaxPoints = size_t(1) << 16;  // n x n factors: 2^32 values at most
constexpr size_t kMaxDepth = 32;                // nested sums and products

double finiteNumber(const Value& obj, const char* key, const std::string& path) {
  const double v = number(obj, key, path);
  if (!std::isfinite(v)) fail("'" + path + key + "' must be a finite number");
  return v;
}

// K_nu(x), the modified Bessel function of the second kind, for x > 0:
// the trapezoidal rule on K_nu(x) = integral over t >= 0 of
// exp(-x cosh t) cosh(nu t), whose error falls exponentially with the
// step for an integrand this smooth. The step keeps the strip where the
// integrand stays small wide enough (h < pi / sqrt(20 X), X = hypot(x, nu)
// the size of x cosh t where the integrand peaks). Within 1e-11 of scipy's
// kv for nu up to 35 and x from 1e-10 to 600.
double besselK(double nu, double x) {
  if (!(x > 0)) return x == 0 ? INFINITY : NAN;
  if (std::isinf(x)) return 0;
  nu = std::fabs(nu);
  const double h = std::fmin(0.25, 0.8 * kPi / std::sqrt(20 * std::hypot(x, nu)));
  // log of exp(-x cosh t) cosh(nu t); scaled by exp(x) to keep large x in range.
  const auto logTerm = [&](double t) {
    const double z = nu * t;
    const double logCosh = z + std::log1p(std::exp(-2 * z)) - 0.69314718055994530942;
    // -x (cosh t - 1) = -2 x sinh(t / 2)^2, without cancellation.
    const double s = std::sinh(t / 2);
    return -2 * x * s * s + logCosh;
  };
  double sum = 0.5 * std::exp(logTerm(0));
  double previous = logTerm(0);
  for (int i = 1; i < 200000; ++i) {
    const double lt = logTerm(i * h);
    const double term = std::exp(lt);
    sum += term;
    if (lt < previous && term < 1e-18 * sum) break;
    previous = lt;
  }
  return sum * h * std::exp(-x);
}

double positiveNumber(const Value& obj, const char* key, const std::string& path) {
  const double v = number(obj, key, path);
  if (!(v > 0) || !std::isfinite(v)) fail("'" + path + key + "' must be a positive number");
  return v;
}

// ---------------------------------------------------------------------------
// Kernels. value() is k(x, y); `same` says x and y are one row of a call
// with itself (kernel(X)'s diagonal, and diag(X)), where WhiteKernel adds
// its noise; between different rows (kernel(X, Y), or two rows of a call)
// it adds nothing. `size`, when given, receives the size of the terms
// behind the value, for the tolerance.
// ---------------------------------------------------------------------------

class GpKernel {
 public:
  virtual ~GpKernel() = default;
  virtual double value(const double* x, const double* y, bool same, double* size) const = 0;
};

std::unique_ptr<GpKernel> readKernel(const Value& json, const std::string& path, size_t width, size_t depth);

class ConstantKernel : public GpKernel {
 public:
  ConstantKernel(const Value& json, const std::string& path) : c_(finiteNumber(json, "constant_value", path)) {}
  double value(const double*, const double*, bool, double* size) const override {
    if (size) *size = std::fabs(c_);
    return c_;
  }

 private:
  double c_;
};

class WhiteKernel : public GpKernel {
 public:
  WhiteKernel(const Value& json, const std::string& path) : noise_(finiteNumber(json, "noise_level", path)) {}
  double value(const double*, const double*, bool same, double* size) const override {
    const double v = same ? noise_ : 0.0;
    if (size) *size = std::fabs(v);
    return v;
  }

 private:
  double noise_;
};

// The stationary kernels: a function of the distance between x and y, each
// column first divided by its length scale (one for all, or one each).
class Stationary : public GpKernel {
 public:
  enum class Kind { Rbf, Matern, RationalQuadratic, ExpSineSquared };

  Stationary(const Value& json, const std::string& path, size_t width, Kind kind) : kind_(kind), width_(width) {
    scales_ = numberArray(member(json, "length_scale", path), path + "length_scale");
    const bool isotropicOnly = kind == Kind::RationalQuadratic || kind == Kind::ExpSineSquared;
    if (scales_.size() != 1 && (isotropicOnly || scales_.size() != width)) {
      fail("'" + path + "length_scale' must have " +
           (isotropicOnly ? std::string("1 value") : "1 value or " + std::to_string(width) + " (one per column)"));
    }
    for (size_t j = 0; j < scales_.size(); ++j) {
      if (!(scales_[j] > 0) || !std::isfinite(scales_[j])) {
        fail("'" + path + "length_scale[" + std::to_string(j) + "]' must be a positive number");
      }
    }
    if (kind == Kind::Matern) {
      const Value& nu = member(json, "nu", path);
      nu_ = nu.isNull() ? INFINITY : number(json, "nu", path);
      // Other values (0.22) through the Bessel function, up to 100 (it
      // bounds the integral's steps; gamma overflows past 171).
      if (!(nu_ == INFINITY || (nu_ > 0 && nu_ <= 100))) {
        fail("'" + path + "nu' must be a positive number up to 100, or null (infinity)");
      }
      if (nu_ != 0.5 && nu_ != 1.5 && nu_ != 2.5 && nu_ != INFINITY) {
        general_ = (std::pow(2.0, 1.0 - nu_)) / std::tgamma(nu_);  // (2 ** (1.0 - nu)) / gamma(nu)
      }
    } else if (kind == Kind::RationalQuadratic) {
      alpha_ = positiveNumber(json, "alpha", path);
    } else if (kind == Kind::ExpSineSquared) {
      period_ = positiveNumber(json, "periodicity", path);
    }
  }

  double value(const double* x, const double* y, bool same, double* size) const override {
    // cdist(X / l, Y / l, "sqeuclidean"): columns in order.
    double sq = 0;
    for (size_t j = 0; j < width_; ++j) {
      const double l = scales_.size() == 1 ? scales_[0] : scales_[j];
      const double d =
          kind_ == Kind::RationalQuadratic || kind_ == Kind::ExpSineSquared ? x[j] - y[j] : x[j] / l - y[j] / l;
      sq += d * d;
    }
    double k = 0, rel = 0;
    switch (kind_) {
      case Kind::Rbf:
        k = std::exp(-.5 * sq);
        rel = 1 + sq;
        break;
      case Kind::Matern: {
        const double dist = std::sqrt(sq);
        if (nu_ == 0.5) {
          k = std::exp(-dist);
        } else if (nu_ == 1.5) {
          double t = dist * std::sqrt(3.0);
          k = (1. + t) * std::exp(-t);
        } else if (nu_ == 2.5) {
          double t = dist * std::sqrt(5.0);
          k = (1. + t + t * t / 3.0) * std::exp(-t);
        } else if (nu_ != INFINITY) {
          // K[K == 0] += eps; tmp = sqrt(2 nu) K; K = c; K *= tmp ** nu;
          // K *= kv(nu, tmp). kernel(X) sets its diagonal to 1.
          if (same) {
            k = 1;
          } else {
            const double d = dist == 0.0 ? dist + DBL_EPSILON : dist;
            const double tmp = std::sqrt(2 * nu_) * d;
            k = general_;
            k *= std::pow(tmp, nu_);
            k *= besselK(nu_, tmp);
          }
        } else {
          k = std::exp(-(dist * dist) / 2.0);
        }
        rel = 1 + 3 * (dist + sq);
        break;
      }
      case Kind::RationalQuadratic: {
        const double l = scales_[0];
        const double base = 1 + sq / (2 * alpha_ * l * l);
        k = std::pow(base, -alpha_);
        rel = 1 + alpha_ * std::fabs(std::log(base)) + sq / (l * l);
        break;
      }
      case Kind::ExpSineSquared: {
        const double l = scales_[0];
        const double dist = std::sqrt(sq);
        const double arg = kPi / period_ * dist;
        const double s = std::sin(arg) / l;
        k = std::exp(-2 * (s * s));
        rel = 1 + 4 * (std::fabs(s) * (1 + arg) / l + s * s);
        break;
      }
    }
    if (size) *size = k * rel;
    return k;
  }

 private:
  Kind kind_;
  size_t width_;
  std::vector<double> scales_;
  double nu_ = 1.5, alpha_ = 1, period_ = 1;
  double general_ = 0;  // Matern's 2 ** (1 - nu) / gamma(nu), for other nu
};

class DotProduct : public GpKernel {
 public:
  DotProduct(const Value& json, const std::string& path, size_t width)
      : width_(width), sigma0_(finiteNumber(json, "sigma_0", path)) {}
  double value(const double* x, const double* y, bool, double* size) const override {
    double dot = 0, s = 0;
    for (size_t j = 0; j < width_; ++j) {
      dot += x[j] * y[j];
      s += std::fabs(x[j] * y[j]);
    }
    const double b = sigma0_ * sigma0_;
    if (size) *size = s + b;
    return dot + b;
  }

 private:
  size_t width_;
  double sigma0_;
};

// PairwiseKernel (0.22): scikit-learn's pairwise_kernels between two rows,
// its "metric" one of linear, poly, rbf, laplacian, sigmoid, cosine, chi2,
// additive_chi2, with "gamma", "degree" and "coef0" (the kernels that take
// them read them).
class Pairwise : public GpKernel {
 public:
  enum class Kind { Linear, Poly, Rbf, Laplacian, Sigmoid, Cosine, Chi2, AdditiveChi2 };
  Pairwise(const Value& json, const std::string& path, size_t width) : width_(width) {
    const std::string& metric = string(json, "metric", path);
    if (metric == "linear") {
      kind_ = Kind::Linear;
    } else if (metric == "poly" || metric == "polynomial") {
      kind_ = Kind::Poly;
    } else if (metric == "rbf") {
      kind_ = Kind::Rbf;
    } else if (metric == "laplacian") {
      kind_ = Kind::Laplacian;
    } else if (metric == "sigmoid") {
      kind_ = Kind::Sigmoid;
    } else if (metric == "cosine") {
      kind_ = Kind::Cosine;
    } else if (metric == "chi2") {
      kind_ = Kind::Chi2;
    } else if (metric == "additive_chi2") {
      kind_ = Kind::AdditiveChi2;
    } else {
      fail("'" + path + "metric' must be linear, poly, rbf, laplacian, sigmoid, cosine, chi2 or additive_chi2 (got '" +
           metric + "')");
    }
    gamma_ = finiteNumber(json, "gamma", path);
    degree_ = finiteNumber(json, "degree", path);
    coef0_ = finiteNumber(json, "coef0", path);
  }

  double value(const double* x, const double* y, bool same, double* size) const override {
    double dot = 0, s = 0;
    switch (kind_) {
      case Kind::Rbf: {
        // euclidean_distances: |x|^2 + |y|^2 - 2 x.y, at least 0, and 0
        // for a row with itself.
        double xx = 0, yy = 0;
        for (size_t j = 0; j < width_; ++j) {
          xx += x[j] * x[j];
          yy += y[j] * y[j];
          dot += x[j] * y[j];
        }
        double d = same ? 0.0 : std::fmax(xx + yy - 2 * dot, 0.0);
        const double k = std::exp(-gamma_ * d);
        if (size) *size = k + k * gamma_ * (xx + yy + 2 * std::fabs(dot));
        return k;
      }
      case Kind::Laplacian: {
        for (size_t j = 0; j < width_; ++j) s += std::fabs(x[j] - y[j]);
        const double k = std::exp(-gamma_ * s);
        if (size) *size = k + k * gamma_ * s;
        return k;
      }
      case Kind::Chi2:
      case Kind::AdditiveChi2: {
        // _chi2_kernel_fast: -sum (x - y)^2 / (x + y), where x + y isn't 0.
        for (size_t j = 0; j < width_; ++j) {
          if (x[j] < 0 || y[j] < 0) {
            throw ValueError("column " + std::to_string(j + 1) +
                             " is negative, and the chi2 kernels take values of at least 0 (as in scikit-learn)");
          }
          const double d = x[j] - y[j];
          const double t = x[j] + y[j];
          if (t != 0) s += d * d / t;
        }
        if (kind_ == Kind::AdditiveChi2) {
          if (size) *size = s;
          return -s;
        }
        double e = -s;
        e *= gamma_;
        const double k = std::exp(e);
        if (size) *size = k + k * gamma_ * s;
        return k;
      }
      case Kind::Cosine: {
        // normalize() each row (a zero norm leaves it), then the dot.
        double nx = 0, ny = 0;
        for (size_t j = 0; j < width_; ++j) {
          nx += x[j] * x[j];
          ny += y[j] * y[j];
        }
        nx = std::sqrt(nx);
        ny = std::sqrt(ny);
        if (nx < 10 * DBL_EPSILON) nx = 1;
        if (ny < 10 * DBL_EPSILON) ny = 1;
        for (size_t j = 0; j < width_; ++j) {
          dot += (x[j] / nx) * (y[j] / ny);
          s += std::fabs((x[j] / nx) * (y[j] / ny));
        }
        if (size) *size = s;
        return dot;
      }
      default:
        break;
    }
    for (size_t j = 0; j < width_; ++j) {
      dot += x[j] * y[j];
      s += std::fabs(x[j] * y[j]);
    }
    if (kind_ == Kind::Linear) {
      if (size) *size = s;
      return dot;
    }
    double b = dot;
    b *= gamma_;
    b += coef0_;
    const double sb = gamma_ * s + std::fabs(coef0_);
    if (kind_ == Kind::Sigmoid) {
      const double k = std::tanh(b);
      if (size) *size = std::fabs(k) + sb;
      return k;
    }
    const double k = std::pow(b, degree_);
    if (size) *size = std::fabs(k) + std::fabs(degree_) * std::pow(std::fmax(std::fabs(b), sb), degree_ - 1) * sb;
    return k;
  }

 private:
  size_t width_;
  Kind kind_ = Kind::Linear;
  double gamma_ = 1, degree_ = 3, coef0_ = 1;
};

class Combined : public GpKernel {
 public:
  enum class Op { Sum, Product };
  Combined(const Value& json, const std::string& path, size_t width, size_t depth, Op op)
      : op_(op),
        k1_(readKernel(member(json, "k1", path), path + "k1.", width, depth + 1)),
        k2_(readKernel(member(json, "k2", path), path + "k2.", width, depth + 1)) {}
  double value(const double* x, const double* y, bool same, double* size) const override {
    double s1 = 0, s2 = 0;
    const double a = k1_->value(x, y, same, size ? &s1 : nullptr);
    const double b = k2_->value(x, y, same, size ? &s2 : nullptr);
    if (op_ == Op::Sum) {
      if (size) *size = s1 + s2;
      return a + b;
    }
    if (size) *size = std::fabs(a) * s2 + std::fabs(b) * s1;
    return a * b;
  }

 private:
  Op op_;
  std::unique_ptr<GpKernel> k1_, k2_;
};

class Exponentiation : public GpKernel {
 public:
  Exponentiation(const Value& json, const std::string& path, size_t width, size_t depth)
      : kernel_(readKernel(member(json, "kernel", path), path + "kernel.", width, depth + 1)),
        exponent_(finiteNumber(json, "exponent", path)) {}
  double value(const double* x, const double* y, bool same, double* size) const override {
    double s = 0;
    const double k = kernel_->value(x, y, same, size ? &s : nullptr);
    const double v = std::pow(k, exponent_);
    if (size) {
      *size = std::fabs(v) + (k != 0 ? std::fabs(exponent_ * v / k) * s : std::fabs(exponent_) * s);
    }
    return v;
  }

 private:
  std::unique_ptr<GpKernel> kernel_;
  double exponent_;
};

std::unique_ptr<GpKernel> readKernel(const Value& json, const std::string& path, size_t width, size_t depth) {
  if (depth > kMaxDepth) fail("'" + path + "' nests kernels more than " + std::to_string(kMaxDepth) + " deep");
  if (!json.isObject()) fail("'" + path + "' must be a kernel object");
  const std::string& kind = string(json, "kind", path);
  if (kind == "sum") return std::make_unique<Combined>(json, path, width, depth, Combined::Op::Sum);
  if (kind == "product") return std::make_unique<Combined>(json, path, width, depth, Combined::Op::Product);
  if (kind == "exponentiation") return std::make_unique<Exponentiation>(json, path, width, depth);
  if (kind == "constant") return std::make_unique<ConstantKernel>(json, path);
  if (kind == "white") return std::make_unique<WhiteKernel>(json, path);
  if (kind == "dot_product") return std::make_unique<DotProduct>(json, path, width);
  if (kind == "pairwise") return std::make_unique<Pairwise>(json, path, width);
  if (kind == "rbf") return std::make_unique<Stationary>(json, path, width, Stationary::Kind::Rbf);
  if (kind == "matern") return std::make_unique<Stationary>(json, path, width, Stationary::Kind::Matern);
  if (kind == "rational_quadratic") {
    return std::make_unique<Stationary>(json, path, width, Stationary::Kind::RationalQuadratic);
  }
  if (kind == "exp_sine_squared") {
    return std::make_unique<Stationary>(json, path, width, Stationary::Kind::ExpSineSquared);
  }
  fail("'" + path +
       "kind' must be sum, product, exponentiation, constant, white, dot_product, pairwise, rbf, matern, "
       "rational_quadratic or exp_sine_squared (got '" +
       kind + "')");
}

// The training points, the kernel, and a lower-triangular factor L
// (n x n) to solve L v = b with, as scikit-learn's solve_triangular (and
// GaussianProcessClassifier's solve, on the same factor) do.
class Solve {
 public:
  Solve(const Value& json, const std::string& path, size_t width, const char* factorKey) : width_(width) {
    const Value& pts = member(json, "points", path);
    if (!pts.isArray() || pts.size() == 0) fail("'" + path + "points' must be a non-empty array of rows");
    if (pts.size() > kMaxPoints) fail("'" + path + "points' has more than " + std::to_string(kMaxPoints) + " rows");
    n_ = pts.size();
    points_ = matrix(json, "points", path, n_, width);
    for (double v : points_) {
      if (!std::isfinite(v)) fail("'" + path + "points' must hold finite numbers");
    }
    kernel_ = readKernel(member(json, "kernel", path), path + "kernel.", width, 0);
    // L: row i holds its first i + 1 values (the rest are zeros).
    const Value& l = member(json, factorKey, path);
    if (!l.isArray() || l.type() != Value::Type::Array || l.size() != n_) {
      fail("'" + path + factorKey + "' must be an array of " + std::to_string(n_) +
           " rows (a lower-triangular matrix)");
    }
    factor_.resize(n_ * (n_ + 1) / 2);
    size_t at = 0;
    for (size_t i = 0; i < n_; ++i) {
      const std::string rowName = path + factorKey + "[" + std::to_string(i) + "]";
      const std::vector<double> row = numberArray(l.at(i), rowName);
      if (row.size() != i + 1) fail("'" + rowName + "' must have " + std::to_string(i + 1) + " values (row i: i + 1)");
      for (size_t j = 0; j <= i; ++j) {
        if (!std::isfinite(row[j])) fail("'" + rowName + "' must hold finite numbers");
        factor_[at++] = row[j];
      }
      if (row[i] == 0) fail("'" + rowName + "[" + std::to_string(i) + "]' (the diagonal) must not be 0");
    }
  }

  size_t points() const { return n_; }
  const GpKernel& kernel() const { return *kernel_; }

  // K[i] = k(x, points[i]) and the sizes of their terms.
  void kernelRow(const double* x, double* K, double* E) const {
    for (size_t i = 0; i < n_; ++i) K[i] = kernel_->value(x, &points_[i * width_], false, E ? &E[i] : nullptr);
  }

  // v = L^-1 b by forward substitution; s[i] the size of the terms in v[i]'s
  // sum, divided by |L[i][i]| as v[i] is. (A bound carried from row to row
  // grows without limit over a few hundred points; the parity rule's 1e-9
  // leaves room for the factor's condition, as LAPACK's order differs.)
  void forward(const double* b, const double* bs, double* v, double* s) const {
    size_t at = 0;
    for (size_t i = 0; i < n_; ++i) {
      double sum = b[i], ss = std::fabs(b[i]) + bs[i];
      for (size_t j = 0; j < i; ++j) {
        sum -= factor_[at + j] * v[j];
        ss += std::fabs(factor_[at + j] * v[j]);
      }
      const double d = factor_[at + i];
      v[i] = sum / d;
      s[i] = ss / std::fabs(d);
      at += i + 1;
    }
  }

 private:
  size_t width_, n_ = 0;
  std::vector<double> points_, factor_;
  std::unique_ptr<GpKernel> kernel_;
};

// ---------------------------------------------------------------------------
// GaussianProcessRegressor: "points" (X_train_), "kernel" (kernel_),
// "alpha" (alpha_, a row per point, a value per target), "L" (L_),
// "y_mean", "y_std" (_y_train_mean, _y_train_std per target).
// predict = y_std * (K @ alpha) + y_mean. return_std: v = L^-1 K;
// var = k(x, x) - |v|^2 (0 if below), times y_std^2; its square root.
// return_cov: k(xi, xj) - vi . vj, times y_std^2.
// ---------------------------------------------------------------------------

class GaussianProcessRegressor : public Estimator {
 public:
  explicit GaussianProcessRegressor(const StepInput& in) : Estimator(in), solve_(in.json, in.path, in.width(), "L") {
    const size_t n = solve_.points();
    const Value& a = member(in.json, "alpha", in.path);
    if (!a.isArray() || a.type() != Value::Type::Array || a.size() != n || !a.at(0).isArray()) {
      fail("'" + in.path + "alpha' must be an array of " + std::to_string(n) + " rows (a value per target)");
    }
    targets_ = a.at(0).size();
    if (targets_ == 0 || targets_ > kMaxOutputColumns) {
      fail("'" + in.path + "alpha' must have 1 to " + std::to_string(kMaxOutputColumns) + " targets");
    }
    alpha_ = matrix(in.json, "alpha", in.path, n, targets_);
    for (double v : alpha_) {
      if (!std::isfinite(v)) fail("'" + in.path + "alpha' must hold finite numbers");
    }
    yMean_ = numbers(in.json, "y_mean", in.path, targets_);
    yStd_ = numbers(in.json, "y_std", in.path, targets_);
    for (size_t t = 0; t < targets_; ++t) {
      if (!std::isfinite(yMean_[t])) fail("'" + in.path + "y_mean' must hold finite numbers");
      if (!std::isfinite(yStd_[t])) fail("'" + in.path + "y_std' must hold finite numbers");
    }
  }

  bool isClassifier() const override { return false; }
  bool supports(Method m) const override {
    return m == Method::Predict || m == Method::PredictStd || m == Method::PredictCov;
  }
  size_t width(Method) const override { return targets_; }

  void compute(Method m, const double* x, double* out) const override {
    if (m == Method::PredictStd) {
      const double var = variance(x, nullptr);
      for (size_t t = 0; t < targets_; ++t) out[t] = std::sqrt(var * (yStd_[t] * yStd_[t]));
      return;
    }
    mean(x, out, nullptr);
  }

  double magnitude(const double* x) const override {
    std::vector<double> out(targets_);
    double size = 0;
    mean(x, out.data(), &size);
    return size;
  }

  double scaleFor(Method m, const double* x) const override {
    if (m != Method::PredictStd) return magnitude(x);
    double size = 0;
    const double var = variance(x, &size);
    double most = 0;
    for (size_t t = 0; t < targets_; ++t) {
      const double f = yStd_[t] * yStd_[t];
      const double vs = size * f;
      most = std::fmax(most, vs / std::fmax(std::sqrt(var * f), std::sqrt(DBL_EPSILON * vs)));
    }
    return most;
  }

  size_t covarianceTerms() const override { return 2 * solve_.points(); }
  void covarianceRow(const double* x, double* terms) const override {
    const size_t n = solve_.points();
    std::vector<double> K(n), E(n);
    solve_.kernelRow(x, K.data(), E.data());
    solve_.forward(K.data(), E.data(), terms, terms + n);
  }
  void covariance(const double* xi, const double* ti, const double* xj, const double* tj, bool same,
                  double* out) const override {
    const size_t n = solve_.points();
    double c = solve_.kernel().value(xi, xj, same, nullptr);
    double dot = 0;
    for (size_t k = 0; k < n; ++k) dot += ti[k] * tj[k];
    c -= dot;
    for (size_t t = 0; t < targets_; ++t) out[t] = c * (yStd_[t] * yStd_[t]);
  }
  double covarianceScale(const double* xi, const double* ti, const double* xj, const double* tj) const override {
    const size_t n = solve_.points();
    double size = 0;
    solve_.kernel().value(xi, xj, true, &size);
    for (size_t k = 0; k < n; ++k) size += std::fabs(ti[k]) * tj[n + k] + std::fabs(tj[k]) * ti[n + k];
    double most = 0;
    for (double s : yStd_) most = std::fmax(most, size * s * s);
    return most;
  }

 private:
  void mean(const double* x, double* out, double* size) const {
    const size_t n = solve_.points();
    std::vector<double> K(n), E(n);
    solve_.kernelRow(x, K.data(), size ? E.data() : nullptr);
    double most = 0;
    for (size_t t = 0; t < targets_; ++t) {
      double v = 0, s = 0;
      for (size_t i = 0; i < n; ++i) {
        v += K[i] * alpha_[i * targets_ + t];
        if (size) s += (std::fabs(K[i]) + E[i]) * std::fabs(alpha_[i * targets_ + t]);
      }
      out[t] = yStd_[t] * v + yMean_[t];
      most = std::fmax(most, std::fabs(yStd_[t]) * s + std::fabs(yMean_[t]));
    }
    if (size) *size = most;
  }

  // k(x, x) - |L^-1 K|^2, at least 0; `size`, its terms' size.
  double variance(const double* x, double* size) const {
    const size_t n = solve_.points();
    std::vector<double> K(n), E(n), v(n), s(n);
    solve_.kernelRow(x, K.data(), E.data());
    solve_.forward(K.data(), E.data(), v.data(), s.data());
    double ks = 0;
    double var = solve_.kernel().value(x, x, true, &ks);
    double dot = 0, ds = 0;
    for (size_t i = 0; i < n; ++i) {
      dot += v[i] * v[i];
      ds += 2 * std::fabs(v[i]) * s[i];
    }
    var -= dot;
    if (size) *size = std::fabs(var) + ks + ds + dot;
    return var < 0 ? 0.0 : var;
  }

  Solve solve_;
  size_t targets_ = 1;
  std::vector<double> alpha_, yMean_, yStd_;
};

// ---------------------------------------------------------------------------
// GaussianProcessClassifier (Laplace): "estimators", one binary model per
// class (one-vs-rest) or one for two classes, each with "points",
// "kernel", "f_weights" (y_train_ - pi_), "W_sr" (W_sr_) and "L" (L_).
// f = K @ f_weights; v = L^-1 (W_sr * K); var = k(x, x) - |v|^2; then
// scikit-learn's five-error-function approximation of the logistic.
// ---------------------------------------------------------------------------

constexpr double kLambdas[5] = {0.41, 0.4, 0.37, 0.44, 0.39};
constexpr double kCoefs[5] = {-1854.8214151, 3516.89893646, 221.29346712, 128.12323805, -2010.49422654};

class BinaryLaplace {
 public:
  BinaryLaplace(const Value& json, const std::string& path, size_t width) : solve_(json, path, width, "L") {
    const size_t n = solve_.points();
    fWeights_ = numbers(json, "f_weights", path, n);
    wsr_ = numbers(json, "W_sr", path, n);
    for (size_t i = 0; i < n; ++i) {
      if (!std::isfinite(fWeights_[i]) || !std::isfinite(wsr_[i])) {
        fail("'" + path + "f_weights' and 'W_sr' must hold finite numbers");
      }
    }
  }

  double variance(const double* x, double* size) const {
    const size_t n = solve_.points();
    std::vector<double> K(n), b(n), bs(n), v(n), s(n);
    solve_.kernelRow(x, K.data(), bs.data());
    for (size_t i = 0; i < n; ++i) {
      b[i] = wsr_[i] * K[i];
      bs[i] = std::fabs(wsr_[i]) * bs[i];
    }
    solve_.forward(b.data(), bs.data(), v.data(), s.data());
    double ks = 0;
    const double k = solve_.kernel().value(x, x, true, &ks);
    double dot = 0, ds = 0;
    for (size_t i = 0; i < n; ++i) {
      dot += v[i] * v[i];
      ds += 2 * std::fabs(v[i]) * s[i];
    }
    *size = ks + ds + dot;
    return k - dot;
  }

  // The latent mean f (its size in fs).
  double latent(const double* x, double* fs) const {
    const size_t n = solve_.points();
    std::vector<double> K(n), E(n);
    solve_.kernelRow(x, K.data(), E.data());
    double f = 0, s = 0;
    for (size_t i = 0; i < n; ++i) {
      f += K[i] * fWeights_[i];
      s += (std::fabs(K[i]) + E[i]) * std::fabs(fWeights_[i]);
    }
    if (fs) *fs = s;
    return f;
  }

  // Whether the latent variance is within rounding of 0 or below, where
  // scikit-learn's probability is NaN or rests on cancellation.
  bool unsettled(const double* x) const {
    double size = 0;
    const double var = variance(x, &size);
    return !(var > 1e-9 * size);
  }

  double proba(const double* x, double* size) const {
    const size_t n = solve_.points();
    std::vector<double> K(n), E(n), b(n), bs(n), v(n), s(n);
    solve_.kernelRow(x, K.data(), E.data());
    double f = 0, fs = 0;
    for (size_t i = 0; i < n; ++i) {
      f += K[i] * fWeights_[i];
      fs += (std::fabs(K[i]) + E[i]) * std::fabs(fWeights_[i]);
      b[i] = wsr_[i] * K[i];
      bs[i] = std::fabs(wsr_[i]) * E[i];
    }
    solve_.forward(b.data(), bs.data(), v.data(), s.data());
    double ks = 0;
    double var = solve_.kernel().value(x, x, true, &ks);
    double dot = 0, ds = 0;
    for (size_t i = 0; i < n; ++i) {
      dot += v[i] * v[i];
      ds += 2 * std::fabs(v[i]) * s[i];
    }
    var -= dot;
    const double alpha = 1 / (2 * var);
    double pi = 0, terms = 0;
    for (size_t l = 0; l < 5; ++l) {
      const double lam = kLambdas[l];
      const double gamma = lam * f;
      const double integral = std::sqrt(kPi / alpha) * std::erf(gamma * std::sqrt(alpha / (alpha + lam * lam))) /
                              (2 * std::sqrt(var * 2 * kPi));
      pi += kCoefs[l] * integral;
      terms += std::fabs(kCoefs[l] * integral);
    }
    double coefSum = 0;
    for (double c : kCoefs) coefSum += c;
    pi += 0.5 * coefSum;
    // pi_star moves at most a quarter as far as f, and with the variance.
    if (size) *size = terms + 0.5 * std::fabs(coefSum) + fs + (ks + ds + dot) / std::fmax(var, DBL_EPSILON);
    return pi;
  }

 private:
  Solve solve_;
  std::vector<double> fWeights_, wsr_;
};

class GaussianProcessClassifier : public Estimator {
 public:
  explicit GaussianProcessClassifier(const StepInput& in) : Estimator(in), c_(in.numClasses) {
    const Value& list = array(in.json, "estimators", in.path);
    const size_t expected = c_ == 2 ? 1 : c_;
    if (list.size() != expected) {
      fail("'" + in.path + "estimators' must have " + std::to_string(expected) + " entries for " + std::to_string(c_) +
           " classes");
    }
    for (size_t k = 0; k < expected; ++k) {
      models_.emplace_back(list.at(k), in.path + "estimators[" + std::to_string(k) + "].", in.width());
    }
  }

  bool isClassifier() const override { return true; }
  bool supports(Method m) const override { return m == Method::Predict || m == Method::PredictProba; }
  size_t width(Method m) const override { return m == Method::Predict ? 1 : c_; }

  void compute(Method m, const double* x, double* out) const override {
    if (c_ == 2) {
      if (m == Method::Predict) {
        out[0] = models_[0].latent(x, nullptr) > 0 ? 1 : 0;
      } else {
        const double pi = models_[0].proba(x, nullptr);
        out[0] = 1 - pi;
        out[1] = pi;
      }
      return;
    }
    std::vector<double> p(c_);
    for (size_t k = 0; k < c_; ++k) p[k] = models_[k].proba(x, nullptr);
    if (m == Method::Predict) {
      // OneVsRestClassifier: the last class with the largest value.
      size_t best = 0;
      for (size_t k = 1; k < c_; ++k) {
        if (p[k] >= p[best]) best = k;
      }
      out[0] = static_cast<double>(best);
      return;
    }
    double sum = 0;
    for (double v : p) sum += v;
    for (size_t k = 0; k < c_; ++k) out[k] = p[k] / sum;
  }

  double magnitude(const double* x) const override {
    double most = 1;
    for (const auto& b : models_) {
      double s = 0;
      b.proba(x, &s);
      most = std::fmax(most, s);
    }
    return most;
  }

  bool unsettled(const double* x) const override {
    for (const auto& b : models_) {
      if (b.unsettled(x)) return true;
    }
    return false;
  }

  bool predictScores(const double* x, std::vector<double>& out) const override {
    out.clear();
    if (c_ == 2) {
      out.push_back(models_[0].latent(x, nullptr));
      return true;
    }
    for (const auto& b : models_) out.push_back(b.proba(x, nullptr));
    return true;
  }

 private:
  size_t c_;
  std::vector<BinaryLaplace> models_;
};

}  // namespace

std::unique_ptr<Estimator> makeGaussianProcessRegressor(const StepInput& in) {
  return std::make_unique<GaussianProcessRegressor>(in);
}
std::unique_ptr<Estimator> makeGaussianProcessClassifier(const StepInput& in) {
  return std::make_unique<GaussianProcessClassifier>(in);
}

}  // namespace learnkit

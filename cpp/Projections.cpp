// Fitted linear projections beyond PCA: FastICA, FactorAnalysis, the random
// projections, NeighborhoodComponentsAnalysis, the PLS family (PLSSVD; and
// PLSRegression, PLSCanonical and CCA, which also predict) and
// LinearDiscriminantAnalysis (a classifier whose transform is one); and,
// from part 2 of 0.17, the kernel maps (KernelPCA, Nystroem), the kernel
// approximations, BernoulliRBM and FeatureAgglomeration; from 0.18, Isomap
// and LocallyLinearEmbedding (a neighbour search, then closed forms).
//
// Each is a chain of matrix products, which scikit-learn computes through
// BLAS, so the outputs match within the parity tolerance (exact() is false),
// scaled by the size of the terms each product sums.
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

// A matrix with one row of `cols` weights per output, read from `v`.
// At most `maxRows` rows (an output each, or a stored point).
std::vector<std::vector<double>> readRows(const Value& v, const std::string& name, size_t cols,
                                          size_t maxRows = kMaxOutputColumns) {
  if (!v.isArray() || v.type() != Value::Type::Array || v.size() == 0) {
    fail("'" + name + "' must be a non-empty array of rows");
  }
  if (v.size() > maxRows) {
    fail("'" + name + "' has more than " + std::to_string(maxRows) + " rows");
  }
  std::vector<std::vector<double>> out;
  out.reserve(v.size());
  for (size_t i = 0; i < v.size(); ++i) {
    const std::string rowName = name + "[" + std::to_string(i) + "]";
    std::vector<double> row = numberArray(v.at(i), rowName);
    if (row.size() != cols) fail("'" + rowName + "' must have " + std::to_string(cols) + " values");
    for (size_t j = 0; j < cols; ++j) {
      if (!std::isfinite(row[j])) fail("'" + rowName + "[" + std::to_string(j) + "]' must be a finite number");
    }
    out.push_back(std::move(row));
  }
  return out;
}

// `n` finite numbers, or empty when the value is null or absent.
std::vector<double> optionalFinite(const Value& obj, const char* key, const std::string& path, size_t n,
                                   const char* what) {
  const Value* v = obj.find(key);
  if (!v || v->isNull()) return {};
  std::vector<double> out = numbersOf(*v, path + key, n, what);
  for (size_t i = 0; i < out.size(); ++i) {
    if (!std::isfinite(out[i])) fail("'" + path + key + "[" + std::to_string(i) + "]' must be a finite number");
  }
  return out;
}

// One matrix product of a chain: out[i] = sum over j of in[j] * weights[i][j]
// (left to right), then + offset[i].
struct LinearMap {
  std::vector<std::vector<double>> weights;
  std::vector<double> offset;  // empty: none

  size_t outputs() const { return weights.size(); }
  size_t inputs() const { return weights[0].size(); }

  void apply(const double* in, double* out) const {
    for (size_t i = 0; i < weights.size(); ++i) {
      const std::vector<double>& w = weights[i];
      double sum = 0;
      for (size_t j = 0; j < w.size(); ++j) sum += in[j] * w[j];
      if (!offset.empty()) sum += offset[i];
      out[i] = sum;
    }
  }

  // The sizes of the terms behind each output, from those behind the inputs.
  void sizes(const double* in, double* out) const {
    for (size_t i = 0; i < weights.size(); ++i) {
      const std::vector<double>& w = weights[i];
      double sum = 0;
      for (size_t j = 0; j < w.size(); ++j) sum += in[j] * std::fabs(w[j]);
      if (!offset.empty()) sum += std::fabs(offset[i]);
      out[i] = sum;
    }
  }
};

// "maps": [{"weights": [[...] per output], "offset": null | [...]}], applied
// in order to `width` values.
std::vector<LinearMap> readMaps(const Value& obj, const char* key, const std::string& path, size_t width) {
  const Value& maps = array(obj, key, path);
  if (maps.size() == 0) fail("'" + path + key + "' must not be empty");
  if (maps.size() > 8) fail("'" + path + key + "' has more than 8 maps");
  std::vector<LinearMap> out;
  size_t in = width;
  for (size_t m = 0; m < maps.size(); ++m) {
    const std::string mapPath = path + key + "[" + std::to_string(m) + "].";
    const Value& map = maps.at(m);
    if (!map.isObject()) fail("'" + path + key + "[" + std::to_string(m) + "]' must be an object");
    LinearMap lm;
    lm.weights = readRows(member(map, "weights", mapPath), mapPath + "weights", in);
    lm.offset = optionalFinite(map, "offset", mapPath, lm.outputs(), "'weights' has rows:");
    in = lm.outputs();
    out.push_back(std::move(lm));
  }
  return out;
}

// A projection: x - mean, / scale (each optional, per input column), then
// the maps. Its inverse, where the file has one ("inverse": {"maps"}), runs
// those maps from the output back to the input's width, then * scale and
// + mean, as the PLS models and FastICA do.
class Projection {
 public:
  Projection(const Value& json, const std::string& path, size_t width) : width_(width) {
    mean_ = optionalFinite(json, "mean", path, width, "the step receives columns:");
    scale_ = optionalFinite(json, "scale", path, width, "the step receives columns:");
    for (size_t j = 0; j < scale_.size(); ++j) {
      if (scale_[j] == 0) fail("'" + path + "scale[" + std::to_string(j) + "]' must not be 0");
    }
    maps_ = readMaps(json, "maps", path, width);
    // "activation": null, or "logistic" (scipy's expit) on each output
    // (BernoulliRBM).
    const Value* activation = json.find("activation");
    if (activation && !activation->isNull()) {
      if (!activation->isString() || activation->string() != "logistic") {
        fail("'" + path + "activation' must be null or \"logistic\"");
      }
      logistic_ = true;
    }
    const Value* inverse = json.find("inverse");
    if (inverse && !inverse->isNull()) {
      if (!inverse->isObject()) fail("'" + path + "inverse' must be an object or null");
      inverse_ = readMaps(*inverse, "maps", path + "inverse.", outputs());
      if (inverse_.back().outputs() != width) {
        fail("'" + path + "inverse.maps' must end with " + std::to_string(width) + " outputs (one per column)");
      }
    }
  }

  size_t outputs() const { return maps_.back().outputs(); }
  bool hasInverse() const { return !inverse_.empty(); }

  void forward(const double* x, double* out) const {
    std::vector<double> a(x, x + width_), b;
    for (size_t j = 0; j < width_; ++j) {
      if (!mean_.empty()) a[j] -= mean_[j];
      if (!scale_.empty()) a[j] /= scale_[j];
    }
    run(maps_, a, b);
    if (logistic_) {
      for (double& v : a) v = expit(v);
    }
    std::copy(a.begin(), a.end(), out);
  }

  double magnitude(const double* x) const {
    std::vector<double> a(width_), b;
    for (size_t j = 0; j < width_; ++j) {
      double s = std::fabs(x[j]);
      if (!mean_.empty()) s += std::fabs(mean_[j]);
      if (!scale_.empty()) s /= std::fabs(scale_[j]);
      a[j] = s;
    }
    return largest(sizes(maps_, a, b));
  }

  void backward(const double* y, double* out) const {
    std::vector<double> a(y, y + outputs()), b;
    run(inverse_, a, b);
    for (size_t j = 0; j < width_; ++j) {
      double v = a[j];
      if (!scale_.empty()) v *= scale_[j];
      if (!mean_.empty()) v += mean_[j];
      out[j] = v;
    }
  }

  double backwardMagnitude(const double* y) const {
    std::vector<double> a(outputs()), b;
    for (size_t i = 0; i < a.size(); ++i) a[i] = std::fabs(y[i]);
    const std::vector<double>& s = sizes(inverse_, a, b);
    double m = 1.0;
    for (size_t j = 0; j < width_; ++j) {
      double v = s[j];
      if (!scale_.empty()) v *= std::fabs(scale_[j]);
      if (!mean_.empty()) v += std::fabs(mean_[j]);
      m = std::fmax(m, v);
    }
    return m;
  }

 private:
  // Runs `maps` on a (in place, through b).
  static void run(const std::vector<LinearMap>& maps, std::vector<double>& a, std::vector<double>& b) {
    for (const LinearMap& m : maps) {
      b.resize(m.outputs());
      m.apply(a.data(), b.data());
      a.swap(b);
    }
  }
  static const std::vector<double>& sizes(const std::vector<LinearMap>& maps, std::vector<double>& a,
                                          std::vector<double>& b) {
    for (const LinearMap& m : maps) {
      b.resize(m.outputs());
      m.sizes(a.data(), b.data());
      a.swap(b);
    }
    return a;
  }
  static double largest(const std::vector<double>& s) {
    double m = 1.0;
    for (double v : s) m = std::fmax(m, v);
    return m;
  }

  size_t width_;
  std::vector<double> mean_, scale_;
  std::vector<LinearMap> maps_, inverse_;
  bool logistic_ = false;
};

// scikit-learn's output names for these steps: the class name, lowercased,
// and the column's index (ClassNamePrefixFeaturesOutMixin).
std::vector<std::string> prefixedNames(const std::string& type, size_t n) {
  std::string prefix;
  for (char c : type) prefix += static_cast<char>(c >= 'A' && c <= 'Z' ? c - 'A' + 'a' : c);
  std::vector<std::string> names;
  for (size_t i = 0; i < n; ++i) names.push_back(prefix + std::to_string(i));
  return names;
}

const std::string& stepType(const StepInput& in) {
  return string(in.json, "type", in.path);
}

class ProjectionTransformer : public Transformer {
 public:
  // The projection's fields are in `json` (the step's own entry, or its
  // "transform" for a classifier or regressor run as a transformer).
  ProjectionTransformer(const StepInput& in, const Value& json, const std::string& path)
      : Transformer(in), p_(json, path, in.width()), score_(json, path, in.width()) {
    for (const std::string& name : prefixedNames(stepType(in), p_.outputs())) {
      outputNames_.push_back(name);
      outputKinds_.push_back(ColumnKind::Number);
    }
  }

  bool acceptsMissing() const override { return false; }
  bool exact() const override { return false; }
  void transform(const double* in, double* out) const override { p_.forward(in, out); }
  double magnitude(const double* in) const override { return p_.magnitude(in); }

  bool hasInverse() const override { return p_.hasInverse(); }
  bool inverseExact() const override { return false; }
  void inverseTransform(const double* in, double* out) const override { p_.backward(in, out); }
  double inverseMagnitude(const double* in) const override { return p_.backwardMagnitude(in); }

  // FactorAnalysis's (0.22).
  bool hasScoreSamples() const override { return score_.present(); }
  double scoreSample(const double* in) const override { return score_.score(in); }
  double scoreSampleMagnitude(const double* in) const override { return score_.magnitude(in); }

 private:
  Projection p_;
  GaussianScore score_;
};

// "transform": the projection a classifier or regressor's transform is.
const Value& transformOf(const StepInput& in) {
  const Value& t = member(in.json, "transform", in.path);
  if (!t.isObject()) fail("'" + in.path + "transform' must be an object (this " + stepType(in) + " has no transform)");
  return t;
}

// PLSRegression, PLSCanonical, CCA: "predict" a projection to the targets,
// "transform" one to the components. Both centre x by the same mean (the
// fields repeat it); transform also scales.
class PlsRegressor : public Estimator {
 public:
  explicit PlsRegressor(const StepInput& in)
      : Estimator(in),
        predict_(member(in.json, "predict", in.path), in.path + "predict.", in.width()),
        transform_(transformOf(in), in.path + "transform.", in.width()),
        names_(prefixedNames(stepType(in), transform_.outputs())) {}

  bool isClassifier() const override { return false; }
  bool supports(Method m) const override { return m == Method::Predict || m == Method::Transform; }
  size_t width(Method m) const override { return m == Method::Transform ? transform_.outputs() : predict_.outputs(); }
  void compute(Method m, const double* x, double* out) const override {
    if (m == Method::Transform) {
      transform_.forward(x, out);
    } else if (m == Method::Predict) {
      predict_.forward(x, out);
    } else {
      fail(std::string("this regressor has no ") + methodName(m));
    }
  }
  double magnitude(const double* x) const override { return predict_.magnitude(x); }
  double transformMagnitude(const double* x) const override { return transform_.magnitude(x); }
  std::vector<std::string> transformNames() const override { return names_; }

 private:
  Projection predict_, transform_;
  std::vector<std::string> names_;
};

// LinearDiscriminantAnalysis: a linear classifier ("coef", "intercept",
// "proba"), whose predict_log_proba is log(predict_proba) with 0 raised to
// the smallest normal number first, and whose transform (solvers "svd" and
// "eigen"; null for "lsqr") is a projection.
class Lda : public Estimator {
 public:
  explicit Lda(const StepInput& in) : Estimator(in), linear_(makeLinearClassifier(in)) {
    const Value* t = in.json.find("transform");
    if (t && !t->isNull()) {
      if (!t->isObject()) fail("'" + in.path + "transform' must be an object or null");
      transform_.reset(new Projection(*t, in.path + "transform.", in.width()));
      names_ = prefixedNames(stepType(in), transform_->outputs());
    }
  }

  bool isClassifier() const override { return true; }
  bool supports(Method m) const override {
    if (m == Method::Transform) return transform_ != nullptr;
    if (m == Method::PredictLogProba) return linear_->supports(Method::PredictProba);
    return linear_->supports(m);
  }
  size_t width(Method m) const override {
    if (m == Method::Transform) return transform_ ? transform_->outputs() : 0;
    if (m == Method::PredictLogProba) return linear_->width(Method::PredictProba);
    return linear_->width(m);
  }
  void compute(Method m, const double* x, double* out) const override {
    if (m == Method::Transform && transform_) {
      transform_->forward(x, out);
      return;
    }
    if (m == Method::PredictLogProba) {
      linear_->compute(Method::PredictProba, x, out);
      for (size_t k = 0; k < width(m); ++k) {
        if (out[k] == 0.0) out[k] += DBL_MIN;
        out[k] = std::log(out[k]);
      }
      return;
    }
    linear_->compute(m, x, out);
  }
  double magnitude(const double* x) const override { return linear_->magnitude(x); }
  double transformMagnitude(const double* x) const override { return transform_ ? transform_->magnitude(x) : 1.0; }
  std::vector<std::string> transformNames() const override { return names_; }
  bool predictScores(const double* x, std::vector<double>& out) const override {
    return linear_->predictScores(x, out);
  }

 private:
  std::unique_ptr<Estimator> linear_;
  std::unique_ptr<Projection> transform_;
  std::vector<std::string> names_;
};

// ---------------------------------------------------------------------------
// Kernel maps: KernelPCA and Nystroem. scikit-learn's pairwise kernel between
// the row and stored points, then (KernelPCA) KernelCenterer's centring, then
// linear maps.
// ---------------------------------------------------------------------------

// Chi2 and AdditiveChi2 from 0.22 (Nystroem and KernelRidge take them).
enum class KernelKind { Linear, Poly, Rbf, Sigmoid, Cosine, Laplacian, Chi2, AdditiveChi2 };

// The most points a kernel step stores.
constexpr size_t kMaxPoints = size_t(1) << 20;

// x / sqrt(sum x^2), as sklearn's normalize (a zero norm leaves x as it is).
std::vector<double> normalized(const double* x, size_t n) {
  double sq = 0;
  for (size_t j = 0; j < n; ++j) sq += x[j] * x[j];
  double norm = std::sqrt(sq);
  if (norm < 10 * DBL_EPSILON) norm = 1;
  std::vector<double> out(x, x + n);
  for (double& v : out) v /= norm;
  return out;
}

class Kernel : public PairwiseKernel {
 public:
  Kernel(const Value& json, const std::string& path, size_t width) : width_(width) {
    const std::string& kind = string(json, "kernel", path);
    if (kind == "linear") {
      kind_ = KernelKind::Linear;
    } else if (kind == "poly") {
      kind_ = KernelKind::Poly;
    } else if (kind == "rbf") {
      kind_ = KernelKind::Rbf;
    } else if (kind == "sigmoid") {
      kind_ = KernelKind::Sigmoid;
    } else if (kind == "cosine") {
      kind_ = KernelKind::Cosine;
    } else if (kind == "laplacian") {
      kind_ = KernelKind::Laplacian;
    } else if (kind == "chi2") {
      kind_ = KernelKind::Chi2;
    } else if (kind == "additive_chi2") {
      kind_ = KernelKind::AdditiveChi2;
    } else {
      fail("'" + path + "kernel' must be linear, poly, rbf, sigmoid, cosine, laplacian, chi2 or additive_chi2 (got '" +
           kind + "')");
    }
    gamma_ = finite(json, "gamma", path);
    coef0_ = finite(json, "coef0", path);
    degree_ = finite(json, "degree", path);
    points_ = readRows(member(json, "points", path), path + "points", width, kMaxPoints);
    if (chi2()) {
      for (const auto& p : points_) {
        for (double v : p) {
          if (!(v >= 0)) fail("'" + path + "points' must hold numbers of at least 0 for the " + kind + " kernel");
        }
      }
    }
    for (auto& p : points_) {
      if (kind_ == KernelKind::Rbf) {
        double sq = 0;
        for (double v : p) sq += v * v;
        norms_.push_back(sq);
      }
      if (kind_ == KernelKind::Cosine) p = normalized(p.data(), p.size());
    }
  }

  size_t points() const override { return points_.size(); }

  // K[i] = k(x, points[i]); E[i], when given, the size of the terms behind it.
  void values(const double* in, double* K, double* E) const override {
    std::vector<double> xn;
    const double* x = in;
    if (kind_ == KernelKind::Cosine) {
      xn = normalized(in, width_);
      x = xn.data();
    }
    double xx = 0;
    if (kind_ == KernelKind::Rbf) {
      for (size_t j = 0; j < width_; ++j) xx += x[j] * x[j];
    }
    if (chi2()) {
      for (size_t j = 0; j < width_; ++j) {
        if (x[j] < 0) {
          throw ValueError("column " + std::to_string(j + 1) +
                           " is negative, and the chi2 kernels take values of at least 0 (as in scikit-learn)");
        }
      }
    }
    for (size_t i = 0; i < points_.size(); ++i) {
      const std::vector<double>& p = points_[i];
      double dot = 0, size = 0;
      if (kind_ == KernelKind::Laplacian) {
        for (size_t j = 0; j < width_; ++j) dot += std::fabs(x[j] - p[j]);
        size = dot;
      } else if (chi2()) {
        // _chi2_kernel_fast: the sum of (x - y)^2 / (x + y) where x + y
        // isn't 0 (its terms are all at least 0).
        for (size_t j = 0; j < width_; ++j) {
          const double d = x[j] - p[j];
          const double s = x[j] + p[j];
          if (s != 0) dot += d * d / s;
        }
        size = dot;
      } else {
        for (size_t j = 0; j < width_; ++j) {
          dot += x[j] * p[j];
          size += std::fabs(x[j] * p[j]);
        }
      }
      double k = 0, e = 0;
      switch (kind_) {
        case KernelKind::Linear:
        case KernelKind::Cosine:
          k = dot;
          e = size;
          break;
        case KernelKind::Poly: {
          double b = dot;
          b *= gamma_;
          b += coef0_;
          k = std::pow(b, degree_);
          const double sb = gamma_ * size + std::fabs(coef0_);
          e = std::fabs(k) + std::fabs(degree_) * std::pow(std::fmax(std::fabs(b), sb), degree_ - 1) * sb;
          break;
        }
        case KernelKind::Rbf: {
          // euclidean_distances: -2 x.y + |x|^2 + |y|^2, at least 0.
          double d = -2 * dot;
          d += xx;
          d += norms_[i];
          d = std::fmax(d, 0.0);
          d *= -gamma_;
          k = std::exp(d);
          e = k + k * gamma_ * (2 * size + xx + norms_[i]);
          break;
        }
        case KernelKind::Sigmoid: {
          double b = dot;
          b *= gamma_;
          b += coef0_;
          k = std::tanh(b);
          e = std::fabs(k) + gamma_ * size + std::fabs(coef0_);
          break;
        }
        case KernelKind::Laplacian: {
          const double d = -gamma_ * dot;
          k = std::exp(d);
          e = k + k * gamma_ * size;
          break;
        }
        case KernelKind::AdditiveChi2:
          k = -dot;
          e = size;
          break;
        case KernelKind::Chi2: {
          // additive_chi2_kernel, times gamma, exp.
          double d = -dot;
          d *= gamma_;
          k = std::exp(d);
          e = k + k * gamma_ * size;
          break;
        }
      }
      K[i] = k;
      if (E) E[i] = e;
    }
  }

 private:
  bool chi2() const { return kind_ == KernelKind::Chi2 || kind_ == KernelKind::AdditiveChi2; }

  static double finite(const Value& json, const char* key, const std::string& path) {
    const double v = number(json, key, path);
    if (!std::isfinite(v)) fail("'" + path + key + "' must be a finite number");
    return v;
  }

  size_t width_;
  KernelKind kind_ = KernelKind::Linear;
  double gamma_ = 0, coef0_ = 0, degree_ = 1;
  std::vector<std::vector<double>> points_;
  std::vector<double> norms_;  // rbf: each point's sum of squares
};

// The kernel's values, centred where the step has "center" (KernelPCA's
// KernelCenterer: K - fit_rows - mean(K) + fit_all), then the maps.
class KernelMap {
 public:
  KernelMap(const Value& json, const std::string& path, size_t width)
      : kernel_(new Kernel(json, path, width)), points_(kernel_->points()) {
    read(json, path);
  }
  // A map of kernel values the caller computes (Isomap's), one per point.
  KernelMap(const Value& json, const std::string& path, size_t points, bool) : points_(points) { read(json, path); }

  size_t outputs() const { return maps_.back().outputs(); }

  void forward(const double* x, double* out, double* magnitude) const {
    std::vector<double> K(points_), E(magnitude ? points_ : 0);
    kernel_->values(x, K.data(), magnitude ? E.data() : nullptr);
    fromKernel(K, E, out, magnitude);
  }

  // The centring and maps on kernel values K (E their sizes, when
  // magnitude is wanted); both are used up.
  void fromKernel(std::vector<double>& K, std::vector<double>& E, double* out, double* magnitude) const {
    const size_t n = points_;
    std::vector<double> b;
    if (centered_) {
      double sum = 0, esum = 0;
      for (size_t i = 0; i < n; ++i) sum += K[i];
      const double cols = sum / static_cast<double>(n);
      for (size_t i = 0; i < n; ++i) {
        double k = K[i];
        k -= fitRows_[i];
        k -= cols;
        k += fitAll_;
        K[i] = k;
      }
      if (magnitude) {
        for (size_t i = 0; i < n; ++i) esum += E[i];
        const double shared = esum / static_cast<double>(n) + std::fabs(cols) + std::fabs(fitAll_);
        for (size_t i = 0; i < n; ++i) E[i] += std::fabs(fitRows_[i]) + shared;
      }
    }
    if (magnitude) {
      for (const LinearMap& m : maps_) {
        b.resize(m.outputs());
        m.sizes(E.data(), b.data());
        E.swap(b);
      }
      double mag = 1.0;
      for (double v : E) mag = std::fmax(mag, v);
      *magnitude = mag;
      return;
    }
    for (const LinearMap& m : maps_) {
      b.resize(m.outputs());
      m.apply(K.data(), b.data());
      K.swap(b);
    }
    std::copy(K.begin(), K.end(), out);
  }

 private:
  void read(const Value& json, const std::string& path) {
    const Value* center = json.find("center");
    if (center && !center->isNull()) {
      if (!center->isObject()) fail("'" + path + "center' must be an object or null");
      fitRows_ = numbersOf(member(*center, "fit_rows", path + "center."), path + "center.fit_rows", points_,
                           "'points' has rows:");
      if (fitRows_.size() != points_) {
        fail("'" + path + "center.fit_rows' must have " + std::to_string(points_) + " values");
      }
      fitAll_ = number(*center, "fit_all", path + "center.");
      centered_ = true;
    }
    maps_ = readMaps(json, "maps", path, points_);
  }

  std::unique_ptr<Kernel> kernel_;
  size_t points_;
  bool centered_ = false;
  std::vector<double> fitRows_;
  double fitAll_ = 0;
  std::vector<LinearMap> maps_;
};

// KernelPCA, Nystroem: a KernelMap; KernelPCA's inverse_transform (where
// fitted) another, from the output ("inverse": kernel and points).
class KernelTransformer : public Transformer {
 public:
  explicit KernelTransformer(const StepInput& in) : Transformer(in), map_(in.json, in.path, in.width()) {
    for (const std::string& name : prefixedNames(stepType(in), map_.outputs())) {
      outputNames_.push_back(name);
      outputKinds_.push_back(ColumnKind::Number);
    }
    const Value* inverse = in.json.find("inverse");
    if (inverse && !inverse->isNull()) {
      if (!inverse->isObject()) fail("'" + in.path + "inverse' must be an object or null");
      inverse_.reset(new KernelMap(*inverse, in.path + "inverse.", map_.outputs()));
      if (inverse_->outputs() != in.width()) {
        fail("'" + in.path + "inverse.maps' must end with " + std::to_string(in.width()) + " outputs (one per column)");
      }
    }
  }

  bool acceptsMissing() const override { return false; }
  bool exact() const override { return false; }
  void transform(const double* in, double* out) const override { map_.forward(in, out, nullptr); }
  double magnitude(const double* in) const override {
    double m = 1;
    map_.forward(in, nullptr, &m);
    return m;
  }

  bool hasInverse() const override { return inverse_ != nullptr; }
  bool inverseExact() const override { return false; }
  void inverseTransform(const double* in, double* out) const override { inverse_->forward(in, out, nullptr); }
  double inverseMagnitude(const double* in) const override {
    double m = 1;
    inverse_->forward(in, nullptr, &m);
    return m;
  }

 private:
  KernelMap map_;
  std::unique_ptr<KernelMap> inverse_;
};

// ---------------------------------------------------------------------------
// Random Fourier features: RBFSampler and SkewedChi2Sampler.
// cos(x . weights[i] + offset[i]) * factor, x first log(x + skewedness) for
// SkewedChi2Sampler (which refuses x <= -skewedness).
// ---------------------------------------------------------------------------
class Sampler : public Transformer {
 public:
  explicit Sampler(const StepInput& in) : Transformer(in) {
    map_.weights = readRows(member(in.json, "weights", in.path), in.path + "weights", in.width());
    map_.offset =
        numbersOf(member(in.json, "offset", in.path), in.path + "offset", map_.outputs(), "'weights' has rows:");
    if (map_.offset.size() != map_.outputs()) {
      fail("'" + in.path + "offset' must have " + std::to_string(map_.outputs()) + " values");
    }
    factor_ = number(in.json, "factor", in.path);
    const Value* skew = in.json.find("skewedness");
    if (skew && !skew->isNull()) {
      skewed_ = true;
      skewedness_ = number(in.json, "skewedness", in.path);
    }
    for (const std::string& name : prefixedNames(stepType(in), map_.outputs())) {
      outputNames_.push_back(name);
      outputKinds_.push_back(ColumnKind::Number);
    }
  }

  bool acceptsMissing() const override { return false; }
  bool exact() const override { return false; }

  void transform(const double* in, double* out) const override {
    std::vector<double> x = input(in, nullptr);
    map_.apply(x.data(), out);
    for (size_t i = 0; i < map_.outputs(); ++i) {
      out[i] = std::cos(out[i]);
      out[i] *= factor_;
    }
  }

  double magnitude(const double* in) const override {
    std::vector<double> sizes(inputWidth());
    input(in, sizes.data());
    std::vector<double> s(map_.outputs());
    map_.sizes(sizes.data(), s.data());
    double m = 1;
    for (double v : s) m = std::fmax(m, std::fabs(factor_) * v);
    return m;
  }

 private:
  std::vector<double> input(const double* in, double* sizes) const {
    std::vector<double> x(in, in + inputWidth());
    for (size_t j = 0; j < x.size(); ++j) {
      if (skewed_) {
        if (x[j] <= -skewedness_) {
          throw ValueError(label() + ": X may not contain entries smaller than -skewedness (column " + inputNames()[j] +
                           ")");
        }
        const double raw = x[j];
        x[j] += skewedness_;
        if (sizes) sizes[j] = std::fabs(std::log(x[j])) + (std::fabs(raw) + std::fabs(skewedness_)) / x[j];
        x[j] = std::log(x[j]);
      } else if (sizes) {
        sizes[j] = std::fabs(x[j]);
      }
    }
    return x;
  }

  LinearMap map_;
  double factor_ = 1;
  bool skewed_ = false;
  double skewedness_ = 0;
};

// AdditiveChi2Sampler: per column, sqrt(x * interval), then for j = 1 to
// steps - 1, factor * cos(j * log_step) and factor * sin(j * log_step), with
// log_step = interval * log(x) and factor = sqrt(2 * x * interval /
// cosh(pi * j * interval)); 0 everywhere for x = 0. Output blocks as
// np.hstack writes them: the first values of every column, then each j's
// cosines, then its sines.
// np.pi.
constexpr double kPi = 3.141592653589793;

class AdditiveChi2Sampler : public Transformer {
 public:
  explicit AdditiveChi2Sampler(const StepInput& in) : Transformer(in) {
    steps_ =
        static_cast<size_t>(wholeNumber(number(in.json, "sample_steps", in.path), in.path + "sample_steps", 1, 64));
    interval_ = number(in.json, "sample_interval", in.path);
    if (!(interval_ > 0) || !std::isfinite(interval_)) fail("'" + in.path + "sample_interval' must be above 0");
    if (in.width() * (2 * steps_ - 1) > kMaxOutputColumns) fail(in.label + " has too many output columns");
    const size_t blocks = 2 * steps_ - 1;
    for (size_t b = 0; b < blocks; ++b) {
      for (size_t j = 0; j < in.width(); ++j) {
        outputNames_.push_back("additivechi2sampler" + std::to_string(b * in.width() + j));
        outputKinds_.push_back(ColumnKind::Number);
      }
    }
  }

  bool acceptsMissing() const override { return false; }
  bool exact() const override { return false; }

  void transform(const double* in, double* out) const override { run(in, out, nullptr); }
  double magnitude(const double* in) const override {
    double m = 1;
    run(in, nullptr, &m);
    return m;
  }

 private:
  void run(const double* in, double* out, double* magnitude) const {
    const size_t w = inputWidth();
    for (size_t c = 0; c < w; ++c) {
      const double x = in[c];
      if (x < 0) throw ValueError(label() + ": negative value in column " + inputNames()[c]);
      if (x == 0) {
        if (out) {
          for (size_t b = 0; b < 2 * steps_ - 1; ++b) out[b * w + c] = 0;
        }
        continue;
      }
      if (out) out[c] = std::sqrt(x * interval_);
      const double logStep = interval_ * std::log(x);
      const double step = 2 * x * interval_;
      for (size_t j = 1; j < steps_; ++j) {
        const double jd = static_cast<double>(j);
        const double factor = std::sqrt(step / std::cosh(kPi * jd * interval_));
        const double arg = jd * logStep;
        if (out) {
          out[(2 * j - 1) * w + c] = factor * std::cos(arg);
          out[2 * j * w + c] = factor * std::sin(arg);
        }
        if (magnitude) *magnitude = std::fmax(*magnitude, factor * (std::fabs(arg) + 1));
      }
      if (magnitude) *magnitude = std::fmax(*magnitude, std::sqrt(x * interval_));
    }
  }

  size_t steps_ = 1;
  double interval_ = 0;
};

// PolynomialCountSketch: x * sqrt(gamma) (and sqrt(coef0) as a last column
// when coef0 != 0) sketched per degree d, column j adding bit[d][j] * x[j]
// at index[d][j]; then the circular convolution of the degree sketches,
// which scikit-learn computes as ifft(prod(fft(...))). Within the parity
// tolerance, scaled by the convolution of their absolute values.
class PolynomialCountSketch : public Transformer {
 public:
  explicit PolynomialCountSketch(const StepInput& in) : Transformer(in) {
    gamma_ = number(in.json, "gamma", in.path);
    coef0_ = number(in.json, "coef0", in.path);
    if (!(gamma_ >= 0) || !std::isfinite(gamma_)) fail("'" + in.path + "gamma' must be 0 or above");
    if (!(coef0_ >= 0) || !std::isfinite(coef0_)) fail("'" + in.path + "coef0' must be 0 or above");
    n_ = static_cast<size_t>(
        wholeNumber(number(in.json, "n_components", in.path), in.path + "n_components", 1, kMaxOutputColumns));
    const size_t cols = in.width() + (coef0_ != 0 ? 1 : 0);
    const Value& index = array(in.json, "index_hash", in.path);
    const Value& bits = array(in.json, "bit_hash", in.path);
    degree_ = index.size();
    if (degree_ == 0 || degree_ > 16) fail("'" + in.path + "index_hash' must have 1 to 16 rows (one per degree)");
    if (bits.size() != degree_) fail("'" + in.path + "bit_hash' must have " + std::to_string(degree_) + " rows");
    for (size_t d = 0; d < degree_; ++d) {
      const std::string i = std::to_string(d);
      index_.push_back(intsOf(index.at(d), in.path + "index_hash[" + i + "]", cols, 0, static_cast<int64_t>(n_) - 1));
      std::vector<int64_t> b = intsOf(bits.at(d), in.path + "bit_hash[" + i + "]", cols, -1, 1);
      for (int64_t v : b) {
        if (v == 0) fail("'" + in.path + "bit_hash[" + i + "]' must hold -1 or 1");
      }
      bit_.push_back(std::move(b));
    }
    for (const std::string& name : prefixedNames(stepType(in), n_)) {
      outputNames_.push_back(name);
      outputKinds_.push_back(ColumnKind::Number);
    }
  }

  bool acceptsMissing() const override { return false; }
  bool exact() const override { return false; }

  void transform(const double* in, double* out) const override {
    std::vector<std::vector<double>> c = sketches(in, false);
    std::vector<double> r = convolve(c);
    std::copy(r.begin(), r.end(), out);
  }

  double magnitude(const double* in) const override {
    std::vector<std::vector<double>> c = sketches(in, true);
    double total = 1;
    for (const auto& s : c) {
      double sum = 0;
      for (double v : s) sum += v;
      total *= sum;
    }
    return std::fmax(1.0, total);
  }

 private:
  static std::vector<int64_t> intsOf(const Value& v, const std::string& name, size_t n, int64_t lo, int64_t hi) {
    const std::vector<double> d = numbersOf(v, name, n, "the sketch reads columns:");
    if (d.size() != n) fail("'" + name + "' must have " + std::to_string(n) + " values");
    std::vector<int64_t> out(n);
    for (size_t i = 0; i < n; ++i) out[i] = wholeNumber(d[i], name + "[" + std::to_string(i) + "]", lo, hi);
    return out;
  }

  std::vector<std::vector<double>> sketches(const double* in, bool absolute) const {
    const double root = std::sqrt(gamma_);
    std::vector<double> x(in, in + inputWidth());
    for (double& v : x) v = root * v;
    if (coef0_ != 0) x.push_back(std::sqrt(coef0_) * 1.0);
    std::vector<std::vector<double>> c(degree_, std::vector<double>(n_, 0.0));
    for (size_t j = 0; j < x.size(); ++j) {
      for (size_t d = 0; d < degree_; ++d) {
        const double t = static_cast<double>(bit_[d][j]) * x[j];
        c[d][static_cast<size_t>(index_[d][j])] += absolute ? std::fabs(t) : t;
      }
    }
    return c;
  }

  // The circular convolution of the sketches, over each one's non-zero
  // entries (at most a column each).
  std::vector<double> convolve(const std::vector<std::vector<double>>& c) const {
    std::vector<double> acc = c[0], next(n_);
    for (size_t d = 1; d < degree_; ++d) {
      std::fill(next.begin(), next.end(), 0.0);
      for (size_t i = 0; i < n_; ++i) {
        const double a = c[d][i];
        if (a == 0) continue;
        for (size_t k = 0; k < n_; ++k) next[(i + k) % n_] += a * acc[k];
      }
      acc.swap(next);
    }
    return acc;
  }

  double gamma_ = 1, coef0_ = 0;
  size_t n_ = 0, degree_ = 0;
  std::vector<std::vector<int64_t>> index_, bit_;
};

// FeatureAgglomeration: each output pools the input columns whose "labels"
// entry is its index ("pooling": "mean", as np.bincount sums them in column
// order and divides by their count; "max", "min" or "median"). Exact.
// inverse_transform gives each column its cluster's value.
class FeatureAgglomeration : public Transformer {
 public:
  explicit FeatureAgglomeration(const StepInput& in) : Transformer(in) {
    const std::vector<int64_t> labels =
        integers(in.json, "labels", in.path, in.width(), 0, static_cast<int64_t>(in.width()) - 1);
    size_t k = 0;
    for (int64_t l : labels) k = std::max(k, static_cast<size_t>(l) + 1);
    members_.assign(k, {});
    for (size_t j = 0; j < labels.size(); ++j) {
      labels_.push_back(static_cast<size_t>(labels[j]));
      members_[labels_.back()].push_back(j);
    }
    for (size_t c = 0; c < k; ++c) {
      if (members_[c].empty())
        fail("'" + in.path + "labels' must use every cluster from 0 to " + std::to_string(k - 1));
    }
    const std::string& pooling = string(in.json, "pooling", in.path);
    if (pooling == "mean") {
      pooling_ = Pooling::Mean;
    } else if (pooling == "max") {
      pooling_ = Pooling::Max;
    } else if (pooling == "min") {
      pooling_ = Pooling::Min;
    } else if (pooling == "median") {
      pooling_ = Pooling::Median;
    } else {
      fail("'" + in.path + "pooling' must be mean, max, min or median (got '" + pooling + "')");
    }
    for (const std::string& name : prefixedNames(stepType(in), k)) {
      outputNames_.push_back(name);
      outputKinds_.push_back(ColumnKind::Number);
    }
  }

  bool acceptsMissing() const override { return false; }

  void transform(const double* in, double* out) const override {
    for (size_t c = 0; c < members_.size(); ++c) {
      const std::vector<size_t>& m = members_[c];
      switch (pooling_) {
        case Pooling::Mean: {
          double sum = 0;
          for (size_t j : m) sum += in[j];
          out[c] = sum / static_cast<double>(m.size());
          break;
        }
        case Pooling::Max:
        case Pooling::Min: {
          double v = in[m[0]];
          for (size_t j : m) v = pooling_ == Pooling::Max ? std::fmax(v, in[j]) : std::fmin(v, in[j]);
          out[c] = v;
          break;
        }
        case Pooling::Median: {
          std::vector<double> v;
          for (size_t j : m) v.push_back(in[j]);
          std::sort(v.begin(), v.end());
          const size_t h = v.size() / 2;
          out[c] = v.size() % 2 ? v[h] : (v[h - 1] + v[h]) / 2;
          break;
        }
      }
    }
  }

  bool hasInverse() const override { return true; }
  void inverseTransform(const double* in, double* out) const override {
    for (size_t j = 0; j < labels_.size(); ++j) out[j] = in[labels_[j]];
  }

 private:
  enum class Pooling { Mean, Max, Min, Median };
  std::vector<size_t> labels_;
  std::vector<std::vector<size_t>> members_;
  Pooling pooling_ = Pooling::Mean;
};

// ---------------------------------------------------------------------------
// Manifold embeddings of new rows, from a neighbour search over the
// training points (NeighbourSearch, Neighbors.cpp).
// ---------------------------------------------------------------------------

// Isomap: G[j] = min over the row's neighbours i of geodesic[i][j] + d_i,
// then -G^2 / 2 into its KernelPCA (a precomputed kernel: "center", "maps").
class Isomap : public Transformer {
 public:
  explicit Isomap(const StepInput& in) : Transformer(in) {
    search_ = makeNeighbourSearch(in);
    const size_t n = search_->points();
    geodesic_ = readRows(member(in.json, "geodesic", in.path), in.path + "geodesic", n, n);
    if (geodesic_.size() != n) fail("'" + in.path + "geodesic' must have " + std::to_string(n) + " rows");
    for (const auto& row : geodesic_) {
      for (double v : row) {
        if (v < 0) fail("'" + in.path + "geodesic' must hold distances, none below 0");
      }
    }
    map_.reset(new KernelMap(in.json, in.path, n, true));
    for (const std::string& name : prefixedNames(stepType(in), map_->outputs())) {
      outputNames_.push_back(name);
      outputKinds_.push_back(ColumnKind::Number);
    }
  }

  bool acceptsMissing() const override { return false; }
  bool exact() const override { return false; }
  bool mayBeUnsettled() const override { return true; }
  bool unsettled(const double* in) const override { return search_->unsettled(in); }
  void transform(const double* in, double* out) const override { run(in, out, nullptr); }
  double magnitude(const double* in) const override {
    double m = 1;
    run(in, nullptr, &m);
    return m;
  }

 private:
  void run(const double* x, double* out, double* magnitude) const {
    std::vector<std::pair<double, size_t>> hits;
    search_->search(x, hits);
    if (hits.empty()) {
      throw ValueError("the row has no training point within Isomap's radius, so it has no geodesic distances");
    }
    const size_t n = search_->points();
    std::vector<double> G(n), E(magnitude ? n : 0);
    for (size_t j = 0; j < n; ++j) {
      double g = geodesic_[hits[0].second][j] + hits[0].first;
      for (size_t h = 1; h < hits.size(); ++h) g = std::fmin(g, geodesic_[hits[h].second][j] + hits[(h)].first);
      double k = g * g;
      k *= -0.5;
      G[j] = k;
    }
    if (magnitude) {
      const double scale = search_->distanceScale(x);
      for (size_t j = 0; j < n; ++j) {
        const double g = std::sqrt(-2 * G[j]);
        E[j] = 4 * g * g + 4 * g * scale;
      }
    }
    map_->fromKernel(G, E, out, magnitude);
  }

  std::unique_ptr<NeighbourSearch> search_;
  std::vector<std::vector<double>> geodesic_;
  std::unique_ptr<KernelMap> map_;
};

// LocallyLinearEmbedding: the row's barycentre weights over its k nearest
// training points (scikit-learn's barycenter_weights: C = points - x,
// G = C C^T + reg * trace (or reg, when the trace is 0) on the diagonal,
// G w = 1 by Cholesky, w / sum(w)), then sum of w_i * embedding[i].
class LocallyLinearEmbedding : public Transformer {
 public:
  explicit LocallyLinearEmbedding(const StepInput& in) : Transformer(in) {
    search_ = makeNeighbourSearch(in);
    reg_ = number(in.json, "reg", in.path);
    if (!(reg_ > 0 && std::isfinite(reg_))) fail("'" + in.path + "reg' must be a finite number above 0");
    const Value& emb = member(in.json, "embedding", in.path);
    if (!emb.isArray() || emb.size() == 0 || !emb.at(0).isArray() || emb.at(0).size() == 0) {
      fail("'" + in.path + "embedding' must be a non-empty array of rows");
    }
    components_ = emb.at(0).size();
    embedding_ = readRows(emb, in.path + "embedding", components_, search_->points());
    if (embedding_.size() != search_->points()) {
      fail("'" + in.path + "embedding' must have a row per point (" + std::to_string(search_->points()) + ")");
    }
    for (const std::string& name : prefixedNames(stepType(in), components_)) {
      outputNames_.push_back(name);
      outputKinds_.push_back(ColumnKind::Number);
    }
  }

  bool acceptsMissing() const override { return false; }
  bool exact() const override { return false; }
  bool mayBeUnsettled() const override { return true; }
  bool unsettled(const double* in) const override { return search_->unsettled(in); }
  void transform(const double* in, double* out) const override { run(in, out, nullptr); }
  double magnitude(const double* in) const override {
    double m = 1;
    run(in, nullptr, &m);
    return m;
  }

 private:
  void run(const double* x, double* out, double* magnitude) const {
    std::vector<std::pair<double, size_t>> hits;
    search_->search(x, hits);
    const size_t k = hits.size(), w = inputWidth();
    std::vector<double> C(k * w), G(k * k);
    for (size_t a = 0; a < k; ++a) {
      const double* y = search_->point(hits[a].second);
      for (size_t j = 0; j < w; ++j) C[a * w + j] = y[j] - x[j];
    }
    double trace = 0, gsize = 0;
    for (size_t a = 0; a < k; ++a) {
      for (size_t b = 0; b < k; ++b) {
        double s = 0;
        for (size_t j = 0; j < w; ++j) s += C[a * w + j] * C[b * w + j];
        G[a * k + b] = s;
      }
      trace += G[a * k + a];
    }
    gsize = trace;
    const double R = trace > 0 ? reg_ * trace : reg_;
    for (size_t a = 0; a < k; ++a) G[a * k + a] += R;
    // Cholesky, G = L L^T, then L L^T v = 1.
    std::vector<double> L(k * k, 0.0), v(k, 1.0);
    for (size_t a = 0; a < k; ++a) {
      for (size_t b = 0; b <= a; ++b) {
        double s = G[a * k + b];
        for (size_t c = 0; c < b; ++c) s -= L[a * k + c] * L[b * k + c];
        if (a == b) {
          if (!(s > 0))
            throw ValueError("LocallyLinearEmbedding's neighbour matrix for the row is not positive definite");
          L[a * k + a] = std::sqrt(s);
        } else {
          L[a * k + b] = s / L[b * k + b];
        }
      }
    }
    for (size_t a = 0; a < k; ++a) {
      double s = v[a];
      for (size_t c = 0; c < a; ++c) s -= L[a * k + c] * v[c];
      v[a] = s / L[a * k + a];
    }
    for (size_t a = k; a-- > 0;) {
      double s = v[a];
      for (size_t c = a + 1; c < k; ++c) s -= L[c * k + a] * v[c];
      v[a] = s / L[a * k + a];
    }
    double sum = 0;
    for (double t : v) sum += t;
    for (double& t : v) t /= sum;
    if (magnitude) {
      // The solve's error grows with G's condition, at most (trace + R) / R.
      const double cond = (gsize + R) / R;
      double wsum = 0;
      for (double t : v) wsum += std::fabs(t);
      double mag = 1;
      for (size_t c = 0; c < components_; ++c) {
        double e = 0;
        for (size_t a = 0; a < k; ++a) e += std::fabs(embedding_[hits[a].second][c]);
        mag = std::fmax(mag, 16 * static_cast<double>(k) * cond * wsum * e);
      }
      *magnitude = mag;
      return;
    }
    for (size_t c = 0; c < components_; ++c) {
      double s = 0;
      for (size_t a = 0; a < k; ++a) s += embedding_[hits[a].second][c] * v[a];
      out[c] = s;
    }
  }

  std::unique_ptr<NeighbourSearch> search_;
  double reg_ = 1e-3;
  size_t components_ = 0;
  std::vector<std::vector<double>> embedding_;
};
}  // namespace

std::unique_ptr<Transformer> makeProjection(const StepInput& in) {
  return std::make_unique<ProjectionTransformer>(in, in.json, in.path);
}

std::unique_ptr<Transformer> makeProjectionOfEstimator(const StepInput& in) {
  return std::make_unique<ProjectionTransformer>(in, transformOf(in), in.path + "transform.");
}

std::unique_ptr<Estimator> makePlsRegressor(const StepInput& in) {
  return std::make_unique<PlsRegressor>(in);
}

std::unique_ptr<Estimator> makeLinearDiscriminantAnalysis(const StepInput& in) {
  return std::make_unique<Lda>(in);
}

std::unique_ptr<PairwiseKernel> makePairwiseKernel(const Value& json, const std::string& path, size_t width) {
  return std::make_unique<Kernel>(json, path, width);
}

std::unique_ptr<Transformer> makeKernelTransformer(const StepInput& in) {
  return std::make_unique<KernelTransformer>(in);
}

std::unique_ptr<Transformer> makeSampler(const StepInput& in) {
  return std::make_unique<Sampler>(in);
}

std::unique_ptr<Transformer> makeAdditiveChi2Sampler(const StepInput& in) {
  return std::make_unique<AdditiveChi2Sampler>(in);
}

std::unique_ptr<Transformer> makePolynomialCountSketch(const StepInput& in) {
  return std::make_unique<PolynomialCountSketch>(in);
}

std::unique_ptr<Transformer> makeIsomap(const StepInput& in) {
  return std::make_unique<Isomap>(in);
}

std::unique_ptr<Transformer> makeLocallyLinearEmbedding(const StepInput& in) {
  return std::make_unique<LocallyLinearEmbedding>(in);
}

std::unique_ptr<Transformer> makeFeatureAgglomeration(const StepInput& in) {
  return std::make_unique<FeatureAgglomeration>(in);
}

}  // namespace learnkit

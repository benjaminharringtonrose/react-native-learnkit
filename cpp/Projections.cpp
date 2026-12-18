// Fitted linear projections beyond PCA: FastICA, FactorAnalysis, the random
// projections, NeighborhoodComponentsAnalysis, the PLS family (PLSSVD; and
// PLSRegression, PLSCanonical and CCA, which also predict) and
// LinearDiscriminantAnalysis (a classifier whose transform is one).
//
// Each is a chain of matrix products, which scikit-learn computes through
// BLAS, so the outputs match within the parity tolerance (exact() is false),
// scaled by the size of the terms each product sums.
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

// A matrix with one row of `cols` weights per output, read from `v`.
std::vector<std::vector<double>> readRows(const Value& v, const std::string& name, size_t cols) {
  if (!v.isArray() || v.type() != Value::Type::Array || v.size() == 0) {
    fail("'" + name + "' must be a non-empty array of rows");
  }
  if (v.size() > kMaxOutputColumns) {
    fail("'" + name + "' has more than " + std::to_string(kMaxOutputColumns) + " rows");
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
      : Transformer(in), p_(json, path, in.width()) {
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

 private:
  Projection p_;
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

}  // namespace learnkit

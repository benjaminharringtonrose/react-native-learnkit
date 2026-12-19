// Linear projections: PCA (and IncrementalPCA) and TruncatedSVD.
//
// scikit-learn multiplies by the components through BLAS, whose summation
// order depends on the library and the CPU, so these outputs match within the
// parity tolerance, scaled by magnitude(), rather than bit for bit.
//
// Core file: C++17.
#include <cmath>
#include <string>
#include <vector>

#include "Params.h"
#include "Steps.h"

// Same operations in the same order as scikit-learn, never fused.
#if defined(__clang__)
#pragma clang fp contract(off)
#endif

namespace learnkit {

namespace {

using namespace params;

// "components": one row of input-width weights per output column.
std::vector<std::vector<double>> readComponents(const StepInput& in) {
  const Value& rows = array(in.json, "components", in.path);
  if (rows.size() == 0) fail("'" + in.path + "components' must not be empty");
  std::vector<std::vector<double>> out;
  for (size_t i = 0; i < rows.size(); ++i) {
    const std::string name = in.path + "components[" + std::to_string(i) + "]";
    std::vector<double> row = numbersOf(rows.at(i), name, in.width(), "the step receives columns:");
    if (row.size() != in.width()) {
      fail("'" + name + "' must have " + std::to_string(in.width()) + " values (one per column)");
    }
    for (size_t j = 0; j < row.size(); ++j) {
      if (!std::isfinite(row[j])) fail("'" + name + "[" + std::to_string(j) + "]' must be a finite number");
    }
    out.push_back(std::move(row));
  }
  return out;
}

// x . components[i], summed left to right, and the sum of the terms' sizes.
double project(const std::vector<double>& c, const double* x, double* size) {
  double sum = 0, abs = 0;
  for (size_t j = 0; j < c.size(); ++j) {
    const double t = x[j] * c[j];
    sum += t;
    abs += std::fabs(t);
  }
  if (size) *size = abs;
  return sum;
}

// inverse_transform's x @ components (+ mean): out[j] = sum over i of
// x[i] * components[i][j], summed in order, then + mean[j]. `size`, when
// given, becomes the largest sum of the terms' sizes (the tolerance scale).
void backProject(const std::vector<std::vector<double>>& c, const double* x, const double* mean, double* out,
                 double* size) {
  const size_t width = c[0].size();
  for (size_t j = 0; j < width; ++j) {
    double sum = 0, abs = 0;
    for (size_t i = 0; i < c.size(); ++i) {
      const double t = x[i] * c[i][j];
      sum += t;
      abs += std::fabs(t);
    }
    if (mean) {
      sum += mean[j];
      abs += std::fabs(mean[j]);
    }
    out[j] = sum;
    if (size) *size = std::fmax(*size, abs);
  }
}

// PCA: y = x . components[i] - offset[i], then y / scale[i] when "scale" is
// not null (whiten=True). offset is mean_ @ components_.T, which sklearn
// subtracts after projecting; scale is sqrt(explained_variance_), at least
// DBL_EPSILON.
class PCA : public Transformer {
 public:
  explicit PCA(const StepInput& in)
      : Transformer(in), components_(readComponents(in)), score_(in.json, in.path, in.width()) {
    const size_t k = components_.size();
    offset_ = numbersOf(member(in.json, "offset", in.path), in.path + "offset", k, "'components' has");
    if (offset_.size() != k) fail("'" + in.path + "offset' must have " + std::to_string(k) + " values");
    const Value& scale = member(in.json, "scale", in.path);
    if (!scale.isNull()) {
      scale_ = numbersOf(scale, in.path + "scale", k, "'components' has");
      if (scale_.size() != k) fail("'" + in.path + "scale' must have " + std::to_string(k) + " values");
    }
    for (size_t i = 0; i < k; ++i) {
      outputNames_.push_back("pca" + std::to_string(i));
      outputKinds_.push_back(ColumnKind::Number);
    }
    // inverse_transform's (files from 0.11 on): X @ components + mean, with
    // each component times inverse_scale[i] first when whitened.
    const Value* mean = in.json.find("mean");
    if (mean && !mean->isNull()) {
      mean_ = numbersOf(*mean, in.path + "mean", in.width(), "the step receives columns:");
      if (mean_.size() != in.width()) fail("'" + in.path + "mean' must have " + std::to_string(in.width()) + " values");
      const Value* inverseScale = in.json.find("inverse_scale");
      if (!scale_.empty()) {
        if (!inverseScale || inverseScale->isNull())
          fail("'" + in.path + "inverse_scale' is needed with 'mean' and 'scale'");
        const std::vector<double> s = numbersOf(*inverseScale, in.path + "inverse_scale", k, "'components' has");
        if (s.size() != k) fail("'" + in.path + "inverse_scale' must have " + std::to_string(k) + " values");
        inverse_ = components_;
        for (size_t i = 0; i < k; ++i) {
          for (double& w : inverse_[i]) w = s[i] * w;  // sqrt(explained_variance_)[:, None] * components_
        }
      }
    }
  }

  bool acceptsMissing() const override { return false; }
  bool exact() const override { return false; }

  void transform(const double* in, double* out) const override {
    for (size_t i = 0; i < components_.size(); ++i) {
      double y = project(components_[i], in, nullptr);
      y -= offset_[i];
      if (!scale_.empty()) y /= scale_[i];
      out[i] = y;
    }
  }

  double magnitude(const double* in) const override {
    double m = 1.0;
    for (size_t i = 0; i < components_.size(); ++i) {
      double size = 0;
      project(components_[i], in, &size);
      size += std::fabs(offset_[i]);
      if (!scale_.empty()) size /= scale_[i];
      m = std::fmax(m, size);
    }
    return m;
  }

  bool hasInverse() const override { return !mean_.empty(); }
  bool inverseExact() const override { return false; }
  void inverseTransform(const double* in, double* out) const override {
    backProject(scale_.empty() ? components_ : inverse_, in, mean_.data(), out, nullptr);
  }

  bool hasScoreSamples() const override { return score_.present(); }
  double scoreSample(const double* in) const override { return score_.score(in); }
  double scoreSampleMagnitude(const double* in) const override { return score_.magnitude(in); }
  double inverseMagnitude(const double* in) const override {
    std::vector<double> out(inputWidth());
    double m = 1.0;
    backProject(scale_.empty() ? components_ : inverse_, in, mean_.data(), out.data(), &m);
    return m;
  }

 private:
  std::vector<std::vector<double>> components_;
  std::vector<double> offset_;
  std::vector<double> scale_;
  std::vector<double> mean_;
  std::vector<std::vector<double>> inverse_;  // whitened: the components scaled back
  GaussianScore score_;
};

// TruncatedSVD: y = x . components[i].
class TruncatedSVD : public Transformer {
 public:
  explicit TruncatedSVD(const StepInput& in) : Transformer(in), components_(readComponents(in)) {
    for (size_t i = 0; i < components_.size(); ++i) {
      outputNames_.push_back("svd" + std::to_string(i));
      outputKinds_.push_back(ColumnKind::Number);
    }
  }

  bool acceptsMissing() const override { return false; }
  bool exact() const override { return false; }

  void transform(const double* in, double* out) const override {
    for (size_t i = 0; i < components_.size(); ++i) out[i] = project(components_[i], in, nullptr);
  }

  double magnitude(const double* in) const override {
    double m = 1.0;
    for (const auto& c : components_) {
      double size = 0;
      project(c, in, &size);
      m = std::fmax(m, size);
    }
    return m;
  }

  // np.dot(X, components_).
  bool hasInverse() const override { return true; }
  bool inverseExact() const override { return false; }
  void inverseTransform(const double* in, double* out) const override {
    backProject(components_, in, nullptr, out, nullptr);
  }
  double inverseMagnitude(const double* in) const override {
    std::vector<double> out(inputWidth());
    double m = 1.0;
    backProject(components_, in, nullptr, out.data(), &m);
    return m;
  }

 private:
  std::vector<std::vector<double>> components_;
};

}  // namespace

GaussianScore::GaussianScore(const Value& step, const std::string& path, size_t width) {
  const Value* s = step.find("score_samples");
  if (!s || s->isNull()) return;
  if (!s->isObject()) fail("'" + path + "score_samples' must be an object or null");
  const std::string p = path + "score_samples.";
  mean_ = columns(*s, "mean", p, width);
  precision_ = matrix(*s, "precision", p, width, width);
  logDet_ = number(*s, "log_det", p);
  if (!std::isfinite(logDet_)) fail("'" + p + "log_det' must be a finite number");
  for (double v : precision_) {
    if (!std::isfinite(v)) fail("'" + p + "precision' must hold finite numbers");
  }
}

double GaussianScore::score(const double* x) const {
  const size_t n = mean_.size();
  std::vector<double> xr(n);
  for (size_t j = 0; j < n; ++j) xr[j] = x[j] - mean_[j];
  double s = 0;
  for (size_t j = 0; j < n; ++j) {
    double t = 0;  // (xr @ precision)[j]
    for (size_t i = 0; i < n; ++i) t += xr[i] * precision_[i * n + j];
    s += xr[j] * t;
  }
  double ll = -0.5 * s;
  ll -= 0.5 * (static_cast<double>(n) * std::log(2.0 * M_PI) - logDet_);
  return ll;
}

double GaussianScore::magnitude(const double* x) const {
  const size_t n = mean_.size();
  double s = 0;
  for (size_t j = 0; j < n; ++j) {
    double t = 0;
    for (size_t i = 0; i < n; ++i) t += std::fabs(x[i] - mean_[i]) * std::fabs(precision_[i * n + j]);
    s += std::fabs(x[j] - mean_[j]) * t;
  }
  return std::fmax(1.0, 0.5 * s + 0.5 * (static_cast<double>(n) * std::log(2.0 * M_PI) + std::fabs(logDet_)));
}

std::unique_ptr<Transformer> makePCA(const StepInput& in) {
  return std::make_unique<PCA>(in);
}

std::unique_ptr<Transformer> makeTruncatedSVD(const StepInput& in) {
  return std::make_unique<TruncatedSVD>(in);
}

}  // namespace learnkit

#include "Steps.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <stdexcept>
#include <string>

#include "JsonValue.h"
#include "Params.h"

// The transformers repeat scikit-learn's arithmetic one operation at a time
// (`x -= mean; x /= scale`, never a fused form), which makes their outputs
// bit-identical to sklearn's. A fused multiply-add rounds differently, so
// contraction is off for this file; the CMake builds also pass
// -ffp-contract=off for compilers that ignore the pragma.
#if defined(__clang__)
#pragma clang fp contract(off)
#endif

namespace learnkit {

namespace {

using namespace params;

// ---------------------------------------------------------------------------
// Scalers
// ---------------------------------------------------------------------------

// StandardScaler: x = (x - mean) / scale. mean is null when with_mean=False,
// scale when with_std=False.
class StandardScaler : public Transformer {
 public:
  explicit StandardScaler(const StepInput& in) : Transformer(in) {
    const Value& json = in.json;
    const size_t width = in.width();
    const std::string& path = in.path;
    sameOutputs();
    mean_ = optionalColumns(json, "mean", path, width);
    scale_ = optionalColumns(json, "scale", path, width);
  }

  void transform(const double* in, double* out) const override {
    for (size_t j = 0; j < inputWidth(); ++j) {
      double v = in[j];
      if (!mean_.empty()) v -= mean_[j];
      if (!scale_.empty()) v /= scale_[j];
      out[j] = v;
    }
  }

  // A sparse row (with_mean=False; scikit-learn refuses to centre one):
  // scikit-learn multiplies its stored values by 1 / scale_
  // (inplace_column_scale), which can differ from the division in the last
  // bit.
  bool sparseInput() const override { return mean_.empty(); }
  void transformSparse(const SparseRow& in, SparseRow& out) const override {
    out = in;
    if (scale_.empty()) return;
    for (size_t k = 0; k < out.index.size(); ++k) out.value[k] *= 1.0 / scale_[out.index[k]];
  }

  // X *= scale_; X += mean_.
  bool hasInverse() const override { return true; }
  InverseInput inverseInput() const override { return InverseInput::AllowNaN; }
  void inverseTransform(const double* in, double* out) const override {
    for (size_t j = 0; j < inputWidth(); ++j) {
      double v = in[j];
      if (!scale_.empty()) v *= scale_[j];
      if (!mean_.empty()) v += mean_[j];
      out[j] = v;
    }
  }

 private:
  std::vector<double> mean_;
  std::vector<double> scale_;
};

// MinMaxScaler: x = x * scale + min (two roundings, as sklearn does it), then
// clipped to feature_range when clip=True.
class MinMaxScaler : public Transformer {
 public:
  explicit MinMaxScaler(const StepInput& in) : Transformer(in) {
    const Value& json = in.json;
    const size_t width = in.width();
    const std::string& path = in.path;
    sameOutputs();
    scale_ = columns(json, "scale", path, width);
    min_ = columns(json, "min", path, width);
    const Value& clip = member(json, "clip", path);
    if (!clip.isNull()) {
      std::vector<double> range = numbersOf(clip, path + "clip", 2, "a range needs");
      if (!(range[0] < range[1])) fail("'" + path + "clip' must be [low, high] with low < high");
      clip_ = true;
      low_ = range[0];
      high_ = range[1];
    }
  }

  void transform(const double* in, double* out) const override {
    for (size_t j = 0; j < inputWidth(); ++j) {
      double v = in[j];
      v *= scale_[j];
      v += min_[j];
      if (clip_) {
        if (v < low_) {
          v = low_;
        } else if (v > high_) {
          v = high_;
        }
      }
      out[j] = v;
    }
  }

  // X -= min_; X /= scale_ (clipping isn't undone, as in scikit-learn).
  bool hasInverse() const override { return true; }
  InverseInput inverseInput() const override { return InverseInput::AllowNaN; }
  void inverseTransform(const double* in, double* out) const override {
    for (size_t j = 0; j < inputWidth(); ++j) {
      double v = in[j];
      v -= min_[j];
      v /= scale_[j];
      out[j] = v;
    }
  }

 private:
  std::vector<double> scale_;
  std::vector<double> min_;
  bool clip_ = false;
  double low_ = 0;
  double high_ = 0;
};

// MaxAbsScaler: x = x / scale, then clipped to [-1, 1] when clip=True
// (sklearn 1.9 and later).
class MaxAbsScaler : public Transformer {
 public:
  explicit MaxAbsScaler(const StepInput& in) : Transformer(in) {
    const Value& json = in.json;
    const size_t width = in.width();
    const std::string& path = in.path;
    sameOutputs();
    scale_ = columns(json, "scale", path, width);
    clip_ = boolean(json, "clip", path);
  }

  void transform(const double* in, double* out) const override {
    for (size_t j = 0; j < inputWidth(); ++j) {
      double v = in[j];
      v /= scale_[j];
      if (clip_) {
        if (v < -1.0) {
          v = -1.0;
        } else if (v > 1.0) {
          v = 1.0;
        }
      }
      out[j] = v;
    }
  }

  // A sparse row: its stored values times 1 / scale_, as StandardScaler's.
  bool sparseInput() const override { return true; }
  void transformSparse(const SparseRow& in, SparseRow& out) const override {
    out = in;
    for (size_t k = 0; k < out.index.size(); ++k) {
      double v = out.value[k] * (1.0 / scale_[out.index[k]]);
      if (clip_) {
        if (v < -1.0) {
          v = -1.0;
        } else if (v > 1.0) {
          v = 1.0;
        }
      }
      out.value[k] = v;
    }
  }

  // X *= scale_.
  bool hasInverse() const override { return true; }
  InverseInput inverseInput() const override { return InverseInput::AllowNaN; }
  void inverseTransform(const double* in, double* out) const override {
    for (size_t j = 0; j < inputWidth(); ++j) out[j] = in[j] * scale_[j];
  }

 private:
  std::vector<double> scale_;
  bool clip_ = false;
};

// RobustScaler: x = (x - center) / scale. center is null when
// with_centering=False, scale when with_scaling=False.
class RobustScaler : public Transformer {
 public:
  explicit RobustScaler(const StepInput& in) : Transformer(in) {
    const Value& json = in.json;
    const size_t width = in.width();
    const std::string& path = in.path;
    sameOutputs();
    center_ = optionalColumns(json, "center", path, width);
    scale_ = optionalColumns(json, "scale", path, width);
  }

  void transform(const double* in, double* out) const override {
    for (size_t j = 0; j < inputWidth(); ++j) {
      double v = in[j];
      if (!center_.empty()) v -= center_[j];
      if (!scale_.empty()) v /= scale_[j];
      out[j] = v;
    }
  }

  // A sparse row (with_centering=False): its stored values times
  // 1 / scale_, as StandardScaler's.
  bool sparseInput() const override { return center_.empty(); }
  void transformSparse(const SparseRow& in, SparseRow& out) const override {
    out = in;
    if (scale_.empty()) return;
    for (size_t k = 0; k < out.index.size(); ++k) out.value[k] *= 1.0 / scale_[out.index[k]];
  }

  // X *= scale_; X += center_.
  bool hasInverse() const override { return true; }
  InverseInput inverseInput() const override { return InverseInput::AllowNaN; }
  void inverseTransform(const double* in, double* out) const override {
    for (size_t j = 0; j < inputWidth(); ++j) {
      double v = in[j];
      if (!scale_.empty()) v *= scale_[j];
      if (!center_.empty()) v += center_[j];
      out[j] = v;
    }
  }

 private:
  std::vector<double> center_;
  std::vector<double> scale_;
};

// ---------------------------------------------------------------------------
// SimpleImputer
// ---------------------------------------------------------------------------

// Replaces each missing value with its column's statistic. Like sklearn, it
// drops columns whose statistic is NaN (no value seen in fit) unless
// keep_empty_features=True, then appends one 0/1 column per entry of
// `indicator` (add_indicator=True: indicator_.features_). String columns
// (strategy most_frequent or constant) have string statistics; a string
// missing_values marks missing strings.
class SimpleImputer : public Transformer {
 public:
  explicit SimpleImputer(const StepInput& in) : Transformer(in) {
    const Value& json = in.json;
    const size_t width = in.width();
    const std::string& path = in.path;
    const Value& missing = member(json, "missing_values", path);
    if (missing.isString()) {
      missing_ = in.strings.intern(missing.string());
      missingIsNaN_ = false;
      missingIsString_ = true;
    } else {
      missing_ = number(json, "missing_values", path);
      missingIsNaN_ = std::isnan(missing_);
    }
    const Value& stats = member(json, "statistics", path);
    if (!stats.isArray() || stats.size() != width) {
      fail("'" + path + "statistics' must be an array of " + std::to_string(width) + " values (one per column)");
    }
    statistics_.resize(width);
    stringColumn_.resize(width);
    for (size_t j = 0; j < width; ++j) {
      stringColumn_[j] = in.kinds[j] == ColumnKind::String;
      const std::string name = path + "statistics[" + std::to_string(j) + "]";
      const bool isString = stats.type() == Value::Type::Array && stats.at(j).isString();
      if (isString) {
        if (in.kinds[j] != ColumnKind::String)
          fail("'" + name + "' is a string but column '" + in.names[j] + "' holds numbers");
        statistics_[j] = in.strings.intern(stats.at(j).string());
      } else if (stats.type() == Value::Type::NumberArray) {
        statistics_[j] = stats.numberAt(j);
      } else if (!readNumber(stats.at(j), &statistics_[j])) {
        fail("'" + name + "' must be a number, a string or null");
      }
      if (!isString && !std::isnan(statistics_[j]) && in.kinds[j] == ColumnKind::String) {
        fail("'" + name + "' is a number but column '" + in.names[j] + "' holds category strings");
      }
      if (missingIsString_ && in.kinds[j] != ColumnKind::String) {
        fail("'" + path + "missing_values' is a string but column '" + in.names[j] + "' holds numbers");
      }
    }
    const bool keepEmpty = boolean(json, "keep_empty_features", path);
    for (size_t j = 0; j < width; ++j) {
      if (keepEmpty || !std::isnan(statistics_[j])) {
        keep_.push_back(j);
        outputNames_.push_back(in.names[j]);
        outputKinds_.push_back(in.kinds[j]);
      }
    }
    const Value& indicator = member(json, "indicator", path);
    addIndicator_ = !indicator.isNull();
    if (!indicator.isNull()) {
      if (!indicator.isArray()) fail("'" + path + "indicator' must be an array of column indices or null");
      for (size_t i = 0; i < indicator.size(); ++i) {
        const double c = indicator.numberAt(i);
        if (c < 0 || c != std::floor(c) || c >= static_cast<double>(width)) {
          fail("'" + path + "indicator[" + std::to_string(i) + "]' must be a column index below " +
               std::to_string(width));
        }
        indicator_.push_back(static_cast<size_t>(c));
        outputNames_.push_back("missingindicator_" + in.names[indicator_.back()]);
        outputKinds_.push_back(ColumnKind::Number);
      }
    }
    if (outputWidth() == 0) fail("'" + path + "statistics' leaves no columns to output");
  }

  // With a numeric or string missing_values, sklearn rejects NaN in the input.
  bool acceptsMissing() const override { return missingIsNaN_; }
  bool acceptsStrings() const override { return true; }

  void transform(const double* in, double* out) const override {
    size_t k = 0;
    for (size_t j : keep_) {
      out[k++] = isMissing(j, in[j]) ? statistics_[j] : in[j];
    }
    for (size_t j : indicator_) out[k++] = isMissing(j, in[j]) ? 1.0 : 0.0;
  }

  // scikit-learn has one with add_indicator=True: the imputed values go back
  // to their columns, and a column flagged missing becomes missing_values.
  // scikit-learn finds the columns it dropped as those flagged in every row
  // of the call; this step knows them (keep_), so a row gives the same
  // answer in any batch. The two differ only for a call whose rows all flag
  // a kept column, where scikit-learn shifts the columns.
  bool hasInverse() const override { return addIndicator_; }
  InverseInput inverseInput() const override { return InverseInput::Any; }  // scikit-learn checks nothing
  void inverseTransform(const double* in, double* out) const override {
    std::fill(out, out + inputWidth(), 0.0);
    size_t k = 0;
    for (size_t j : keep_) out[j] = in[k++];
    for (size_t j : indicator_) {
      const double flag = in[k++];
      if (flag != 0) out[j] = missing_;  // NaN counts as set, as numpy's astype(bool)
    }
  }

 private:
  // A string column holds string ids, which a numeric missing_values must
  // never match: to scikit-learn a string is never equal to a number.
  bool isMissing(size_t j, double v) const {
    if (missingIsNaN_) return std::isnan(v);
    if (stringColumn_[j] && !missingIsString_) return false;
    return v == missing_;
  }

  double missing_ = 0;
  bool addIndicator_ = false;
  bool missingIsNaN_ = true;
  bool missingIsString_ = false;
  std::vector<double> statistics_;
  std::vector<bool> stringColumn_;
  std::vector<size_t> keep_;
  std::vector<size_t> indicator_;
};

// ---------------------------------------------------------------------------
// MissingIndicator
// ---------------------------------------------------------------------------

// A 0/1 column per entry of `features` (features_): 1 where the value is
// missing_values (NaN or a number; numeric columns only). With
// `error_on_new` (features="missing-only" and error_on_new=True), a missing
// value in any other column is a ValueError, as scikit-learn raises one.
class MissingIndicator : public Transformer {
 public:
  explicit MissingIndicator(const StepInput& in) : Transformer(in) {
    const Value& json = in.json;
    const size_t width = in.width();
    const std::string& path = in.path;
    // A string (0.22: string columns) or a number, as SimpleImputer's.
    const Value& missing = member(json, "missing_values", path);
    if (missing.isString()) {
      missing_ = in.strings.intern(missing.string());
      missingIsNaN_ = false;
      missingIsString_ = true;
    } else {
      missing_ = number(json, "missing_values", path);
      missingIsNaN_ = std::isnan(missing_);
    }
    stringColumn_.resize(width);
    for (size_t j = 0; j < width; ++j) {
      stringColumn_[j] = in.kinds[j] == ColumnKind::String;
      if (missingIsString_ && !stringColumn_[j]) {
        fail("'" + path + "missing_values' is a string but column '" + in.names[j] + "' holds numbers");
      }
    }
    const std::vector<int64_t> features = integers(json, "features", path, 0, 0, static_cast<int64_t>(width) - 1);
    if (features.empty()) fail("'" + path + "features' must list at least one column");
    std::vector<bool> listed(width, false);
    for (int64_t j : features) {
      features_.push_back(static_cast<size_t>(j));
      listed[j] = true;
      outputNames_.push_back("missingindicator_" + in.names[j]);
      outputKinds_.push_back(ColumnKind::Number);
    }
    if (boolean(json, "error_on_new", path)) {
      for (size_t j = 0; j < width; ++j) {
        if (!listed[j]) unlisted_.push_back(j);
      }
    }
  }

  bool acceptsMissing() const override { return missingIsNaN_; }
  bool acceptsStrings() const override { return true; }

  void transform(const double* in, double* out) const override {
    for (size_t j : unlisted_) {
      if (isMissing(j, in[j])) {
        throw ValueError("'" + inputNames()[j] + "' is missing, but " + label() +
                         " saw no missing values there in training (error_on_new)");
      }
    }
    size_t k = 0;
    for (size_t j : features_) out[k++] = isMissing(j, in[j]) ? 1.0 : 0.0;
  }

 private:
  bool isMissing(size_t j, double v) const {
    if (missingIsNaN_) return std::isnan(v);
    if (stringColumn_[j] && !missingIsString_) return false;
    return v == missing_;
  }

  double missing_ = 0;
  bool missingIsString_ = false;
  std::vector<bool> stringColumn_;
  bool missingIsNaN_ = true;
  std::vector<size_t> features_;
  std::vector<size_t> unlisted_;  // error_on_new: columns that must not be missing
};

// ---------------------------------------------------------------------------
// Linear models
// ---------------------------------------------------------------------------

// decision_k = sum_j coef[k][j] * x[j] + intercept[k], summed left to right.
// sklearn sums through BLAS in an order of its choosing, so results match it
// within a tolerance scaled by magnitude(), not bit for bit.
//
// A sparse row (from a vectorizer) sums only its stored columns, in order:
// what scipy's CSR product does, and the same bits as the dense sum, whose
// other terms are zeros (adding x * 0 = +-0 leaves a sum unchanged).
class LinearModel : public Estimator {
 public:
  using Estimator::Estimator;

  bool sparseInput() const override { return true; }
  void computeSparse(Method m, const SparseRow& x, double* out) const override {
    const SparseRow* previous = sparseRow_;
    sparseRow_ = &x;
    try {
      compute(m, nullptr, out);  // decision() reads sparseRow_
    } catch (...) {
      sparseRow_ = previous;
      throw;
    }
    sparseRow_ = previous;
  }

  double magnitude(const double* x) const override {
    double best = 0;
    for (size_t k = 0; k < nOut_; ++k) {
      const double* w = &coef_[k * inputWidth()];
      double s = std::fabs(intercept_[k]);
      for (size_t j = 0; j < inputWidth(); ++j) s += std::fabs(w[j] * x[j]);
      if (s > best) best = s;
    }
    return best;
  }

 protected:
  double decision(size_t k, const double* x) const {
    const double* w = &coef_[k * inputWidth()];
    double s = 0;
    if (sparseRow_) {
      for (size_t i = 0; i < sparseRow_->index.size(); ++i) s += sparseRow_->value[i] * w[sparseRow_->index[i]];
    } else {
      for (size_t j = 0; j < inputWidth(); ++j) s += x[j] * w[j];
    }
    return s + intercept_[k];
  }

  // The sparse row computeSparse() is working on, on this thread.
  static thread_local const SparseRow* sparseRow_;

  size_t nOut_ = 0;                // rows of coef_
  std::vector<double> coef_;       // nOut_ x nIn_, row-major
  std::vector<double> intercept_;  // nOut_
};

thread_local const SparseRow* LinearModel::sparseRow_ = nullptr;

// "coef": [n_features], "intercept": number, "link": "identity" (absent) or
// "log" (the GLMs: predict is exp of the linear predictor, as
// LogLink.inverse).
class LinearRegressor : public LinearModel {
 public:
  explicit LinearRegressor(const StepInput& in) : LinearModel(in) {
    const Value& json = in.json;
    const size_t width = in.width();
    const std::string& path = in.path;
    nOut_ = 1;
    coef_ = columns(json, "coef", path, width);
    intercept_ = {number(json, "intercept", path)};
    const Value* link = json.find("link");
    if (link && !link->isNull()) {
      const std::string& kind = string(json, "link", path);
      if (kind == "log") {
        logLink_ = true;
      } else if (kind != "identity") {
        fail("'" + path + "link' must be identity or log (got '" + kind + "')");
      }
      hasLink_ = true;
    }
    // The GLMs' Tweedie power (0.20; Poisson 1, Gamma 2), for score's
    // deviance. A GLM without it has no score.
    const Value* power = json.find("power");
    if (power && !power->isNull()) {
      if (!hasLink_) fail("'" + path + "power' needs a 'link' (a GLM)");
      power_ = number(json, "power", path);
      if (!std::isfinite(power_) || (power_ > 0 && power_ < 1)) {
        fail("'" + path + "power' must be a finite number, at most 0 or at least 1");
      }
      glm_ = true;
    }
    readStd(json, path, width);
  }

  bool isClassifier() const override { return false; }
  bool supports(Method m) const override {
    return m == Method::Predict || (m == Method::PredictStd && hasStd_) || (m == Method::ScoreTerm && glm_);
  }
  size_t width(Method) const override { return 1; }
  ScoreKind scoreKind() const override {
    return glm_ ? ScoreKind::Deviance : hasLink_ ? ScoreKind::None : ScoreKind::Default;
  }
  bool glmFamily(double* power, bool* logLink) const override {
    if (!glm_) return false;
    *power = power_;
    *logLink = logLink_;
    return true;
  }
  void compute(Method m, const double* x, double* out) const override {
    if (m == Method::PredictStd) {
      out[0] = std::sqrt(variance(x, nullptr));
      return;
    }
    if (m == Method::ScoreTerm) {  // the linear predictor, deviance's raw_prediction
      out[0] = decision(0, x);
      return;
    }
    const double eta = decision(0, x);
    out[0] = logLink_ ? std::exp(eta) : eta;
  }
  double scaleFor(Method m, const double* x) const override {
    if (m != Method::PredictStd) return magnitude(x);
    // The variance's terms, over its square root (a value near 0 has the
    // largest relative error).
    double size = 0;
    const double sd = std::sqrt(variance(x, &size));
    return size / std::fmax(sd, std::sqrt(DBL_EPSILON * size));
  }

 private:
  // BayesianRidge, ARDRegression ("std": {"sigma", "alpha", "columns",
  // "center"}): predict(return_std=True)'s variance, (X @ sigma * X).sum(1)
  // + 1 / alpha over the kept columns, less "center" where scikit-learn
  // subtracts X_offset_ (from 1.9).
  void readStd(const Value& json, const std::string& path, size_t width) {
    const Value* std = json.find("std");
    if (!std || std->isNull()) return;
    if (!std->isObject()) fail("'" + path + "std' must be an object or null");
    const std::string sp = path + "std.";
    const Value* cols = std->find("columns");
    if (cols && !cols->isNull()) {
      for (int64_t c : integers(*std, "columns", sp, 0, 0, static_cast<int64_t>(width) - 1)) {
        stdColumns_.push_back(static_cast<size_t>(c));
      }
    } else {
      for (size_t j = 0; j < width; ++j) stdColumns_.push_back(j);
    }
    const size_t k = stdColumns_.size();
    sigma_ = matrix(*std, "sigma", sp, k, k);
    for (double v : sigma_) {
      if (!std::isfinite(v)) fail("'" + sp + "sigma' must hold finite numbers");
    }
    alpha_ = number(*std, "alpha", sp);
    if (!(alpha_ > 0) || !std::isfinite(alpha_)) fail("'" + sp + "alpha' must be a positive number");
    stdCenter_ = optionalColumns(*std, "center", sp, width);
    hasStd_ = true;
  }

  double variance(const double* x, double* size) const {
    const size_t k = stdColumns_.size();
    std::vector<double> xs(k);
    std::vector<double> xa(k);
    for (size_t i = 0; i < k; ++i) {
      const size_t c = stdColumns_[i];
      xs[i] = stdCenter_.empty() ? x[c] : x[c] - stdCenter_[c];
      xa[i] = stdCenter_.empty() ? std::fabs(x[c]) : std::fabs(x[c]) + std::fabs(stdCenter_[c]);
    }
    double q = 0, qs = 0;
    for (size_t l = 0; l < k; ++l) {
      double t = 0, ts = 0;
      for (size_t j = 0; j < k; ++j) {
        t += xs[j] * sigma_[j * k + l];
        ts += xa[j] * std::fabs(sigma_[j * k + l]);
      }
      q += t * xs[l];
      qs += ts * xa[l];
    }
    const double noise = 1.0 / alpha_;
    if (size) *size = qs + noise;
    return q + noise;
  }

  bool logLink_ = false;
  bool hasLink_ = false;
  bool glm_ = false;
  double power_ = 0;
  bool hasStd_ = false;
  std::vector<size_t> stdColumns_;
  std::vector<double> sigma_, stdCenter_;
  double alpha_ = 1;
};

// SGDOneClassSVM: "coef": [n_features], "offset": number.
// decision_function = x . coef - offset, score_samples = that + offset,
// predict = 1 where the decision is >= 0, else -1.
class LinearOneClass : public LinearModel {
 public:
  explicit LinearOneClass(const StepInput& in) : LinearModel(in) {
    nOut_ = 1;
    coef_ = columns(in.json, "coef", in.path, in.width());
    offset_ = number(in.json, "offset", in.path);
    intercept_ = {-offset_};  // s + -offset is s - offset, bit for bit
  }

  bool isClassifier() const override { return false; }
  bool supports(Method m) const override {
    return m == Method::Predict || m == Method::DecisionFunction || m == Method::ScoreSamples;
  }
  size_t width(Method) const override { return 1; }
  void compute(Method m, const double* x, double* out) const override {
    const double dec = decision(0, x);
    if (m == Method::DecisionFunction) {
      out[0] = dec;
    } else if (m == Method::ScoreSamples) {
      out[0] = dec + offset_;
    } else {
      out[0] = dec >= 0 ? 1 : -1;
    }
  }

 private:
  double offset_ = 0;
};

enum class Proba { None, Logistic, Softmax, ModifiedHuber };

// "coef": [[n_features] per row], "intercept": [rows], "proba": how
// predict_proba turns decisions into probabilities (absent: no predict_proba).
// One row for a binary classifier (decision > 0 picks classes_[1]), one row
// per class otherwise (argmax, first on ties).
class LinearClassifier : public LinearModel {
 public:
  explicit LinearClassifier(const StepInput& in) : LinearModel(in) {
    const Value& json = in.json;
    const size_t width = in.width();
    const std::string& path = in.path;
    const size_t numClasses = in.numClasses;
    numClasses_ = numClasses;
    nOut_ = numClasses == 2 ? 1 : numClasses;
    // Multilabel (RidgeClassifier fitted on a label indicator): a decision
    // per label, and each label 1 where it is above 0.
    multilabel_ = !in.outputClasses.empty();
    if (multilabel_) {
      for (size_t k = 0; k < in.outputClasses.size(); ++k) {
        if (in.outputClasses[k] != 2) {
          fail(in.label + " is multilabel, so 'output.classes[" + std::to_string(k) + "]' must have two classes");
        }
      }
      nOut_ = in.outputClasses.size();
    } else if (numClasses < 2) {
      // One row of coefficients is a binary model: two probabilities.
      fail(in.label + " needs at least two classes");
    }
    const Value& coef = member(json, "coef", path);
    if (!coef.isArray() || coef.type() != Value::Type::Array || coef.size() != nOut_) {
      fail("'" + path + "coef' must be an array of " + std::to_string(nOut_) + " rows for " +
           std::to_string(numClasses) + " classes");
    }
    for (size_t k = 0; k < nOut_; ++k) {
      std::vector<double> row =
          numbersOf(coef.at(k), path + "coef[" + std::to_string(k) + "]", width, "the step receives columns:");
      coef_.insert(coef_.end(), row.begin(), row.end());
    }
    intercept_ = numbersOf(member(json, "intercept", path), path + "intercept", nOut_, "coef has rows:");
    // LogisticRegressionCV's score uses its `scoring` (0.20): the file names
    // one other than accuracy, which the runtime doesn't repeat.
    const Value* scoring = json.find("scoring");
    customScoring_ = scoring && !scoring->isNull();
    const Value* proba = json.find("proba");
    if (proba && !proba->isNull()) {
      const std::string& kind = string(json, "proba", path);
      if (kind == "logistic") {
        proba_ = Proba::Logistic;
      } else if (kind == "softmax") {
        proba_ = Proba::Softmax;
      } else if (kind == "modified_huber") {
        proba_ = Proba::ModifiedHuber;
      } else {
        fail("'" + path + "proba' must be logistic, softmax or modified_huber (got '" + kind + "')");
      }
      if (multilabel_) fail("'" + path + "proba' must be null for a multilabel model");
    }
  }

  bool isClassifier() const override { return true; }
  ScoreKind scoreKind() const override { return customScoring_ ? ScoreKind::None : ScoreKind::Default; }

  bool supports(Method m) const override {
    if (m == Method::PredictProba) return proba_ != Proba::None;
    return m == Method::Predict || m == Method::DecisionFunction;
  }

  size_t width(Method m) const override {
    if (m == Method::PredictProba) return numClasses_;
    if (m == Method::DecisionFunction) return nOut_;
    return multilabel_ ? nOut_ : 1;
  }

  void compute(Method m, const double* x, double* out) const override {
    switch (m) {
      case Method::Predict:
        if (multilabel_) {
          for (size_t k = 0; k < nOut_; ++k) out[k] = decision(k, x) > 0 ? 1 : 0;
          return;
        }
        out[0] = static_cast<double>(predictIndex(x));
        return;
      case Method::DecisionFunction:
        for (size_t k = 0; k < nOut_; ++k) out[k] = decision(k, x);
        return;
      case Method::PredictProba:
        proba(x, out);
        return;
      default:
        break;
    }
    fail(std::string("this classifier has no ") + methodName(m));
  }

 private:
  bool customScoring_ = false;
  size_t predictIndex(const double* x) const {
    if (nOut_ == 1) return decision(0, x) > 0 ? 1 : 0;
    size_t best = 0;
    double bestScore = decision(0, x);
    for (size_t k = 1; k < nOut_; ++k) {
      const double s = decision(k, x);
      if (s > bestScore) {
        best = k;
        bestScore = s;
      }
    }
    return best;
  }

  // Writes numClasses_ probabilities.
  void proba(const double* x, double* out) const {
    const size_t n = numClasses_;
    switch (proba_) {
      case Proba::Logistic:
        // LinearClassifierMixin._predict_proba_lr: expit, then one-vs-rest
        // normalisation for more than two classes.
        if (nOut_ == 1) {
          const double p = expit(decision(0, x));
          out[0] = 1 - p;
          out[1] = p;
          return;
        }
        for (size_t k = 0; k < n; ++k) out[k] = expit(decision(k, x));
        normalise(out);
        return;
      case Proba::Softmax: {
        // sklearn.utils.extmath.softmax. A binary model has one decision d;
        // multinomial treats it as [-d, d].
        if (nOut_ == 1) {
          const double d = decision(0, x);
          out[0] = -d;
          out[1] = d;
        } else {
          for (size_t k = 0; k < n; ++k) out[k] = decision(k, x);
        }
        double max = out[0];
        for (size_t k = 1; k < n; ++k) {
          if (out[k] > max) max = out[k];
        }
        double sum = 0;
        for (size_t k = 0; k < n; ++k) {
          out[k] -= max;
          out[k] = std::exp(out[k]);
          sum += out[k];
        }
        for (size_t k = 0; k < n; ++k) out[k] /= sum;
        return;
      }
      case Proba::ModifiedHuber:
        // SGDClassifier.predict_proba for loss="modified_huber".
        if (nOut_ == 1) {
          const double p = (clip1(decision(0, x)) + 1.0) / 2.0;
          out[0] = 1.0 - p;
          out[1] = p;
          return;
        }
        for (size_t k = 0; k < n; ++k) {
          double p = clip1(decision(k, x));
          p += 1.0;
          p /= 2.0;
          out[k] = p;
        }
        normalise(out);
        return;
      case Proba::None:
        break;
    }
    fail("this classifier has no predict_proba");
  }

  static double clip1(double v) { return v < -1.0 ? -1.0 : (v > 1.0 ? 1.0 : v); }

  // Divides by the row sum; a row of zeros becomes uniform, as in sklearn.
  void normalise(double* out) const {
    double sum = 0;
    for (size_t k = 0; k < numClasses_; ++k) sum += out[k];
    if (sum == 0) {
      for (size_t k = 0; k < numClasses_; ++k) out[k] = 1;
      sum = static_cast<double>(numClasses_);
    }
    for (size_t k = 0; k < numClasses_; ++k) out[k] /= sum;
  }

  size_t numClasses_ = 0;
  Proba proba_ = Proba::None;
  bool multilabel_ = false;
};

// The Dummy models' deterministic strategies: the same answer for every row,
// whatever its values (scikit-learn doesn't check them). DummyClassifier:
// "proba": [n_classes], "predict": the index of the class predict gives, and
// optionally (0.22) "decision": decision_function's value, for scikit-learn's
// _ConstantPredictor (a one-vs-rest or output-code member whose column was
// constant in training: y_ for decision_function, [1 - y_, y_] for
// predict_proba). DummyRegressor: "constant": number.
class DummyClassifier : public Estimator {
 public:
  explicit DummyClassifier(const StepInput& in) : Estimator(in) {
    proba_ = numbersOf(member(in.json, "proba", in.path), in.path + "proba", in.numClasses, "classes has");
    predict_ = static_cast<size_t>(wholeNumber(number(in.json, "predict", in.path), in.path + "predict", 0,
                                               static_cast<int64_t>(in.numClasses) - 1));
    if (in.json.find("decision")) {
      decision_ = number(in.json, "decision", in.path);
      if (!std::isfinite(decision_)) fail("'" + in.path + "decision' must be a finite number");
      hasDecision_ = true;
    }
  }

  bool acceptsMissing() const override { return true; }
  bool acceptsInfinite() const override { return true; }
  bool isClassifier() const override { return true; }
  bool supports(Method m) const override {
    return m == Method::Predict || m == Method::PredictProba || (m == Method::DecisionFunction && hasDecision_);
  }
  size_t width(Method m) const override { return m == Method::PredictProba ? proba_.size() : 1; }
  void compute(Method m, const double*, double* out) const override {
    if (m == Method::PredictProba) {
      std::copy(proba_.begin(), proba_.end(), out);
    } else if (m == Method::DecisionFunction) {
      out[0] = decision_;
    } else {
      out[0] = static_cast<double>(predict_);
    }
  }
  double magnitude(const double*) const override { return std::fmax(1, std::fabs(decision_)); }

 private:
  std::vector<double> proba_;
  size_t predict_ = 0;
  double decision_ = 0;
  bool hasDecision_ = false;
};

class DummyRegressor : public Estimator {
 public:
  explicit DummyRegressor(const StepInput& in) : Estimator(in), constant_(number(in.json, "constant", in.path)) {}

  bool acceptsMissing() const override { return true; }
  bool acceptsInfinite() const override { return true; }
  bool isClassifier() const override { return false; }
  bool supports(Method m) const override { return m == Method::Predict; }
  size_t width(Method) const override { return 1; }
  void compute(Method, const double*, double* out) const override { out[0] = constant_; }
  double magnitude(const double*) const override { return std::fabs(constant_); }

 private:
  double constant_;
};

}  // namespace

double expit(double x) {
  // scipy.special.expit
  return 1.0 / (1.0 + std::exp(-x));
}

double logit(double x) {
  if (0.3 < x && x < 0.65) {
    const double s = 2 * (x - 0.5);
    return std::log1p(s) - std::log1p(-s);
  }
  return std::log(x / (1 - x));
}

const char* methodName(Method m) {
  switch (m) {
    case Method::Predict:
      return "predict";
    case Method::PredictProba:
      return "predict_proba";
    case Method::DecisionFunction:
      return "decision_function";
    case Method::Transform:
      return "transform";
    case Method::ScoreSamples:
      return "score_samples";
    case Method::Apply:
      return "apply";
    case Method::PredictLogProba:
      return "predict_log_proba";
    case Method::InverseTransform:
      return "inverse_transform";
    case Method::DecisionPath:
      return "decision_path";
    case Method::KNeighbors:
      return "kneighbors";
    case Method::RadiusNeighbors:
      return "radius_neighbors";
    case Method::StagedPredict:
      return "staged_predict";
    case Method::StagedPredictProba:
      return "staged_predict_proba";
    case Method::StagedDecisionFunction:
      return "staged_decision_function";
    case Method::PredictJointLogProba:
      return "predict_joint_log_proba";
    case Method::PredictStd:
      return "predict_std";
    case Method::PredictCov:
      return "predict_cov";
    case Method::Mahalanobis:
      return "mahalanobis";
    case Method::ScoreTerm:
      return "score term";  // internal: methodFromName() doesn't read it
  }
  return "unknown";
}

bool methodFromName(const std::string& name, Method* out) {
  for (Method m :
       {Method::Predict, Method::PredictProba, Method::DecisionFunction, Method::Transform, Method::ScoreSamples,
        Method::Apply, Method::PredictLogProba, Method::InverseTransform, Method::DecisionPath, Method::KNeighbors,
        Method::RadiusNeighbors, Method::StagedPredict, Method::StagedPredictProba, Method::StagedDecisionFunction,
        Method::PredictJointLogProba, Method::PredictStd, Method::PredictCov, Method::Mahalanobis}) {
    if (name == methodName(m)) {
      *out = m;
      return true;
    }
  }
  return false;
}

double StringTable::intern(const std::string& s) {
  auto it = ids_.find(s);
  if (it != ids_.end()) return static_cast<double>(it->second);
  ids_.emplace(s, strings_.size());
  strings_.push_back(s);
  return static_cast<double>(strings_.size() - 1);
}

double StringTable::find(const std::string& s) const {
  auto it = ids_.find(s);
  return it == ids_.end() ? kUnknownString : static_cast<double>(it->second);
}

const std::string& StringTable::text(double id) const {
  return strings_.at(static_cast<size_t>(id));
}

namespace {
thread_local const CallStrings* currentCallStrings = nullptr;
}  // namespace

CallStringsScope::CallStringsScope(const CallStrings* strings) : previous_(currentCallStrings) {
  currentCallStrings = strings;
}

CallStringsScope::~CallStringsScope() {
  currentCallStrings = previous_;
}

const std::string* textOf(const StringTable& known, double id) {
  if (currentCallStrings) return currentCallStrings->text(id);
  if (!(id >= 0) || id >= static_cast<double>(known.size())) return nullptr;
  return &known.text(id);
}

// Every value of every row passes through these, so the usual case (a
// finite value) is tested here, with the step's virtual float32Input() asked
// once; checkValue() is only called for a value that may be refused.
void StepBase::check(const double* x) const {
  const bool float32 = float32Input();
  const size_t n = names_.size();
  for (size_t j = 0; j < n; ++j) {
    const double v = x[j];
    if (std::isfinite(v) && !(float32 && std::fabs(v) >= kFloat32Overflow)) continue;
    checkValue(j, v);
  }
}

void StepBase::checkSparse(const SparseRow& x) const {
  const bool float32 = float32Input();
  const size_t n = x.index.size();
  for (size_t k = 0; k < n; ++k) {
    const double v = x.value[k];
    if (std::isfinite(v) && !(float32 && std::fabs(v) >= kFloat32Overflow)) continue;
    checkValue(x.index[k], v);
  }
}

void StepBase::checkValue(size_t j, double v) const {
  const bool tooLarge = float32Input() && std::fabs(v) >= kFloat32Overflow;
  if (std::isfinite(v) && !tooLarge) return;
  if (std::isnan(v)) {
    if (acceptsMissing()) return;
    throw ValueError("'" + names_[j] + "' is missing (null or NaN), and " + label_ +
                     " doesn't accept missing values; add a SimpleImputer before it");
  }
  if (acceptsInfinite()) return;
  throw ValueError("'" + names_[j] + "' is " + (std::isinf(v) ? "infinite" : "too large for float32") + "; " + label_ +
                   " needs finite values");
}

std::string ColumnNames::operator[](size_t i) const {
  // The last run that starts at or before i.
  auto it = std::upper_bound(runs_.begin(), runs_.end(), i, [](size_t v, const Run& r) { return v < r.offset; });
  const Run& r = *(it - 1);
  const size_t k = i - r.offset;
  return r.numbered ? r.prefix + std::to_string(k) : r.list[k];
}

void ColumnNames::push_back(std::string name) {
  if (runs_.empty() || runs_.back().numbered) {
    Run r;
    r.offset = size_;
    runs_.push_back(std::move(r));
  }
  runs_.back().list.push_back(std::move(name));
  ++size_;
}

void ColumnNames::appendNumbered(const std::string& prefix, size_t count) {
  if (count == 0) return;
  Run r;
  r.offset = size_;
  r.prefix = prefix;
  r.count = count;
  r.numbered = true;
  runs_.push_back(std::move(r));
  size_ += count;
}

void ColumnNames::append(const ColumnNames& other, const std::string& prefix) {
  for (const Run& r : other.runs_) {
    if (r.numbered) {
      appendNumbered(prefix + r.prefix, r.count);
    } else {
      for (const auto& n : r.list) push_back(prefix + n);
    }
  }
}

std::vector<std::string> ColumnNames::toVector() const {
  std::vector<std::string> v;
  v.reserve(size_);
  for (size_t i = 0; i < size_; ++i) v.push_back((*this)[i]);
  return v;
}

void SparseRow::toDense(double* out) const {
  std::fill(out, out + width, 0.0);
  for (size_t k = 0; k < index.size(); ++k) out[index[k]] = value[k];
}

void Transformer::transformToSparse(const double*, SparseRow&) const {
  throw std::logic_error(label() + " doesn't write sparse rows");
}

void Transformer::transformSparse(const SparseRow&, SparseRow&) const {
  throw std::logic_error(label() + " doesn't read sparse rows");
}

void Transformer::checkInverse(const double* in) const {
  const InverseInput accepts = inverseInput();
  if (accepts == InverseInput::Any) return;
  for (size_t j = 0; j < outputWidth(); ++j) {
    const double v = in[j];
    if (std::isfinite(v) || (std::isnan(v) && accepts == InverseInput::AllowNaN)) continue;
    throw ValueError("'" + outputNames()[j] + "' is " + (std::isnan(v) ? "missing (NaN)" : "infinite") + ", and " +
                     label() + "'s inverse_transform " +
                     (accepts == InverseInput::AllowNaN ? "takes no infinite values" : "needs finite values"));
  }
}

void Transformer::inverseTransform(const double*, double*) const {
  throw std::logic_error(label() + " has no inverse_transform");
}

void Estimator::computeSparse(Method, const SparseRow&, double*) const {
  throw std::logic_error(label() + " doesn't read sparse rows");
}

bool Estimator::predictScores(const double* x, std::vector<double>& out) const {
  if (!isClassifier() || !supports(Method::DecisionFunction)) return false;
  out.resize(width(Method::DecisionFunction));
  compute(Method::DecisionFunction, x, out.data());
  return true;
}

// numpy's pairwise_sum (numpy/_core/src/umath/loops_utils.h.src) for a
// contiguous array: eight running sums for blocks up to 128 values, halves
// above that.
double numpySum(const double* a, size_t n) {
  if (n < 8) {
    double res = 0.;
    for (size_t i = 0; i < n; ++i) res += a[i];
    return res;
  }
  if (n <= 128) {
    double r[8];
    for (size_t k = 0; k < 8; ++k) r[k] = a[k];
    size_t i = 8;
    for (; i < n - (n % 8); i += 8) {
      for (size_t k = 0; k < 8; ++k) r[k] += a[i + k];
    }
    double res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
    for (; i < n; ++i) res += a[i];
    return res;
  }
  size_t n2 = n / 2;
  n2 -= n2 % 8;
  return numpySum(a, n2) + numpySum(a + n2, n - n2);
}

std::unique_ptr<Transformer> makeStandardScaler(const StepInput& in) {
  return std::make_unique<StandardScaler>(in);
}

std::unique_ptr<Transformer> makeMinMaxScaler(const StepInput& in) {
  return std::make_unique<MinMaxScaler>(in);
}

std::unique_ptr<Transformer> makeMaxAbsScaler(const StepInput& in) {
  return std::make_unique<MaxAbsScaler>(in);
}

std::unique_ptr<Transformer> makeRobustScaler(const StepInput& in) {
  return std::make_unique<RobustScaler>(in);
}

std::unique_ptr<Transformer> makeMissingIndicator(const StepInput& in) {
  return std::make_unique<MissingIndicator>(in);
}

std::unique_ptr<Transformer> makeSimpleImputer(const StepInput& in) {
  return std::make_unique<SimpleImputer>(in);
}

std::unique_ptr<Estimator> makeLinearRegressor(const StepInput& in) {
  return std::make_unique<LinearRegressor>(in);
}

std::unique_ptr<Estimator> makeLinearClassifier(const StepInput& in) {
  return std::make_unique<LinearClassifier>(in);
}

std::unique_ptr<Estimator> makeLinearOneClass(const StepInput& in) {
  return std::make_unique<LinearOneClass>(in);
}

std::unique_ptr<Estimator> makeDummyClassifier(const StepInput& in) {
  return std::make_unique<DummyClassifier>(in);
}

std::unique_ptr<Estimator> makeDummyRegressor(const StepInput& in) {
  return std::make_unique<DummyRegressor>(in);
}

}  // namespace learnkit

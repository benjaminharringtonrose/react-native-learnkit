#include "Steps.h"

#include <cmath>
#include <stdexcept>
#include <string>

#include "JsonValue.h"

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

[[noreturn]] void fail(const std::string& msg) {
  throw std::runtime_error(msg);
}

const Value& member(const Value& obj, const char* key, const std::string& path) {
  const Value* v = obj.find(key);
  if (!v) fail("model file is missing '" + path + key + "'");
  return *v;
}

// A number, or null for NaN (the file is strict JSON, which has no NaN).
bool readNumber(const Value& v, double* out) {
  if (v.type() == Value::Type::Number) {
    *out = v.number();
    return true;
  }
  if (v.isNull()) {
    *out = std::nan("");
    return true;
  }
  return false;
}

double number(const Value& obj, const char* key, const std::string& path) {
  double d = 0;
  if (!readNumber(member(obj, key, path), &d)) fail("'" + path + key + "' must be a number or null");
  return d;
}

bool boolean(const Value& obj, const char* key, const std::string& path) {
  const Value& v = member(obj, key, path);
  if (v.type() != Value::Type::Bool) fail("'" + path + key + "' must be true or false");
  return v.number() != 0;
}

const std::string& string(const Value& obj, const char* key, const std::string& path) {
  const Value& v = member(obj, key, path);
  if (!v.isString()) fail("'" + path + key + "' must be a string");
  return v.string();
}

// An array of `n` numbers; `what` describes n for the message.
std::vector<double> numbersOf(const Value& v, const std::string& name, size_t n, const char* what) {
  if (!v.isArray()) fail("'" + name + "' must be an array of numbers");
  if (v.size() != n) {
    fail("'" + name + "' has " + std::to_string(v.size()) + " values but " + what + " " + std::to_string(n));
  }
  std::vector<double> out(n);
  for (size_t i = 0; i < n; ++i) {
    if (v.type() == Value::Type::NumberArray) {
      out[i] = v.numberAt(i);
    } else if (!readNumber(v.at(i), &out[i])) {
      fail("'" + name + "[" + std::to_string(i) + "]' must be a number or null");
    }
  }
  return out;
}

// One number per input column.
std::vector<double> columns(const Value& obj, const char* key, const std::string& path, size_t width) {
  return numbersOf(member(obj, key, path), path + key, width, "the step receives columns:");
}

// Like columns(), or empty when the value is null (sklearn's None).
std::vector<double> optionalColumns(const Value& obj, const char* key, const std::string& path, size_t width) {
  const Value& v = member(obj, key, path);
  if (v.isNull()) return {};
  return numbersOf(v, path + key, width, "the step receives columns:");
}

// ---------------------------------------------------------------------------
// Scalers
// ---------------------------------------------------------------------------

// StandardScaler: x = (x - mean) / scale. mean is null when with_mean=False,
// scale when with_std=False.
class StandardScaler : public Transformer {
 public:
  StandardScaler(const Value& json, size_t width, const std::string& path) {
    nIn_ = nOut_ = width;
    mean_ = optionalColumns(json, "mean", path, width);
    scale_ = optionalColumns(json, "scale", path, width);
  }

  void transform(const double* in, double* out) const override {
    for (size_t j = 0; j < nIn_; ++j) {
      double v = in[j];
      if (!mean_.empty()) v -= mean_[j];
      if (!scale_.empty()) v /= scale_[j];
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
  MinMaxScaler(const Value& json, size_t width, const std::string& path) {
    nIn_ = nOut_ = width;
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
    for (size_t j = 0; j < nIn_; ++j) {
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
  MaxAbsScaler(const Value& json, size_t width, const std::string& path) {
    nIn_ = nOut_ = width;
    scale_ = columns(json, "scale", path, width);
    clip_ = boolean(json, "clip", path);
  }

  void transform(const double* in, double* out) const override {
    for (size_t j = 0; j < nIn_; ++j) {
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

 private:
  std::vector<double> scale_;
  bool clip_ = false;
};

// RobustScaler: x = (x - center) / scale. center is null when
// with_centering=False, scale when with_scaling=False.
class RobustScaler : public Transformer {
 public:
  RobustScaler(const Value& json, size_t width, const std::string& path) {
    nIn_ = nOut_ = width;
    center_ = optionalColumns(json, "center", path, width);
    scale_ = optionalColumns(json, "scale", path, width);
  }

  void transform(const double* in, double* out) const override {
    for (size_t j = 0; j < nIn_; ++j) {
      double v = in[j];
      if (!center_.empty()) v -= center_[j];
      if (!scale_.empty()) v /= scale_[j];
      out[j] = v;
    }
  }

 private:
  std::vector<double> center_;
  std::vector<double> scale_;
};

// ---------------------------------------------------------------------------
// SimpleImputer (numeric columns)
// ---------------------------------------------------------------------------

// Replaces each missing value with its column's statistic. Like sklearn, it
// drops columns whose statistic is NaN (no value seen in fit) unless
// keep_empty_features=True, then appends one 0/1 column per entry of
// `indicator` (add_indicator=True: indicator_.features_).
class SimpleImputer : public Transformer {
 public:
  SimpleImputer(const Value& json, size_t width, const std::string& path) {
    nIn_ = width;
    missing_ = number(json, "missing_values", path);
    missingIsNaN_ = std::isnan(missing_);
    statistics_ = columns(json, "statistics", path, width);
    const bool keepEmpty = boolean(json, "keep_empty_features", path);
    for (size_t j = 0; j < width; ++j) {
      if (keepEmpty || !std::isnan(statistics_[j])) keep_.push_back(j);
    }
    const Value& indicator = member(json, "indicator", path);
    if (!indicator.isNull()) {
      if (!indicator.isArray()) fail("'" + path + "indicator' must be an array of column indices or null");
      for (size_t i = 0; i < indicator.size(); ++i) {
        const double c = indicator.numberAt(i);
        if (c < 0 || c != std::floor(c) || c >= static_cast<double>(width)) {
          fail("'" + path + "indicator[" + std::to_string(i) + "]' must be a column index below " +
               std::to_string(width));
        }
        indicator_.push_back(static_cast<size_t>(c));
      }
    }
    nOut_ = keep_.size() + indicator_.size();
    if (nOut_ == 0) fail("'" + path + "statistics' leaves no columns to output");
  }

  // With a numeric missing_values, sklearn rejects NaN in the input.
  bool acceptsMissing() const override { return missingIsNaN_; }

  void transform(const double* in, double* out) const override {
    size_t k = 0;
    for (size_t j : keep_) {
      out[k++] = isMissing(in[j]) ? statistics_[j] : in[j];
    }
    for (size_t j : indicator_) out[k++] = isMissing(in[j]) ? 1.0 : 0.0;
  }

  std::vector<std::string> outputNames(const std::vector<std::string>& in) const override {
    std::vector<std::string> names;
    for (size_t j : keep_) names.push_back(in[j]);
    for (size_t j : indicator_) names.push_back("missingindicator_" + in[j]);
    return names;
  }

 private:
  bool isMissing(double v) const { return missingIsNaN_ ? std::isnan(v) : v == missing_; }

  double missing_ = 0;
  bool missingIsNaN_ = true;
  std::vector<double> statistics_;
  std::vector<size_t> keep_;
  std::vector<size_t> indicator_;
};

// ---------------------------------------------------------------------------
// Linear models
// ---------------------------------------------------------------------------

// decision_k = sum_j coef[k][j] * x[j] + intercept[k], summed left to right.
// sklearn sums through BLAS in an order of its choosing, so results match it
// within a tolerance scaled by magnitude(), not bit for bit.
class LinearModel : public Estimator {
 public:
  double magnitude(const double* x) const override {
    double best = 0;
    for (size_t k = 0; k < nOut_; ++k) {
      const double* w = &coef_[k * nIn_];
      double s = std::fabs(intercept_[k]);
      for (size_t j = 0; j < nIn_; ++j) s += std::fabs(w[j] * x[j]);
      if (s > best) best = s;
    }
    return best;
  }

 protected:
  double decision(size_t k, const double* x) const {
    const double* w = &coef_[k * nIn_];
    double s = 0;
    for (size_t j = 0; j < nIn_; ++j) s += x[j] * w[j];
    return s + intercept_[k];
  }

  size_t nOut_ = 0;                // rows of coef_
  std::vector<double> coef_;       // nOut_ x nIn_, row-major
  std::vector<double> intercept_;  // nOut_
};

// "coef": [n_features], "intercept": number.
class LinearRegressor : public LinearModel {
 public:
  LinearRegressor(const Value& json, size_t width, const std::string& path) {
    nIn_ = width;
    nOut_ = 1;
    coef_ = columns(json, "coef", path, width);
    intercept_ = {number(json, "intercept", path)};
  }

  bool isClassifier() const override { return false; }
  bool supports(Method m) const override { return m == Method::Predict; }
  size_t width(Method) const override { return 1; }
  void compute(Method, const double* x, double* out) const override { out[0] = decision(0, x); }
};

enum class Proba { None, Logistic, Softmax, ModifiedHuber };

double expit(double x) {
  // scipy.special.expit
  return 1.0 / (1.0 + std::exp(-x));
}

// "coef": [[n_features] per row], "intercept": [rows], "proba": how
// predict_proba turns decisions into probabilities (absent: no predict_proba).
// One row for a binary classifier (decision > 0 picks classes_[1]), one row
// per class otherwise (argmax, first on ties).
class LinearClassifier : public LinearModel {
 public:
  LinearClassifier(const Value& json, size_t width, const std::string& path, size_t numClasses) {
    nIn_ = width;
    numClasses_ = numClasses;
    nOut_ = numClasses == 2 ? 1 : numClasses;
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
    }
  }

  bool isClassifier() const override { return true; }

  bool supports(Method m) const override {
    if (m == Method::PredictProba) return proba_ != Proba::None;
    return m == Method::Predict || m == Method::DecisionFunction;
  }

  size_t width(Method m) const override {
    if (m == Method::PredictProba) return numClasses_;
    if (m == Method::DecisionFunction) return nOut_;
    return 1;
  }

  void compute(Method m, const double* x, double* out) const override {
    switch (m) {
      case Method::Predict:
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
};

}  // namespace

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
  }
  return "unknown";
}

bool methodFromName(const std::string& name, Method* out) {
  for (Method m : {Method::Predict, Method::PredictProba, Method::DecisionFunction, Method::Transform,
                   Method::ScoreSamples, Method::Apply}) {
    if (name == methodName(m)) {
      *out = m;
      return true;
    }
  }
  return false;
}

std::unique_ptr<Transformer> makeStandardScaler(const Value& json, size_t width, const std::string& path) {
  return std::make_unique<StandardScaler>(json, width, path);
}

std::unique_ptr<Transformer> makeMinMaxScaler(const Value& json, size_t width, const std::string& path) {
  return std::make_unique<MinMaxScaler>(json, width, path);
}

std::unique_ptr<Transformer> makeMaxAbsScaler(const Value& json, size_t width, const std::string& path) {
  return std::make_unique<MaxAbsScaler>(json, width, path);
}

std::unique_ptr<Transformer> makeRobustScaler(const Value& json, size_t width, const std::string& path) {
  return std::make_unique<RobustScaler>(json, width, path);
}

std::unique_ptr<Transformer> makeSimpleImputer(const Value& json, size_t width, const std::string& path) {
  return std::make_unique<SimpleImputer>(json, width, path);
}

std::unique_ptr<Estimator> makeLinearRegressor(const Value& json, size_t width, const std::string& path, size_t) {
  return std::make_unique<LinearRegressor>(json, width, path);
}

std::unique_ptr<Estimator> makeLinearClassifier(const Value& json, size_t width, const std::string& path,
                                                size_t numClasses) {
  return std::make_unique<LinearClassifier>(json, width, path, numClasses);
}

}  // namespace learnkit

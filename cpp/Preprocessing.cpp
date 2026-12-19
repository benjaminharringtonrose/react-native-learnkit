// Preprocessing that isn't scaling or encoding: Binarizer, Normalizer,
// KBinsDiscretizer, PolynomialFeatures, PowerTransformer, and the fitted
// feature selectors (VarianceThreshold, SelectKBest, SelectFromModel, RFE
// and the rest), which all keep a fixed set of columns.
//
// Core file: C++17.
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "JsonValue.h"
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

// Binarizer: x = 1 if x > threshold else 0. scikit-learn refuses NaN and
// infinite input here.
class Binarizer : public Transformer {
 public:
  explicit Binarizer(const StepInput& in) : Transformer(in) {
    sameOutputs();
    threshold_ = number(in.json, "threshold", in.path);
    if (!std::isfinite(threshold_)) fail("'" + in.path + "threshold' must be a finite number");
  }

  bool acceptsMissing() const override { return false; }

  void transform(const double* in, double* out) const override {
    for (size_t j = 0; j < inputWidth(); ++j) out[j] = in[j] > threshold_ ? 1.0 : 0.0;
  }

 private:
  double threshold_ = 0;
};

// Normalizer: x = x / norm(x), the row's l1, l2 or max norm, where a norm
// under 10 * DBL_EPSILON counts as 1 (sklearn's _handle_zeros_in_scale).
// NaN and infinite input are refused, as in sklearn.
//
// "max" is exact. numpy sums "l1" pairwise for a C-ordered array but in
// column order for an F-ordered one, and "l2" with einsum, whose SIMD order
// depends on the CPU; those two match within the parity tolerance rather
// than bit for bit (docs/model-format.md, "Parity").
class Normalizer : public Transformer {
 public:
  explicit Normalizer(const StepInput& in) : Transformer(in) {
    sameOutputs();
    const std::string& norm = string(in.json, "norm", in.path);
    if (norm == "l1") {
      norm_ = Norm::L1;
    } else if (norm == "l2") {
      norm_ = Norm::L2;
    } else if (norm == "max") {
      norm_ = Norm::Max;
    } else {
      fail("'" + in.path + "norm' must be 'l1', 'l2' or 'max' (got '" + norm + "')");
    }
  }

  bool acceptsMissing() const override { return false; }
  bool exact() const override { return norm_ == Norm::Max; }

  void transform(const double* in, double* out) const override {
    const size_t n = inputWidth();
    double norm = 0;
    if (norm_ == Norm::Max) {
      for (size_t j = 0; j < n; ++j) norm = std::fmax(norm, std::fabs(in[j]));
    } else {
      // Per call, not a member: transform() may run on several threads.
      std::vector<double> terms(n);
      for (size_t j = 0; j < n; ++j) terms[j] = norm_ == Norm::L1 ? std::fabs(in[j]) : in[j] * in[j];
      norm = numpySum(terms.data(), n);
      if (norm_ == Norm::L2) norm = std::sqrt(norm);
    }
    if (norm < 10 * DBL_EPSILON) norm = 1.0;
    for (size_t j = 0; j < n; ++j) out[j] = in[j] / norm;
  }

 private:
  enum class Norm { L1, L2, Max };
  Norm norm_ = Norm::L2;
};

// KBinsDiscretizer: column j's bin is the number of its inner edges
// (bin_edges[j][1:-1]) at or below x, as np.searchsorted(..., side="right")
// gives it. "ordinal" writes the bin; "onehot" a block of n_bins[j] columns
// with a 1 at the bin. With "float32" (dtype=np.float32), x is rounded to
// float32 first, as sklearn casts it. NaN and infinities are refused.
class KBinsDiscretizer : public Transformer {
 public:
  explicit KBinsDiscretizer(const StepInput& in) : Transformer(in) {
    const Value& edges = array(in.json, "bin_edges", in.path);
    if (edges.size() != in.width()) {
      fail("'" + in.path + "bin_edges' must have one list per column (" + std::to_string(in.width()) + ")");
    }
    const std::string& encode = string(in.json, "encode", in.path);
    if (encode == "onehot") {
      onehot_ = true;
    } else if (encode != "ordinal") {
      fail("'" + in.path + "encode' must be 'ordinal' or 'onehot' (got '" + encode + "')");
    }
    float32_ = boolean(in.json, "float32", in.path);
    for (size_t j = 0; j < in.width(); ++j) {
      const std::string name = in.path + "bin_edges[" + std::to_string(j) + "]";
      std::vector<double> e = numberArray(edges.at(j), name);
      if (e.size() < 2) fail("'" + name + "' must have at least 2 edges (one bin)");
      for (size_t k = 0; k < e.size(); ++k) {
        if (!std::isfinite(e[k])) fail("'" + name + "[" + std::to_string(k) + "]' must be a finite number");
        if (k > 0 && e[k] < e[k - 1]) fail("'" + name + "' must be in increasing order");
      }
      const size_t bins = e.size() - 1;
      inner_.emplace_back(e.begin() + 1, e.end() - 1);
      std::vector<double> centers(bins);
      for (size_t b = 0; b < bins; ++b) centers[b] = (e[b + 1] + e[b]) * 0.5;
      centers_.push_back(std::move(centers));
      if (onehot_) {
        for (size_t b = 0; b < bins; ++b) {
          outputNames_.push_back(in.names[j] + "_" + std::to_string(b));
          outputKinds_.push_back(ColumnKind::Number);
        }
      } else {
        outputNames_.push_back(in.names[j]);
        outputKinds_.push_back(ColumnKind::Number);
      }
    }
  }

  bool acceptsMissing() const override { return false; }
  bool float32Input() const override { return float32_; }

  void transform(const double* in, double* out) const override {
    for (size_t j = 0; j < inner_.size(); ++j) {
      double v = in[j];
      if (float32_) v = static_cast<double>(static_cast<float>(v));
      const std::vector<double>& e = inner_[j];
      const auto bin = static_cast<size_t>(std::upper_bound(e.begin(), e.end(), v) - e.begin());
      if (onehot_) {
        std::fill(out, out + e.size() + 1, 0.0);
        out[bin] = 1.0;
        out += e.size() + 1;
      } else {
        *out++ = static_cast<double>(bin);
      }
    }
  }

  // scikit-learn's: "onehot" first undoes its OneHotEncoder (each block's
  // first largest value; a block summing to 0 is an error), then a bin
  // becomes its centre, (edges[b + 1] + edges[b]) * 0.5, as float32 when the
  // output was. scikit-learn truncates a bin to an integer and indexes with
  // it; one outside the bins is an error here.
  bool hasInverse() const override { return true; }
  void inverseTransform(const double* in, double* out) const override {
    for (size_t j = 0; j < centers_.size(); ++j) {
      const std::vector<double>& centers = centers_[j];
      double bin;
      if (onehot_) {
        size_t best = 0;
        double sum = 0;
        for (size_t b = 0; b < centers.size(); ++b) sum += in[b];
        for (size_t b = 0; b < centers.size(); ++b) {
          if (std::isnan(in[b])) {  // numpy's argmax stops at the first NaN
            best = b;
            break;
          }
          if (in[b] > in[best]) best = b;
        }
        if (sum == 0) {
          throw ValueError("'" + inputNames()[j] + "' can't be inverted: its one-hot block of " + label() +
                           " is all zeros");
        }
        bin = static_cast<double>(best);
        in += centers.size();
      } else {
        const double given = *in++;
        bin = std::trunc(given);
        if (!(bin >= 0 && bin < static_cast<double>(centers.size()))) {
          throw ValueError("'" + inputNames()[j] + "' has bin " + formatDouble(given) + " but " + label() +
                           " has bins 0 to " + std::to_string(centers.size() - 1) + " for it");
        }
      }
      const double center = centers[static_cast<size_t>(bin)];
      out[j] = float32_ ? static_cast<double>(static_cast<float>(center)) : center;
    }
  }

 private:
  std::vector<std::vector<double>> inner_;
  std::vector<std::vector<double>> centers_;
  bool onehot_ = false;
  bool float32_ = false;
};

// PolynomialFeatures: "terms" builds sklearn's full output, one column at a
// time, in its order: [-1, -1] is the bias column (1), [-1, j] input column
// j, and [k, j] an earlier term times input column j (sklearn reuses the
// lower-degree products the same way). "output" lists the terms written
// (all of them, or the bias and the terms of min_degree and up).
class PolynomialFeatures : public Transformer {
 public:
  explicit PolynomialFeatures(const StepInput& in) : Transformer(in) {
    const Value& terms = array(in.json, "terms", in.path);
    if (terms.size() == 0) fail("'" + in.path + "terms' must not be empty");
    const auto width = static_cast<int64_t>(in.width());
    for (size_t t = 0; t < terms.size(); ++t) {
      const std::string name = in.path + "terms[" + std::to_string(t) + "]";
      const Value& term = terms.at(t);
      const std::vector<double> kj = numberArray(term, name);
      if (kj.size() != 2) fail("'" + name + "' must be a pair [term, column]");
      const int64_t k = wholeNumber(kj[0], name + "[0]", -1, static_cast<int64_t>(t) - 1);
      const int64_t j = wholeNumber(kj[1], name + "[1]", -1, width - 1);
      if (j < 0 && k >= 0) fail("'" + name + "' multiplies by no column");
      terms_.push_back({k, j});
    }
    const std::vector<int64_t> output =
        integers(in.json, "output", in.path, 0, 0, static_cast<int64_t>(terms.size()) - 1);
    if (output.empty()) fail("'" + in.path + "output' must not be empty");
    for (int64_t o : output) {
      output_.push_back(static_cast<size_t>(o));
      outputNames_.push_back("term" + std::to_string(o));
      outputKinds_.push_back(ColumnKind::Number);
    }
  }

  bool acceptsMissing() const override { return false; }

  void transform(const double* in, double* out) const override {
    std::vector<double> xp(terms_.size());
    for (size_t t = 0; t < terms_.size(); ++t) {
      const Term& term = terms_[t];
      if (term.column < 0) {
        xp[t] = 1.0;
      } else if (term.from < 0) {
        xp[t] = in[term.column];
      } else {
        xp[t] = xp[static_cast<size_t>(term.from)] * in[term.column];
      }
    }
    for (size_t o = 0; o < output_.size(); ++o) out[o] = xp[output_[o]];
  }

 private:
  struct Term {
    int64_t from;
    int64_t column;
  };
  std::vector<Term> terms_;
  std::vector<size_t> output_;
};

// PowerTransformer: each column through its Yeo-Johnson or Box-Cox
// transform with lambdas[j], as scipy writes them; then, when "mean" and
// "scale" are not null (standardize=True), x = (x - mean) / scale. NaN
// passes through; Box-Cox refuses x <= 0. log1p, expm1 and log differ in
// their last bits between maths libraries, so the output matches within the
// parity tolerance.
class PowerTransformer : public Transformer {
 public:
  explicit PowerTransformer(const StepInput& in) : Transformer(in) {
    sameOutputs();
    const std::string& method = string(in.json, "method", in.path);
    if (method == "box-cox") {
      boxCox_ = true;
    } else if (method != "yeo-johnson") {
      fail("'" + in.path + "method' must be 'yeo-johnson' or 'box-cox' (got '" + method + "')");
    }
    lambdas_ = columns(in.json, "lambdas", in.path, in.width());
    for (size_t j = 0; j < lambdas_.size(); ++j) {
      if (!std::isfinite(lambdas_[j])) {
        fail("'" + in.path + "lambdas[" + std::to_string(j) + "]' must be a finite number");
      }
    }
    mean_ = optionalColumns(in.json, "mean", in.path, in.width());
    scale_ = optionalColumns(in.json, "scale", in.path, in.width());
    if (mean_.empty() != scale_.empty()) fail("'" + in.path + "mean' and 'scale' must both be null or both arrays");
  }

  bool exact() const override { return false; }

  void transform(const double* in, double* out) const override {
    for (size_t j = 0; j < lambdas_.size(); ++j) {
      const double x = in[j];
      const double l = lambdas_[j];
      double y;
      if (boxCox_) {
        if (x <= 0) {
          throw ValueError("'" + inputNames()[j] + "' is " + std::to_string(x) + "; " + label() +
                           " (Box-Cox) takes only strictly positive values");
        }
        y = std::fabs(l) < 1e-19 ? std::log(x) : std::expm1(l * std::log(x)) / l;
      } else if (x >= 0) {
        y = std::fabs(l) < DBL_EPSILON ? std::log1p(x) : std::expm1(l * std::log1p(x)) / l;
      } else {
        // NaN lands here too, and stays NaN.
        y = std::fabs(l - 2) > DBL_EPSILON ? -std::expm1((2 - l) * std::log1p(-x)) / (2 - l) : -std::log1p(-x);
      }
      if (!mean_.empty()) {
        y -= mean_[j];
        y /= scale_[j];
      }
      out[j] = y;
    }
  }

  // The standardizing undone (x *= scale; x += mean), then scipy's
  // inv_boxcox (exp(x) for lambda 0, else exp(log1p(lambda * x) / lambda)) or
  // scikit-learn's _yeo_johnson_inverse_transform, with np.power.
  bool hasInverse() const override { return true; }
  InverseInput inverseInput() const override { return InverseInput::AllowNaN; }
  bool inverseExact() const override { return false; }
  void inverseTransform(const double* in, double* out) const override {
    for (size_t j = 0; j < lambdas_.size(); ++j) {
      double x = in[j];
      if (!mean_.empty()) {
        x *= scale_[j];
        x += mean_[j];
      }
      const double l = lambdas_[j];
      double y;
      if (boxCox_) {
        y = l == 0 ? std::exp(x) : std::exp(std::log1p(l * x) / l);
      } else if (x >= 0) {
        y = std::fabs(l) < DBL_EPSILON ? std::exp(x) - 1 : std::pow(x * l + 1, 1 / l) - 1;
      } else {
        // NaN lands here too, and stays NaN.
        y = std::fabs(l - 2) > DBL_EPSILON ? 1 - std::pow(-(2 - l) * x + 1, 1 / (2 - l)) : 1 - std::exp(-x);
      }
      out[j] = y;
    }
  }

 private:
  bool boxCox_ = false;
  std::vector<double> lambdas_;
  std::vector<double> mean_;
  std::vector<double> scale_;
};

// A fitted feature selector: "support" lists the input columns it keeps, in
// order (get_support(indices=True)). "allow_nan" is the selector's
// allow_nan tag: sklearn then skips its finiteness check, so NaN and
// infinite values pass through.
class FeatureSelector : public Transformer {
 public:
  explicit FeatureSelector(const StepInput& in) : Transformer(in) {
    const std::vector<int64_t> support =
        integers(in.json, "support", in.path, 0, 0, static_cast<int64_t>(in.width()) - 1);
    if (support.empty()) fail("'" + in.path + "support' must keep at least one column");
    for (size_t k = 0; k < support.size(); ++k) {
      if (k > 0 && support[k] <= support[k - 1]) {
        fail("'" + in.path + "support' must list column indices in increasing order");
      }
      const auto c = static_cast<size_t>(support[k]);
      columns_.push_back(c);
      outputNames_.push_back(in.names[c]);
      outputKinds_.push_back(in.kinds[c]);
    }
    allowNan_ = boolean(in.json, "allow_nan", in.path);
  }

  bool acceptsMissing() const override { return allowNan_; }
  bool acceptsInfinite() const override { return allowNan_; }

  void transform(const double* in, double* out) const override {
    for (size_t k = 0; k < columns_.size(); ++k) out[k] = in[columns_[k]];
  }

  // The kept columns back in place, zeros in the dropped ones.
  bool hasInverse() const override { return true; }
  void inverseTransform(const double* in, double* out) const override {
    std::fill(out, out + inputWidth(), 0.0);
    for (size_t k = 0; k < columns_.size(); ++k) out[columns_[k]] = in[k];
  }

 private:
  std::vector<size_t> columns_;
  bool allowNan_ = false;
};

}  // namespace

std::unique_ptr<Transformer> makeBinarizer(const StepInput& in) {
  return std::make_unique<Binarizer>(in);
}

std::unique_ptr<Transformer> makeNormalizer(const StepInput& in) {
  return std::make_unique<Normalizer>(in);
}

std::unique_ptr<Transformer> makeKBinsDiscretizer(const StepInput& in) {
  return std::make_unique<KBinsDiscretizer>(in);
}

std::unique_ptr<Transformer> makePolynomialFeatures(const StepInput& in) {
  return std::make_unique<PolynomialFeatures>(in);
}

// FunctionTransformer with a numpy function: "func" (and "inverse_func",
// for inverse_transform) the name of an element-wise numpy function, or
// null for the identity. Maths library functions (exp, log, ...) differ from
// numpy's in their last bits, so those outputs match within the parity
// tolerance.
namespace {

const std::vector<std::string>& unaryNames() {
  static const std::vector<std::string> names = {"exp",  "expm1", "exp2",    "log",   "log1p",    "log2", "log10",
                                                 "sqrt", "cbrt",  "square",  "abs",   "negative", "sign", "floor",
                                                 "ceil", "trunc", "rint",    "sinh",  "cosh",     "tanh", "sin",
                                                 "cos",  "tan",   "arcsinh", "arctan",
                                                 // 0.22
                                                 "arcsin", "arccos", "arccosh", "arctanh", "reciprocal", "positive",
                                                 "fabs", "deg2rad", "rad2deg", "expit", "logit"};
  return names;
}

bool exactUnary(const std::string& f) {
  return f.empty() || f == "square" || f == "abs" || f == "negative" || f == "sign" || f == "floor" || f == "ceil" ||
         f == "trunc" || f == "rint" || f == "sqrt" || f == "reciprocal" || f == "positive" || f == "fabs";
}

double applyUnary(const std::string& f, double x) {
  if (f.empty()) return x;
  if (f == "exp") return std::exp(x);
  if (f == "expm1") return std::expm1(x);
  if (f == "exp2") return std::exp2(x);
  if (f == "log") return std::log(x);
  if (f == "log1p") return std::log1p(x);
  if (f == "log2") return std::log2(x);
  if (f == "log10") return std::log10(x);
  if (f == "sqrt") return std::sqrt(x);
  if (f == "cbrt") return std::cbrt(x);
  if (f == "square") return x * x;
  if (f == "abs") return std::fabs(x);
  if (f == "negative") return -x;
  if (f == "sign") return std::isnan(x) ? x : (x > 0) - (x < 0);
  if (f == "floor") return std::floor(x);
  if (f == "ceil") return std::ceil(x);
  if (f == "trunc") return std::trunc(x);
  if (f == "rint") return std::nearbyint(x);
  if (f == "sinh") return std::sinh(x);
  if (f == "cosh") return std::cosh(x);
  if (f == "tanh") return std::tanh(x);
  if (f == "sin") return std::sin(x);
  if (f == "cos") return std::cos(x);
  if (f == "tan") return std::tan(x);
  if (f == "arcsinh") return std::asinh(x);
  if (f == "arcsin") return std::asin(x);
  if (f == "arccos") return std::acos(x);
  if (f == "arccosh") return std::acosh(x);
  if (f == "arctanh") return std::atanh(x);
  if (f == "reciprocal") return 1.0 / x;
  if (f == "positive" || f == "fabs") return f == "fabs" ? std::fabs(x) : x;
  if (f == "deg2rad") return x * (M_PI / 180.0);  // numpy's npy_deg2rad
  if (f == "rad2deg") return x * (180.0 / M_PI);
  if (f == "expit") return expit(x);
  if (f == "logit") return logit(x);
  return std::atan(x);  // arctan
}

std::string unaryName(const Value& json, const char* key, const std::string& path) {
  const Value& v = member(json, key, path);
  if (v.isNull()) return "";
  if (v.isString()) {
    for (const auto& n : unaryNames()) {
      if (n == v.string()) return n;
    }
  }
  std::string list;
  for (const auto& n : unaryNames()) list += (list.empty() ? "" : ", ") + n;
  fail("'" + path + key + "' must be null or one of " + list);
}

class FunctionTransformer : public Transformer {
 public:
  explicit FunctionTransformer(const StepInput& in) : Transformer(in) {
    sameOutputs();
    func_ = unaryName(in.json, "func", in.path);
    inverse_ = unaryName(in.json, "inverse_func", in.path);
  }

  bool acceptsInfinite() const override { return true; }
  bool exact() const override { return exactUnary(func_); }
  // The largest value in and out: a maths library function's last bit.
  double magnitude(const double* in) const override {
    double m = 1;
    for (size_t j = 0; j < inputWidth(); ++j) {
      const double y = applyUnary(func_, in[j]);
      if (std::isfinite(in[j])) m = std::fmax(m, std::fabs(in[j]));
      if (std::isfinite(y)) m = std::fmax(m, std::fabs(y));
    }
    return m;
  }

  void transform(const double* in, double* out) const override {
    for (size_t j = 0; j < inputWidth(); ++j) out[j] = applyUnary(func_, in[j]);
  }

  // scikit-learn's inverse_transform is inverse_func, or the identity.
  bool hasInverse() const override { return true; }
  InverseInput inverseInput() const override { return InverseInput::Any; }
  void inverseTransform(const double* in, double* out) const override {
    for (size_t j = 0; j < inputWidth(); ++j) out[j] = applyUnary(inverse_, in[j]);
  }
  bool inverseExact() const override { return exactUnary(inverse_); }
  double inverseMagnitude(const double* in) const override {
    double m = 1;
    for (size_t j = 0; j < inputWidth(); ++j) {
      const double y = applyUnary(inverse_, in[j]);
      if (std::isfinite(in[j])) m = std::fmax(m, std::fabs(in[j]));
      if (std::isfinite(y)) m = std::fmax(m, std::fabs(y));
    }
    return m;
  }

 private:
  std::string func_, inverse_;
};

}  // namespace

std::unique_ptr<Transformer> makeFunctionTransformer(const StepInput& in) {
  return std::make_unique<FunctionTransformer>(in);
}

// QuantileTransformer: each column through its quantiles, as scikit-learn's
// _transform_col. Forward, the mean of numpy's interp both ways (for
// repeated quantiles), 0 and 1 at the ends; with "normal" output, then
// scipy's norm.ppf (cephes' ndtri), clipped. The inverse undoes it with
// norm.cdf and interp from the references to the quantiles. numpy and scipy
// fuse multiply-adds where the machine has them (arm64) and not elsewhere,
// so their own last bits differ by platform: the runtime doesn't fuse, and
// matches within the parity tolerance.
namespace {

constexpr double kQuantileBounds = 1e-7;  // scikit-learn's BOUNDS_THRESHOLD

// numpy's interp (arr_interp): fp at the ends, the left point's value on an
// exact match, else the line through the two points around x.
double interp(double x, const double* xp, const double* fp, size_t n) {
  if (x < xp[0]) return fp[0];
  if (x > xp[n - 1]) return fp[n - 1];
  size_t lo = 0, hi = n;  // the last j with xp[j] <= x
  while (lo < hi) {
    const size_t mid = lo + ((hi - lo) >> 1);
    if (x >= xp[mid]) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  const size_t j = lo - 1;
  if (j == n - 1 || xp[j] == x) return fp[j];
  const double slope = (fp[j + 1] - fp[j]) / (xp[j + 1] - xp[j]);
  double r = slope * (x - xp[j]) + fp[j];
  if (std::isnan(r)) {
    r = slope * (x - xp[j + 1]) + fp[j + 1];
    if (std::isnan(r) && fp[j] == fp[j + 1]) r = fp[j];
  }
  return r;
}

double polevl(double x, const double* c, int n) {
  double a = c[0];
  for (int i = 1; i <= n; ++i) a = a * x + c[i];
  return a;
}

double p1evl(double x, const double* c, int n) {
  double a = x + c[0];
  for (int i = 1; i < n; ++i) a = a * x + c[i];
  return a;
}

// cephes' ndtri, as scipy's special.ndtri (norm.ppf).
double ndtri(double y0) {
  static const double P0[5] = {-5.99633501014107895267E1, 9.80010754185999661536E1, -5.66762857469070293439E1,
                               1.39312609387279679503E1, -1.23916583867381258016E0};
  static const double Q0[8] = {1.95448858338141759834E0,  4.67627912898881538453E0, 8.63602421390890590575E1,
                               -2.25462687854119370527E2, 2.00260212380060660359E2, -8.20372256168333339912E1,
                               1.59056225126211695515E1,  -1.18331621121330003142E0};
  static const double P1[9] = {4.05544892305962419923E0,   3.15251094599893866154E1,   5.71628192246421288162E1,
                               4.40805073893200834700E1,   1.46849561928858024014E1,   2.18663306850790267539E0,
                               -1.40256079171354495875E-1, -3.50424626827848203418E-2, -8.57456785154685413611E-4};
  static const double Q1[8] = {1.57799883256466749731E1,   4.53907635128879210584E1,  4.13172038254672030440E1,
                               1.50425385692907503408E1,   2.50464946208309415979E0,  -1.42182922854787788574E-1,
                               -3.80806407691578277194E-2, -9.33259480895457427372E-4};
  static const double P2[9] = {3.23774891776946035970E0,  6.91522889068984211695E0,  3.93881025292474443415E0,
                               1.33303460815807542389E0,  2.01485389549179081538E-1, 1.23716634817820021358E-2,
                               3.01581553508235416007E-4, 2.65806974686737550832E-6, 6.23974539184983293730E-9};
  static const double Q2[8] = {6.02427039364742014255E0,  3.67983563856160859403E0,  1.37702099489081330271E0,
                               2.16236993594496635890E-1, 1.34204006088543189037E-2, 3.28014464682127739104E-4,
                               2.89247864745380683936E-6, 6.79019408009981274425E-9};
  constexpr double kExpMinus2 = 0.13533528323661269189;
  if (std::isnan(y0)) return y0;
  if (y0 == 0.0) return -INFINITY;
  if (y0 == 1.0) return INFINITY;
  if (y0 < 0.0 || y0 > 1.0) return NAN;
  bool negate = true;
  double y = y0;
  if (y > 1.0 - kExpMinus2) {
    y = 1.0 - y;
    negate = false;
  }
  if (y > kExpMinus2) {
    y = y - 0.5;
    const double y2 = y * y;
    const double x = y + y * (y2 * polevl(y2, P0, 4) / p1evl(y2, Q0, 8));
    return x * 2.50662827463100050242E0;
  }
  double x = std::sqrt(-2.0 * std::log(y));
  const double x0 = x - std::log(x) / x;
  const double z = 1.0 / x;
  const double x1 = x < 8.0 ? z * polevl(z, P1, 8) / p1evl(z, Q1, 8) : z * polevl(z, P2, 8) / p1evl(z, Q2, 8);
  x = x0 - x1;
  return negate ? -x : x;
}

// norm.cdf (cephes' ndtr), with the maths library's erf and erfc.
double ndtr(double a) {
  if (std::isnan(a)) return a;
  const double x = a * 0.70710678118654752440;  // M_SQRT1_2
  const double z = std::fabs(x);
  if (z < 0.70710678118654752440) return 0.5 + 0.5 * std::erf(x);
  const double y = 0.5 * std::erfc(z);
  return x > 0 ? 1.0 - y : y;
}

class QuantileTransformer : public Transformer {
 public:
  explicit QuantileTransformer(const StepInput& in) : Transformer(in) {
    sameOutputs();
    const std::string& path = in.path;
    const std::string& dist = string(in.json, "output_distribution", path);
    if (dist != "uniform" && dist != "normal") {
      fail("'" + path + "output_distribution' must be \"uniform\" or \"normal\"");
    }
    normal_ = dist == "normal";
    references_ = numbers(in.json, "references", path, 0);
    n_ = references_.size();
    if (n_ == 0) fail("'" + path + "references' must not be empty");
    for (size_t i = 0; i < n_; ++i) {
      if (!(references_[i] >= 0 && references_[i] <= 1) || (i > 0 && references_[i] < references_[i - 1])) {
        fail("'" + path + "references' must rise from 0 to 1");
      }
    }
    const Value& q = array(in.json, "quantiles", path);
    if (q.size() != inputWidth()) {
      fail("'" + path + "quantiles' must have one list per column (" + std::to_string(inputWidth()) + ")");
    }
    for (size_t j = 0; j < inputWidth(); ++j) {
      const std::string name = path + "quantiles[" + std::to_string(j) + "]";
      std::vector<double> col = numbersOf(q.at(j), name, n_, "references has");
      for (size_t i = 0; i < n_; ++i) {
        if (!std::isfinite(col[i]) || (i > 0 && col[i] < col[i - 1])) {
          fail("'" + name + "' must be finite numbers in rising order");
        }
      }
      quantiles_.insert(quantiles_.end(), col.begin(), col.end());
      negated_.insert(negated_.end(), col.rbegin(), col.rend());
    }
    for (double& v : negated_) v = -v;
    for (auto it = references_.rbegin(); it != references_.rend(); ++it) negatedReferences_.push_back(-*it);
    clipMin_ = ndtri(kQuantileBounds - DBL_EPSILON);
    clipMax_ = ndtri(1 - (kQuantileBounds - DBL_EPSILON));
  }

  bool exact() const override { return false; }
  double magnitude(const double*) const override { return 1.0; }

  void transform(const double* in, double* out) const override {
    for (size_t j = 0; j < inputWidth(); ++j) {
      const double* q = &quantiles_[j * n_];
      const double x = in[j];
      if (std::isnan(x)) {
        out[j] = x;
        continue;
      }
      const bool lower = normal_ ? x - kQuantileBounds < q[0] : x == q[0];
      const bool upper = normal_ ? x + kQuantileBounds > q[n_ - 1] : x == q[n_ - 1];
      double y =
          0.5 * (interp(x, q, references_.data(), n_) - interp(-x, &negated_[j * n_], negatedReferences_.data(), n_));
      if (upper) y = 1;
      if (lower) y = 0;
      if (normal_) y = std::min(std::max(ndtri(y), clipMin_), clipMax_);
      out[j] = y;
    }
  }

  bool hasInverse() const override { return true; }
  InverseInput inverseInput() const override { return InverseInput::AllowNaN; }
  bool inverseExact() const override { return false; }
  // The quantiles' scale: the output is one of them, or between two.
  double inverseMagnitude(const double* in) const override {
    double m = 1;
    for (size_t j = 0; j < inputWidth(); ++j) {
      (void)in;
      m = std::max(m, std::max(std::fabs(quantiles_[j * n_]), std::fabs(quantiles_[j * n_ + n_ - 1])));
    }
    return m;
  }
  void inverseTransform(const double* in, double* out) const override {
    for (size_t j = 0; j < inputWidth(); ++j) {
      const double* q = &quantiles_[j * n_];
      double x = in[j];
      if (normal_) x = ndtr(x);
      if (std::isnan(x)) {
        out[j] = x;
        continue;
      }
      const bool lower = normal_ ? x - kQuantileBounds < 0 : x == 0;
      const bool upper = normal_ ? x + kQuantileBounds > 1 : x == 1;
      double y = interp(x, references_.data(), q, n_);
      if (upper) y = q[n_ - 1];
      if (lower) y = q[0];
      out[j] = y;
    }
  }

 private:
  bool normal_ = false;
  size_t n_ = 0;
  std::vector<double> references_, negatedReferences_;
  std::vector<double> quantiles_;  // per column, n_ each
  std::vector<double> negated_;    // per column, -quantiles reversed
  double clipMin_ = 0, clipMax_ = 0;
};

}  // namespace

std::unique_ptr<Transformer> makeQuantileTransformer(const StepInput& in) {
  return std::make_unique<QuantileTransformer>(in);
}

// SplineTransformer: per column, its B-splines' values at x, as scipy's
// BSpline evaluates them (the knot interval, then de Boor's recursion,
// _deBoor_D, then the sum over the coefficients). scipy's recursion
// h[n - 1] += w * (xb - x) is a fused multiply-add on some machines (arm64)
// and not on others, so the output matches within the parity tolerance.
namespace {

struct Spline {
  std::vector<double> t;                         // knots
  std::vector<double> c;                         // rows x splines coefficients
  size_t rows = 0;                               // n = t.size() - k - 1
  bool flat = false;                             // a single unique knot: all zeros
  std::vector<double> fMin, fMax, fpMin, fpMax;  // "constant" and "linear"
  size_t lo = 0, hi = 0;                         // the knots the values range over ("constant", "linear")
  size_t extend = 0;                             // the columns "linear" extends past them
};

class SplineTransformer : public Transformer {
 public:
  explicit SplineTransformer(const StepInput& in) : Transformer(in) {
    const std::string& path = in.path;
    const std::string& ex = string(in.json, "extrapolation", path);
    if (ex != "error" && ex != "constant" && ex != "linear" && ex != "continue" && ex != "periodic") {
      fail("'" + path + "extrapolation' must be error, constant, linear, continue or periodic");
    }
    extrapolation_ = ex;
    k_ = static_cast<size_t>(wholeNumber(number(in.json, "degree", path), path + "degree", 0, 64));
    splines_ = static_cast<size_t>(wholeNumber(number(in.json, "n_splines", path), path + "n_splines", 1,
                                               static_cast<int64_t>(kMaxOutputColumns)));
    includeBias_ = boolean(in.json, "include_bias", path);
    const std::string& missing = string(in.json, "handle_missing", path);
    if (missing != "error" && missing != "zeros") fail("'" + path + "handle_missing' must be error or zeros");
    zerosForMissing_ = missing == "zeros";
    const Value& list = array(in.json, "splines", path);
    if (list.size() != inputWidth()) {
      fail("'" + path + "splines' must have one entry per column (" + std::to_string(inputWidth()) + ")");
    }
    const bool ends = extrapolation_ == "constant" || extrapolation_ == "linear";
    if (ends && k_ > splines_) fail("'" + path + "degree' must not exceed 'n_splines'");
    for (size_t j = 0; j < inputWidth(); ++j) {
      const std::string sp = path + "splines[" + std::to_string(j) + "].";
      const Value& sj = list.at(j);
      if (!sj.isObject()) fail("'" + path + "splines[" + std::to_string(j) + "]' must be an object");
      Spline s;
      s.flat = boolean(sj, "flat", sp);
      s.t = numbers(sj, "knots", sp, 0);
      if (s.t.size() < 2 * k_ + 2)
        fail("'" + sp + "knots' must have at least " + std::to_string(2 * k_ + 2) + " knots");
      for (size_t i = 0; i < s.t.size(); ++i) {
        if (!std::isfinite(s.t[i]) || (i > 0 && s.t[i] < s.t[i - 1])) {
          fail("'" + sp + "knots' must be finite numbers in rising order");
        }
      }
      s.rows = s.t.size() - k_ - 1;
      s.c = matrix(sj, "coef", sp, s.rows, splines_);
      if (ends && !s.flat) {
        s.lo =
            static_cast<size_t>(wholeNumber(number(sj, "lo", sp), sp + "lo", 0, static_cast<int64_t>(s.t.size()) - 1));
        s.hi = static_cast<size_t>(wholeNumber(number(sj, "hi", sp), sp + "hi", static_cast<int64_t>(s.lo),
                                               static_cast<int64_t>(s.t.size()) - 1));
        s.fMin = numbers(sj, "f_min", sp, splines_);
        s.fMax = numbers(sj, "f_max", sp, splines_);
        if (extrapolation_ == "linear") {
          s.fpMin = numbers(sj, "fp_min", sp, splines_);
          s.fpMax = numbers(sj, "fp_max", sp, splines_);
          s.extend = static_cast<size_t>(
              wholeNumber(number(sj, "extend", sp), sp + "extend", 0, static_cast<int64_t>(splines_)));
        }
      }
      spl_.push_back(std::move(s));
      for (size_t i = 0; i < splines_; ++i) {
        if (!includeBias_ && i + 1 == splines_) continue;
        outputNames_.push_back(in.names[j] + "_sp_" + std::to_string(i));
        outputKinds_.push_back(ColumnKind::Number);
      }
    }
    if (outputWidth() == 0) fail("'" + path + "' outputs no columns");
  }

  bool acceptsMissing() const override { return zerosForMissing_; }
  bool exact() const override { return false; }
  double magnitude(const double* in) const override {
    double m = 1;
    for (size_t j = 0; j < inputWidth(); ++j) {
      if (std::isfinite(in[j])) m = std::max(m, std::fabs(in[j]));
    }
    return m;
  }

  void transform(const double* in, double* out) const override {
    std::vector<double> block(splines_), work(2 * k_ + 2);
    size_t o = 0;
    for (size_t j = 0; j < inputWidth(); ++j) {
      feature(j, in[j], block.data(), work.data());
      for (size_t i = 0; i < splines_; ++i) {
        if (!includeBias_ && i + 1 == splines_) continue;
        out[o++] = block[i];
      }
    }
  }

 private:
  void feature(size_t j, double x, double* out, double* work) const {
    const Spline& s = spl_[j];
    std::fill(out, out + splines_, 0.0);
    if (s.flat || std::isnan(x)) return;  // NaN (handle_missing="zeros"): all zeros
    const double tb = s.t[k_], te = s.t[s.rows];
    if (extrapolation_ == "periodic") {
      x = tb + pythonMod(x - tb, te - tb);
      evaluate(s, x, out, work);
    } else if (extrapolation_ == "continue") {
      evaluate(s, x, out, work);
    } else if (extrapolation_ == "error") {
      if (x < tb || x > te) {
        throw ValueError("'" + inputNames()[j] + "' is beyond the limits of the knots, which " + label() +
                         " (extrapolation=\"error\") refuses");
      }
      evaluate(s, x, out, work);
    } else if (s.t[s.lo] <= x && x <= s.t[s.hi]) {
      evaluate(s, x, out, work);
    } else if (extrapolation_ == "constant") {
      if (x < s.t[s.lo]) {
        for (size_t i = 0; i < k_ && i < splines_; ++i) out[i] = s.fMin[i];
      } else {
        for (size_t i = 0; i < k_ && i < splines_; ++i) out[splines_ - k_ + i] = s.fMax[splines_ - k_ + i];
      }
    } else {  // linear
      const double xmin = s.t[s.lo], xmax = s.t[s.hi];
      for (size_t i = 0; i < s.extend; ++i) {
        if (x < xmin) {
          out[i] = s.fMin[i] + (x - xmin) * s.fpMin[i];
        } else {
          const size_t c = splines_ - 1 - i;
          out[c] = s.fMax[c] + (x - xmax) * s.fpMax[c];
        }
      }
    }
  }

  // numpy's float remainder (npy_divmod): fmod, then the divisor's sign.
  static double pythonMod(double a, double b) {
    double mod = std::fmod(a, b);
    if (b == 0) return mod;
    if (mod != 0) {
      if ((b < 0) != (mod < 0)) mod += b;
    } else {
      mod = std::copysign(0.0, b);
    }
    return mod;
  }

  // scipy's evaluate_spline at x (extrapolating outside the knots).
  void evaluate(const Spline& s, double x, double* out, double* work) const {
    // _find_interval: the last l in [k, n - 1] with t[l] <= x.
    size_t l = k_;
    while (l + 1 < s.rows + 1 && l + 1 <= s.rows - 1 && x >= s.t[l + 1]) ++l;
    // _deBoor_D with m = 0.
    double* h = work;
    double* hh = work + k_ + 1;
    h[0] = 1.0;
    for (size_t jj = 1; jj <= k_; ++jj) {
      std::copy(h, h + jj, hh);
      h[0] = 0.0;
      for (size_t n = 1; n <= jj; ++n) {
        const double xb = s.t[l + n];
        const double xa = s.t[l + n - jj];
        if (xb == xa) {
          h[n] = 0.0;
          continue;
        }
        const double w = hh[n - 1] / (xb - xa);
        h[n - 1] += w * (xb - x);
        h[n] = w * (x - xa);
      }
    }
    for (size_t a = 0; a <= k_; ++a) {
      const double* row = &s.c[(l + a - k_) * splines_];
      for (size_t i = 0; i < splines_; ++i) out[i] += row[i] * work[a];
    }
  }

  std::string extrapolation_;
  size_t k_ = 0, splines_ = 0;
  bool includeBias_ = true, zerosForMissing_ = false;
  std::vector<Spline> spl_;
};

}  // namespace

std::unique_ptr<Transformer> makeSplineTransformer(const StepInput& in) {
  return std::make_unique<SplineTransformer>(in);
}

std::unique_ptr<Transformer> makePowerTransformer(const StepInput& in) {
  return std::make_unique<PowerTransformer>(in);
}

std::unique_ptr<Transformer> makeFeatureSelector(const StepInput& in) {
  return std::make_unique<FeatureSelector>(in);
}

}  // namespace learnkit

// Row-wise preprocessing and feature selection: Binarizer, Normalizer, and
// the fitted feature selectors (VarianceThreshold, SelectKBest,
// SelectFromModel, RFE and the rest), which all keep a fixed set of columns.
//
// Core file: C++17.
#include <cfloat>
#include <cmath>
#include <string>
#include <vector>

#include "JsonValue.h"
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

std::unique_ptr<Transformer> makeFeatureSelector(const StepInput& in) {
  return std::make_unique<FeatureSelector>(in);
}

}  // namespace learnkit

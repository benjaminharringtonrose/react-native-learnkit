// Imputers that fill a missing value from other rows or other columns:
// KNNImputer.
//
// Core file: C++17.

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

#include "Inference.h"
#include "JsonValue.h"
#include "Params.h"
#include "Steps.h"

#if defined(__clang__)
#pragma clang fp contract(off)
#endif

namespace learnkit {

namespace {

using namespace params;

// The columns an imputer outputs, as SimpleImputer: the columns with a
// value in training (or all, with keep_empty_features, the others 0), then
// a 0/1 column per entry of `indicator` (add_indicator=True).
struct ImputerColumns {
  std::vector<size_t> keep;
  std::vector<bool> empty;  // per input column: no value in training
  bool keepEmpty = false;
  std::vector<size_t> indicator;

  void read(const Value& json, const std::string& path, const StepInput& in, ColumnNames& names,
            std::vector<ColumnKind>& kinds) {
    keepEmpty = boolean(json, "keep_empty_features", path);
    for (size_t j = 0; j < in.width(); ++j) {
      if (keepEmpty || !empty[j]) {
        keep.push_back(j);
        names.push_back(in.names[j]);
        kinds.push_back(ColumnKind::Number);
      }
    }
    const Value& list = member(json, "indicator", path);
    if (!list.isNull()) {
      for (int64_t c : integers(json, "indicator", path, 0, 0, static_cast<int64_t>(in.width()) - 1)) {
        indicator.push_back(static_cast<size_t>(c));
        names.push_back("missingindicator_" + in.names[static_cast<size_t>(c)]);
        kinds.push_back(ColumnKind::Number);
      }
    }
    if (names.empty()) fail("'" + path + "' leaves no columns to output");
  }
};

// KNNImputer: a missing value becomes the mean of that column's values in
// the k nearest stored rows that have it, by scikit-learn's nan_euclidean
// distance: sqrt(n_features / present * sum of (x - y)^2 over the columns
// both rows have), NaN when they share none. weights "distance" weighs each
// by 1 / distance (a donor at distance 0 takes all the weight); donors at a
// NaN distance, taken only when fewer than k have one, weigh nothing. A row
// that shares no column with any donor gets the column's training mean.
//
// scikit-learn computes the distances through BLAS (|x|^2 - 2 x.y + |y|^2)
// and picks the k nearest with argpartition, summing them in the order it
// leaves; the runtime computes them exactly and sums nearest first. So
// values match within the parity tolerance, and a row with donors tied at
// the cut-off (or, weighted by distance, a donor too close for its weight
// to be known) is unsettled().
class KNNImputer : public Transformer {
 public:
  explicit KNNImputer(const StepInput& in) : Transformer(in) {
    const Value& json = in.json;
    const std::string& path = in.path;
    const size_t w = in.width();
    const Value& missing = member(json, "missing_values", path);
    missingIsNaN_ = missing.isNull();
    if (!missingIsNaN_) {
      missing_ = number(json, "missing_values", path);
      if (!std::isfinite(missing_)) fail("'" + path + "missing_values' must be null (NaN) or a finite number");
    }
    const Value& rows = member(json, "fit_X", path);
    if (!rows.isArray() || rows.size() == 0) fail("'" + path + "fit_X' must be a non-empty array of rows");
    n_ = rows.size();
    fit_ = matrix(json, "fit_X", path, n_, w);  // null (NaN) where a value was missing
    for (double v : fit_) {
      if (std::isinf(v)) fail("'" + path + "fit_X' must hold finite numbers or null");
    }
    k_ = static_cast<size_t>(
        wholeNumber(number(json, "n_neighbors", path), path + "n_neighbors", 1, static_cast<int64_t>(n_)));
    const std::string& weights = string(json, "weights", path);
    if (weights != "uniform" && weights != "distance")
      fail("'" + path + "weights' must be \"uniform\" or \"distance\"");
    distanceWeights_ = weights == "distance";
    means_ = columns(json, "means", path, w);  // null (NaN) for a column with no value

    sizes_.assign(n_, 0);
    columnScale_.assign(w, 1);
    std::vector<bool> empty(w, true);
    for (size_t i = 0; i < n_; ++i) {
      for (size_t j = 0; j < w; ++j) {
        const double v = fit_[i * w + j];
        if (std::isnan(v)) continue;
        empty[j] = false;
        sizes_[i] += v * v;
        columnScale_[j] = std::max(columnScale_[j], std::fabs(v));
      }
    }
    for (size_t j = 0; j < w; ++j) {
      if (!empty[j] && std::isnan(means_[j])) fail("'" + path + "means[" + std::to_string(j) + "]' must be a number");
    }
    columns_.empty = empty;
    columns_.read(json, path, in, outputNames_, outputKinds_);
  }

  // With a numeric missing_values, scikit-learn refuses NaN.
  bool acceptsMissing() const override { return missingIsNaN_; }
  bool exact() const override { return false; }
  bool mayBeUnsettled() const override { return true; }

  double magnitude(const double* in) const override {
    double m = 1;
    for (size_t j = 0; j < inputWidth(); ++j) {
      m = std::max(m, columnScale_[j]);
      if (std::isfinite(in[j])) m = std::max(m, std::fabs(in[j]));
    }
    return m;
  }

  void transform(const double* in, double* out) const override {
    const size_t w = inputWidth();
    std::vector<double> row(in, in + w);
    bool anyMissing = false;
    for (size_t j = 0; j < w; ++j) anyMissing = anyMissing || (!columns_.empty[j] && isMissing(in[j]));
    if (anyMissing) {
      std::vector<Donor> donors;
      distances(in, donors);
      for (size_t j = 0; j < w; ++j) {
        if (!columns_.empty[j] && isMissing(in[j])) row[j] = impute(j, donors);
      }
    }
    size_t k = 0;
    for (size_t j : columns_.keep) out[k++] = columns_.empty[j] ? 0.0 : row[j];
    for (size_t j : columns_.indicator) out[k++] = isMissing(in[j]) ? 1.0 : 0.0;
  }

  bool unsettled(const double* in) const override {
    const size_t w = inputWidth();
    bool anyMissing = false;
    for (size_t j = 0; j < w; ++j) anyMissing = anyMissing || (!columns_.empty[j] && isMissing(in[j]));
    if (!anyMissing) return false;
    std::vector<Donor> donors;
    distances(in, donors);
    double xs = 0;
    for (size_t j = 0; j < w; ++j) {
      if (!isMissing(in[j])) xs += in[j] * in[j];
    }
    const auto tied = [&](const Donor& a, const Donor& b) {
      return closeEnough(a.squared, b.squared, (xs + sizes_[a.index] + xs + sizes_[b.index]) * scaleOf(a, b));
    };
    for (size_t j = 0; j < w; ++j) {
      if (columns_.empty[j] || !isMissing(in[j])) continue;
      std::vector<Donor> pool = candidates(j, donors);
      if (pool.empty()) continue;  // the column's mean
      const size_t k = std::min(k_, pool.size());
      if (k < pool.size() && !std::isnan(pool[k].squared) && !std::isnan(pool[k - 1].squared) &&
          tied(pool[k - 1], pool[k])) {
        // Donors tied with the k-th may be taken in another order; that
        // changes nothing when they all have the same value.
        const double value = fit_[pool[k - 1].index * w + j];
        for (const Donor& d : pool) {
          if (!std::isnan(d.squared) && tied(d, pool[k - 1]) && fit_[d.index * w + j] != value) return true;
        }
      }
      if (distanceWeights_) {
        for (size_t i = 0; i < k; ++i) {
          const Donor& d = pool[i];
          if (!std::isnan(d.squared) && d.squared < 1e-5 * (xs + sizes_[d.index]) * d.factor) return true;
        }
      }
    }
    return false;
  }

 private:
  struct Donor {
    double squared;  // the squared nan_euclidean distance; NaN when no column is shared
    double factor;   // n_features / present, which scales the BLAS error too
    size_t index;
  };

  static double scaleOf(const Donor& a, const Donor& b) { return std::max(a.factor, b.factor); }

  bool isMissing(double v) const { return missingIsNaN_ ? std::isnan(v) : v == missing_; }

  // Every stored row's distance to `x`, as scikit-learn's
  // nan_euclidean_distances: the sum over shared columns, / present,
  // * n_features (squared; the square root is taken where needed).
  void distances(const double* x, std::vector<Donor>& out) const {
    const size_t w = inputWidth();
    out.resize(n_);
    for (size_t i = 0; i < n_; ++i) {
      const double* y = &fit_[i * w];
      double sum = 0;
      size_t present = 0;
      for (size_t j = 0; j < w; ++j) {
        if (isMissing(x[j]) || std::isnan(y[j])) continue;
        const double d = x[j] - y[j];
        sum += d * d;
        ++present;
      }
      const double factor = present == 0 ? 1 : static_cast<double>(w) / static_cast<double>(present);
      out[i] = {present == 0 ? NAN : sum / static_cast<double>(present) * static_cast<double>(w), factor, i};
    }
  }

  // The stored rows that have column j, nearest first (NaN distances last,
  // then by index).
  std::vector<Donor> candidates(size_t j, const std::vector<Donor>& donors) const {
    const size_t w = inputWidth();
    std::vector<Donor> pool;
    bool anyDistance = false;
    for (const Donor& d : donors) {
      if (std::isnan(fit_[d.index * w + j])) continue;
      pool.push_back(d);
      anyDistance = anyDistance || !std::isnan(d.squared);
    }
    if (!anyDistance) return {};
    std::sort(pool.begin(), pool.end(), [](const Donor& a, const Donor& b) {
      const bool an = std::isnan(a.squared), bn = std::isnan(b.squared);
      if (an != bn) return bn;
      if (!an && a.squared != b.squared) return a.squared < b.squared;
      return a.index < b.index;
    });
    return pool;
  }

  double impute(size_t j, const std::vector<Donor>& donors) const {
    const size_t w = inputWidth();
    const std::vector<Donor> pool = candidates(j, donors);
    if (pool.empty()) return means_[j];
    const size_t k = std::min(k_, pool.size());
    std::vector<double> weight(k, 1.0);
    if (distanceWeights_) {
      bool atZero = false;
      for (size_t i = 0; i < k; ++i) atZero = atZero || pool[i].squared == 0;
      for (size_t i = 0; i < k; ++i) {
        const double d = std::sqrt(pool[i].squared);
        weight[i] = atZero ? (d == 0 ? 1.0 : 0.0) : 1.0 / d;
      }
    }
    for (size_t i = 0; i < k; ++i) {
      if (std::isnan(pool[i].squared) || std::isnan(weight[i])) weight[i] = 0;
    }
    double total = 0, sum = 0;
    for (size_t i = 0; i < k; ++i) {
      total += weight[i];
      sum += fit_[pool[i].index * w + j] * weight[i];
    }
    return sum / total;
  }

  bool missingIsNaN_ = true;
  double missing_ = 0;
  size_t n_ = 0, k_ = 0;
  bool distanceWeights_ = false;
  std::vector<double> fit_;          // n_ x width, NaN where missing
  std::vector<double> means_;        // per column, the training mean
  std::vector<double> sizes_;        // per stored row, the sum of its squares
  std::vector<double> columnScale_;  // per column, its largest stored magnitude
  ImputerColumns columns_;
};

}  // namespace

std::unique_ptr<Transformer> makeKNNImputer(const StepInput& in) {
  return std::make_unique<KNNImputer>(in);
}

}  // namespace learnkit

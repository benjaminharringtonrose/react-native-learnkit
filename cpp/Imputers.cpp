// Imputers that fill a missing value from other rows or other columns:
// KNNImputer and IterativeImputer.
//
// Core file: C++17.

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

#include "Inference.h"
#include "JsonValue.h"
#include "Model.h"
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

// IterativeImputer: the initial imputation (a SimpleImputer, "initial"),
// then each fitted estimator of imputation_sequence_ in order, every round:
// where the row's "feature" (a working column: the columns with a value in
// training, all with keep_empty_features) was missing, it becomes the
// estimator's prediction from the "neighbors" columns, clipped to
// min_value and max_value (null: no bound). Then the indicator columns,
// over all the input columns. The estimators' sums (BLAS in scikit-learn)
// make it match within the parity tolerance.
//
// scikit-learn returns the initial imputation, with no estimator run, when
// every working value of a whole call is missing; the runtime does that for
// a row whose working values are all missing, so a row's answer doesn't
// depend on its batch. The two differ only for such a row in a call with
// others.
class IterativeImputer : public Transformer {
 public:
  explicit IterativeImputer(const StepInput& in) : Transformer(in) {
    const Value& json = in.json;
    const std::string& path = in.path;
    const size_t w = in.width();
    const Value& missing = member(json, "missing_values", path);
    missingIsNaN_ = missing.isNull();
    if (!missingIsNaN_) {
      missing_ = number(json, "missing_values", path);
      if (!std::isfinite(missing_)) fail("'" + path + "missing_values' must be null (NaN) or a finite number");
    }
    const Value& initial = member(json, "initial", path);
    if (!initial.isObject()) fail("'" + path + "initial' must be a SimpleImputer step object");
    StepInput init{initial, path + "initial.", in.label + ", initial imputation", in.names, in.kinds, in.strings, 0,
                   {}};
    initial_ = makeSimpleImputer(init);

    std::vector<bool> empty(w, false);
    for (int64_t c : integers(json, "empty", path, 0, 0, static_cast<int64_t>(w) - 1)) empty[c] = true;
    keepEmpty_ = boolean(json, "keep_empty_features", path);
    ColumnNames workNames;
    for (size_t j = 0; j < w; ++j) {
      if (keepEmpty_ || !empty[j]) {
        work_.push_back(j);
        imputable_.push_back(!empty[j]);
        workNames.push_back(in.names[j]);
        outputNames_.push_back(in.names[j]);
        outputKinds_.push_back(ColumnKind::Number);
      }
    }
    if (work_.empty()) fail("'" + path + "empty' leaves no columns to output");
    if (initial_->outputWidth() != work_.size()) {
      fail("'" + path + "initial' outputs " + std::to_string(initial_->outputWidth()) + " columns but the step keeps " +
           std::to_string(work_.size()));
    }
    const size_t n = work_.size();
    lower_ = optionalBounds(json, "min_value", path, n, -INFINITY);
    upper_ = optionalBounds(json, "max_value", path, n, INFINITY);

    const Value& seq = array(json, "sequence", path);
    for (size_t s = 0; s < seq.size(); ++s) {
      const std::string sp = path + "sequence[" + std::to_string(s) + "].";
      const Value& entry = seq.at(s);
      if (!entry.isObject()) fail("'" + path + "sequence[" + std::to_string(s) + "]' must be an object");
      Imputation imp;
      imp.feature = static_cast<size_t>(
          wholeNumber(number(entry, "feature", sp), sp + "feature", 0, static_cast<int64_t>(n) - 1));
      ColumnNames names;
      std::vector<ColumnKind> kinds;
      for (int64_t c : integers(entry, "neighbors", sp, 0, 0, static_cast<int64_t>(n) - 1)) {
        imp.neighbors.push_back(static_cast<size_t>(c));
        names.push_back(workNames[static_cast<size_t>(c)]);
        kinds.push_back(ColumnKind::Number);
      }
      if (imp.neighbors.empty()) fail("'" + sp + "neighbors' must not be empty");
      StepInput sub{entry, sp, in.label, names, kinds, in.strings, 0, {}};
      imp.estimator = readNestedPipeline(entry, sp, in.label + ", estimator " + std::to_string(s), sub,
                                         Task::Regression, "IterativeImputer");
      // One value a row: the imputed one.
      if (!imp.estimator->supports(Method::Predict) || imp.estimator->width(Method::Predict) != 1) {
        fail("'" + sp + "steps' must predict one value a row");
      }
      sequence_.push_back(std::move(imp));
    }

    const Value& list = member(json, "indicator", path);
    if (!list.isNull()) {
      for (int64_t c : integers(json, "indicator", path, 0, 0, static_cast<int64_t>(w) - 1)) {
        indicator_.push_back(static_cast<size_t>(c));
        outputNames_.push_back("missingindicator_" + in.names[static_cast<size_t>(c)]);
        outputKinds_.push_back(ColumnKind::Number);
      }
    }
  }

  bool acceptsMissing() const override { return missingIsNaN_; }
  bool exact() const override { return sequence_.empty(); }
  bool mayBeUnsettled() const override { return !sequence_.empty(); }

  void transform(const double* in, double* out) const override { run(in, out, nullptr, nullptr); }

  double magnitude(const double* in) const override {
    std::vector<double> out(outputWidth());
    double m = 1;
    run(in, out.data(), &m, nullptr);
    return m;
  }

  bool unsettled(const double* in) const override {
    std::vector<double> out(outputWidth());
    bool u = false;
    run(in, out.data(), nullptr, &u);
    return u;
  }

 private:
  struct Imputation {
    size_t feature = 0;
    std::vector<size_t> neighbors;
    std::unique_ptr<Estimator> estimator;
  };

  static std::vector<double> optionalBounds(const Value& json, const char* key, const std::string& path, size_t n,
                                            double none) {
    std::vector<double> v = numbersOf(member(json, key, path), path + key, n, "the step keeps columns:");
    for (double& b : v) {
      if (std::isnan(b)) b = none;
    }
    return v;
  }

  bool isMissing(double v) const { return missingIsNaN_ ? std::isnan(v) : v == missing_; }

  // The imputation of row `in` into `out`; with `scale`, the largest
  // magnitude along the way; with `unsettled`, whether an estimator's
  // answer is left to scikit-learn's rounding.
  void run(const double* in, double* out, double* scale, bool* unsettled) const {
    const size_t n = work_.size();
    initial_->check(in);
    initial_->transform(in, out);
    std::vector<bool> missing(n);
    bool anyPresent = false;
    for (size_t c = 0; c < n; ++c) {
      missing[c] = imputable_[c] && isMissing(in[work_[c]]);
      anyPresent = anyPresent || !missing[c];
    }
    if (anyPresent) {
      std::vector<double> x;
      for (const Imputation& imp : sequence_) {
        if (!missing[imp.feature]) continue;
        x.resize(imp.neighbors.size());
        for (size_t k = 0; k < x.size(); ++k) x[k] = out[imp.neighbors[k]];
        double y = 0;
        imp.estimator->check(x.data());
        imp.estimator->compute(Method::Predict, x.data(), &y);
        if (scale) *scale = std::max(*scale, imp.estimator->magnitude(x.data()));
        if (unsettled && imp.estimator->unsettled(x.data())) *unsettled = true;
        // np.clip: NaN stays NaN.
        if (y < lower_[imp.feature]) y = lower_[imp.feature];
        if (y > upper_[imp.feature]) y = upper_[imp.feature];
        out[imp.feature] = y;
      }
    }
    if (scale) {
      for (size_t c = 0; c < n; ++c) {
        if (std::isfinite(out[c])) *scale = std::max(*scale, std::fabs(out[c]));
      }
    }
    size_t k = n;
    for (size_t j : indicator_) out[k++] = isMissing(in[j]) ? 1.0 : 0.0;
  }

  bool missingIsNaN_ = true;
  double missing_ = 0;
  bool keepEmpty_ = false;
  std::unique_ptr<Transformer> initial_;
  std::vector<size_t> work_;     // the input column of each working column
  std::vector<bool> imputable_;  // per working column: not empty in training
  std::vector<double> lower_, upper_;
  std::vector<Imputation> sequence_;
  std::vector<size_t> indicator_;
};

}  // namespace

std::unique_ptr<Transformer> makeKNNImputer(const StepInput& in) {
  return std::make_unique<KNNImputer>(in);
}

std::unique_ptr<Transformer> makeIterativeImputer(const StepInput& in) {
  return std::make_unique<IterativeImputer>(in);
}

}  // namespace learnkit

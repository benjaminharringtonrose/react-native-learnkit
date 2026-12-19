// Nearest neighbours: KNeighborsClassifier, KNeighborsRegressor,
// RadiusNeighborsClassifier, RadiusNeighborsRegressor,
// LocalOutlierFactor(novelty=True) and NearestNeighbors. The k-neighbours
// models also give kneighbors: the k nearest stored points' distances and
// indices; the radius models and NearestNeighbors give radius_neighbors:
// every stored point within the radius, nearest first.
//
// Brute force over the stored training points, whatever algorithm sklearn
// used to find them (its trees give the same neighbours). Distances are
// computed directly, term by term in column order: for most metrics that is
// what sklearn computes, and for the Euclidean and cosine distances, which
// sklearn's brute force takes through BLAS (|x|^2 - 2 x.y + |y|^2), it is the
// exact value sklearn approximates. Where that approximation can change the
// answer (two neighbours at the same distance, a point on the radius, a
// neighbour too close for its weight 1/d to be known), unsettled() says so,
// and selfTest() doesn't compare that row (docs/model-format.md, "Parity").
//
// Core file: C++17.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "Inference.h"
#include "JsonValue.h"
#include "Metrics.h"
#include "Model.h"
#include "Params.h"
#include "Steps.h"

#if defined(__clang__)
#pragma clang fp contract(off)
#endif

namespace learnkit {

namespace {

using namespace params;

// SEuclidean, Mahalanobis and Haversine (0.22) as scikit-learn's
// DistanceMetric computes them (its ball tree and brute force).
// From 0.22 also: Bray-Curtis, Canberra, Hamming and the boolean metrics
// (Ratio, Metrics.h), squared Euclidean, nan_euclidean and correlation
// (scikit-learn's brute force: the first two through BLAS, correlation
// through scipy), Minkowski with weights or p below 1, and precomputed
// distances (the row is its distance to each stored point).
enum class Metric {
  Euclidean,
  Manhattan,
  Chebyshev,
  Minkowski,
  Cosine,
  SEuclidean,
  Mahalanobis,
  Haversine,
  SqEuclidean,
  NanEuclidean,
  Correlation,
  Ratio,
  Precomputed,
};

// The stored points may be very many; one row's distances to them are kept
// per thread rather than allocated on every call.
struct Hit {
  double reduced;  // the metric's reduced distance (Euclidean: squared)
  size_t index;
};
thread_local std::vector<Hit> tlHits;

bool before(const Hit& a, const Hit& b) {
  return a.reduced < b.reduced || (a.reduced == b.reduced && a.index < b.index);
}

class Neighbors : public Estimator {
 public:
  Neighbors(const StepInput& in, bool radius, bool weighted = true) : Estimator(in), radius_(radius) {
    const size_t w = in.width();
    const std::string& metric = string(in.json, "metric", in.path);
    if (metric == "precomputed") {
      // No points: a row holds its distance to each training point.
      metric_ = Metric::Precomputed;
      if (w == 0) fail(in.label + " with precomputed distances needs a column per training point");
      n_ = w;
    } else {
      const Value& points = member(in.json, "points", in.path);
      if (!points.isArray() || points.size() == 0) fail("'" + in.path + "points' must be a non-empty array of rows");
      n_ = points.size();
      points_ = matrix(in.json, "points", in.path, n_, w);
      for (double v : points_) {
        // nan_euclidean's points may have missing values (null).
        if (!std::isfinite(v) && !(metric == "nan_euclidean" && std::isnan(v))) {
          fail("'" + in.path + "points' must hold finite numbers");
        }
      }
    }

    if (metric_ == Metric::Precomputed) {
    } else if (metric == "euclidean") {
      metric_ = Metric::Euclidean;
    } else if (metric == "manhattan") {
      metric_ = Metric::Manhattan;
    } else if (metric == "chebyshev") {
      metric_ = Metric::Chebyshev;
    } else if (metric == "minkowski") {
      // p below 1 from 0.22 (scikit-learn's brute force takes it), and
      // optional "w", a weight per column.
      metric_ = Metric::Minkowski;
      p_ = number(in.json, "p", in.path);
      if (!(p_ > 0 && std::isfinite(p_))) fail("'" + in.path + "p' must be a finite number above 0");
      if (const Value* wv = in.json.find("w"); wv && !wv->isNull()) {
        w_ = columns(in.json, "w", in.path, w);
        for (double v : w_) {
          if (!(v >= 0) || !std::isfinite(v)) fail("'" + in.path + "w' must hold finite numbers of at least 0");
        }
      }
    } else if (metric == "sqeuclidean") {
      metric_ = Metric::SqEuclidean;
    } else if (metric == "nan_euclidean") {
      metric_ = Metric::NanEuclidean;
    } else if (metric == "correlation") {
      metric_ = Metric::Correlation;
    } else if (metrics::ratioOf(metric) != metrics::Ratio::None) {
      metric_ = Metric::Ratio;
      ratio_ = metrics::ratioOf(metric);
    } else if (metric == "cosine") {
      metric_ = Metric::Cosine;
    } else if (metric == "seuclidean") {
      // "V": each column's variance; sum((x - y)^2 / V).
      metric_ = Metric::SEuclidean;
      v_ = columns(in.json, "V", in.path, w);
      for (double v : v_) {
        if (!(v > 0) || !std::isfinite(v)) fail("'" + in.path + "V' must hold positive finite numbers");
      }
    } else if (metric == "mahalanobis") {
      // "VI": the inverse covariance, a row per column; (x - y)' VI (x - y).
      metric_ = Metric::Mahalanobis;
      vi_ = matrix(in.json, "VI", in.path, w, w);
      for (double v : vi_) {
        if (!std::isfinite(v)) fail("'" + in.path + "VI' must hold finite numbers");
      }
    } else if (metric == "haversine") {
      // Two columns: latitude and longitude, in radians.
      metric_ = Metric::Haversine;
      if (w != 2) fail("'" + in.path + "metric' haversine needs 2 columns (latitude, longitude), not " +
                       std::to_string(w));
    } else {
      fail("'" + in.path + "metric' must be 'euclidean', 'manhattan', 'chebyshev', 'minkowski', 'cosine', " +
           "'seuclidean', 'mahalanobis', 'haversine', 'sqeuclidean', 'nan_euclidean', 'correlation', " +
           "'braycurtis', 'canberra', 'hamming', 'jaccard', 'dice', 'rogerstanimoto', 'russellrao', " +
           "'sokalmichener', 'sokalsneath', 'yule' or 'precomputed' (got '" + metric + "')");
    }

    if (weighted) {
      const std::string& weights = string(in.json, "weights", in.path);
      if (weights == "distance") {
        distanceWeights_ = true;
      } else if (weights != "uniform") {
        fail("'" + in.path + "weights' must be 'uniform' or 'distance' (got '" + weights + "')");
      }
    }

    if (radius_) {
      radiusValue_ = number(in.json, "radius", in.path);
      if (!(radiusValue_ >= 0 && std::isfinite(radiusValue_))) {
        fail("'" + in.path + "radius' must be a finite number of at least 0");
      }
      reducedRadius_ = toReduced(radiusValue_);
      setQueryRadius(radiusValue_);
    } else {
      k_ = static_cast<size_t>(
          wholeNumber(number(in.json, "n_neighbors", in.path), in.path + "n_neighbors", 1, static_cast<int64_t>(n_)));
    }

    // Per point: its norm (cosine; correlation: its centred norm, and its
    // mean) and the size of its terms, for tolerances.
    norms_.resize(n_);
    sizes_.resize(n_, 1.0);
    if (metric_ == Metric::Correlation) means_.resize(n_);
    for (size_t i = 0; metric_ != Metric::Precomputed && i < n_; ++i) {
      const double* y = &points_[i * w];
      if (metric_ == Metric::Correlation) {
        means_[i] = meanOf(y);
        norms_[i] = centredNorm(y, means_[i]);
      } else {
        norms_[i] = euclideanNorm(y);
      }
      sizes_[i] = size(y);
    }
  }

  // nan_euclidean skips missing values, as scikit-learn does with it.
  bool acceptsMissing() const override { return metric_ == Metric::NanEuclidean; }

  bool supports(Method m) const final {
    return (m == Method::KNeighbors && !radius_) || (m == Method::RadiusNeighbors && hasQueryRadius_) || ownSupports(m);
  }
  size_t width(Method m) const final {
    if (m == Method::KNeighbors) return 2 * k_;
    if (m == Method::RadiusNeighbors) return 1 + 2 * n_;
    return ownWidth(m);
  }
  void compute(Method m, const double* x, double* out) const final {
    if (m == Method::RadiusNeighbors) return radiusNeighbors(x, out);
    if (m != Method::KNeighbors) return ownCompute(m, x, out);
    // The k nearest, nearest first; points at the same distance by index.
    const std::vector<Hit>& hits = neighbours(x);
    for (size_t j = 0; j < k_; ++j) {
      out[j] = distanceOf(hits[j].reduced);
      out[k_ + j] = static_cast<double>(hits[j].index);
    }
  }

  // kneighbors: scikit-learn's distances through BLAS (Euclidean and cosine
  // with algorithm="brute") are off by up to a few DBL_EPSILON times the
  // size of their terms, and points at the same distance may come in
  // another order (or, at the k-th place, be other points). An index
  // scikit-learn gives in place of ours is the same answer when that point
  // is as near as ours; a distance, when the two agree as the metric allows.
  // radius_neighbors likewise. Its counts may differ by points on the
  // radius, which scikit-learn's distances may put on either side: when
  // they do only by such points, scikit-learn's list is taken, with this
  // runtime's distances to its points.
  void alignOutput(Method m, const double* x, const double* expected, double* actual) const override {
    if (m == Method::KNeighbors) return alignNeighbours(x, k_, expected, actual);
    if (m != Method::RadiusNeighbors) return;
    if (expected[0] != actual[0] && !(expected[0] >= 0 && expected[0] <= static_cast<double>(n_))) return;
    if (expected[0] != actual[0]) {
      const auto ce = static_cast<size_t>(expected[0]), ca = static_cast<size_t>(actual[0]);
      std::vector<char> inExpected(n_, 0), inActual(n_, 0);
      for (size_t j = 0; j < ce; ++j) {
        const double e = expected[1 + ce + j];
        if (!(e >= 0 && e < static_cast<double>(n_) && e == std::floor(e))) return;
        inExpected[static_cast<size_t>(e)] = 1;
      }
      for (size_t j = 0; j < ca; ++j) inActual[static_cast<size_t>(actual[1 + ca + j])] = 1;
      const double xs = size(x);
      const double xNorm = metric_ == Metric::Cosine ? euclideanNorm(x) : 0;
      for (size_t i = 0; i < n_; ++i) {
        if (inExpected[i] == inActual[i]) continue;
        if (!closeEnough(reducedDistance(x, xNorm, i), reducedQueryRadius_, xs + sizes_[i])) return;
      }
      actual[0] = expected[0];
      for (size_t j = 0; j < ce; ++j) {
        const auto i = static_cast<size_t>(expected[1 + ce + j]);
        actual[1 + j] = distanceOf(reducedDistance(x, xNorm, i));
        actual[1 + ce + j] = static_cast<double>(i);
      }
      std::fill(actual + 1 + 2 * ce, actual + 1 + 2 * n_, 0.0);
    }
    alignNeighbours(x, static_cast<size_t>(actual[0]), expected + 1, actual + 1);
  }

  // A row is unsettled when sklearn's own distances may not be accurate
  // enough to settle it: the k-th and (k+1)-th nearest points tied within
  // the tolerance, a point on the radius, or (with weights="distance", for
  // the distances sklearn takes through BLAS) a neighbour so close that the
  // error in its distance shows in its weight.
  bool unsettled(const double* x) const override {
    std::vector<Hit>& hits = tlHits;
    allDistances(x, hits);
    const double xs = size(x);
    const auto tied = [&](double a, double b, size_t i) { return closeEnough(a, b, xs + sizes_[i]); };
    if (radius_) {
      for (const Hit& h : hits) {
        if (tied(h.reduced, reducedRadius_, h.index)) return true;
      }
    } else if (k_ < n_) {
      std::partial_sort(hits.begin(), hits.begin() + static_cast<std::ptrdiff_t>(k_ + 1), hits.end(), before);
      if (tied(hits[k_ - 1].reduced, hits[k_].reduced, hits[k_].index)) {
        // Points tied with the k-th may be taken in another order; that
        // changes nothing when they all give the same answer.
        std::sort(hits.begin(), hits.end(), before);
        const double cut = hits[k_ - 1].reduced;
        const Hit* first = nullptr;
        for (const Hit& h : hits) {
          if (!tied(h.reduced, cut, h.index) && !tied(cut, h.reduced, h.index)) continue;
          if (!first) {
            first = &h;
          } else if (!sameAnswer(first->index, h.index)) {
            return true;
          }
        }
      }
      hits.resize(k_);
    }
    // A neighbour with no distance (nan_euclidean, correlation): NaN in
    // scikit-learn, whose order and weight this runtime can't repeat.
    for (const Hit& h : hits) {
      if (h.reduced == kNoDistance && !radius_) return true;
    }
    if (distanceWeights_ && (blasSquared() || cosineLike())) {
      for (const Hit& h : hits) {
        if (radius_ && h.reduced > reducedRadius_) continue;
        const double floor = blasSquared() ? 1e-5 * (xs + sizes_[h.index]) : 1e-5;
        if (h.reduced < floor) return true;
      }
    }
    return false;
  }

  // Squared distances scikit-learn takes through BLAS (|x|^2 - 2 x.y +
  // |y|^2), off by a few DBL_EPSILON times the size of their terms.
  bool blasSquared() const {
    return metric_ == Metric::Euclidean || metric_ == Metric::SqEuclidean || metric_ == Metric::NanEuclidean;
  }
  // Distances of 1 - a normalised dot product: off by DBL_EPSILON per column.
  bool cosineLike() const { return metric_ == Metric::Cosine || metric_ == Metric::Correlation; }

 protected:
  // The radius radius_neighbors uses (the model's own, or NearestNeighbors').
  void setQueryRadius(double radius) {
    hasQueryRadius_ = true;
    reducedQueryRadius_ = toReduced(radius);
  }

  // The model's own methods, beside kneighbors.
  virtual bool ownSupports(Method m) const { return m == Method::Predict; }
  virtual size_t ownWidth(Method) const { return 1; }
  virtual void ownCompute(Method m, const double* x, double* out) const = 0;

  // Whether stored points i and j vote for the same class or hold the same
  // target.
  virtual bool sameAnswer(size_t i, size_t j) const = 0;

  // Whether distances a and b, from a row whose terms have size xs to a
  // point whose terms have size ys, differ only as scikit-learn's arithmetic
  // can: the squared Euclidean distance by 16 DBL_EPSILON (xs + ys), the
  // cosine distance by 16 DBL_EPSILON per column, or within the tolerance.
  bool sameDistance(double a, double b, double xs, double ys) const {
    if (closeEnough(a, b, 1)) return true;
    constexpr double eps = std::numeric_limits<double>::epsilon();
    if (metric_ == Metric::Euclidean || metric_ == Metric::NanEuclidean) {
      return std::fabs(a * a - b * b) <= 16 * eps * (xs + ys);
    }
    if (metric_ == Metric::SqEuclidean) return std::fabs(a - b) <= 16 * eps * (xs + ys);
    if (cosineLike()) return std::fabs(a - b) <= 16 * eps * static_cast<double>(inputWidth());
    return false;
  }

  // Aligns n neighbours laid out as n distances, then n indices (see
  // alignOutput()).
  void alignNeighbours(const double* x, size_t n, const double* expected, double* actual) const {
    const double xs = size(x);
    const double xNorm = metric_ == Metric::Cosine ? euclideanNorm(x) : 0;
    for (size_t j = 0; j < n; ++j) {
      const double e = expected[n + j];
      if (e != actual[n + j] && e >= 0 && e < static_cast<double>(n_) && e == std::floor(e)) {
        const auto i = static_cast<size_t>(e);
        if (sameDistance(distanceOf(reducedDistance(x, xNorm, i)), actual[j], xs, sizes_[i])) actual[n + j] = e;
      }
      const auto i = static_cast<size_t>(actual[n + j]);
      if (sameDistance(expected[j], actual[j], xs, sizes_[i])) actual[j] = expected[j];
    }
  }

  // radius_neighbors: [count, the distances nearest first (ties by index),
  // their indices], then zeros to the width, as scikit-learn's
  // radius_neighbors(X, sort_results=True).
  void radiusNeighbors(const double* x, double* out) const {
    std::vector<Hit>& hits = tlHits;
    allDistances(x, hits);
    size_t kept = 0;
    for (const Hit& h : hits) {
      if (h.reduced <= reducedQueryRadius_) hits[kept++] = h;
    }
    hits.resize(kept);
    std::sort(hits.begin(), hits.end(), before);
    out[0] = static_cast<double>(kept);
    for (size_t j = 0; j < kept; ++j) {
      out[1 + j] = distanceOf(hits[j].reduced);
      out[1 + kept + j] = static_cast<double>(hits[j].index);
    }
    std::fill(out + 1 + 2 * kept, out + 1 + 2 * n_, 0.0);
  }

  // The neighbours of x: the k nearest, nearest first (ties by index), or
  // every point within the radius, in index order, as sklearn lists them.
  const std::vector<Hit>& neighbours(const double* x) const {
    std::vector<Hit>& hits = tlHits;
    allDistances(x, hits);
    if (radius_) {
      size_t kept = 0;
      for (const Hit& h : hits) {
        if (h.reduced <= reducedRadius_) hits[kept++] = h;
      }
      hits.resize(kept);
    } else {
      std::partial_sort(hits.begin(), hits.begin() + static_cast<std::ptrdiff_t>(k_), hits.end(), before);
      hits.resize(k_);
    }
    return hits;
  }

  // sklearn's _get_weights: 1 / d, or, when any neighbour is at distance 0,
  // 1 for those and 0 for the rest. Empty for uniform weights.
  void weightsOf(const std::vector<Hit>& hits, std::vector<double>& w) const {
    w.clear();
    if (!distanceWeights_) return;
    bool zero = false;
    for (const Hit& h : hits) zero = zero || distanceOf(h.reduced) == 0;
    for (const Hit& h : hits) {
      const double d = distanceOf(h.reduced);
      w.push_back(zero ? (d == 0 ? 1.0 : 0.0) : 1.0 / d);
    }
  }

  bool radius_;
  size_t n_ = 0;
  size_t k_ = 0;
  bool distanceWeights_ = false;
  double radiusValue_ = 0;
  bool hasQueryRadius_ = false;
  double reducedQueryRadius_ = 0;

 protected:  // and to LocalOutlierFactor
  double euclideanNorm(const double* y) const {
    double s = 0;
    for (size_t j = 0; j < inputWidth(); ++j) s += y[j] * y[j];
    return std::sqrt(s);
  }

  // A row's mean (numpy's), and its norm about it: correlation's.
  double meanOf(const double* y) const { return numpySum(y, inputWidth()) / static_cast<double>(inputWidth()); }
  double centredNorm(const double* y, double mean) const {
    double s = 0;
    for (size_t j = 0; j < inputWidth(); ++j) s += (y[j] - mean) * (y[j] - mean);
    return std::sqrt(s);
  }

  // The size of a row's terms in the reduced distance, for tolerances.
  double size(const double* y) const {
    const size_t w = inputWidth();
    if (metric_ == Metric::Precomputed || metric_ == Metric::Ratio || metric_ == Metric::Correlation) return 1;
    double s = 0;
    for (size_t j = 0; j < w; ++j) {
      const double a = std::fabs(y[j]);
      switch (metric_) {
        case Metric::Euclidean:
        case Metric::SqEuclidean:
          s += a * a;
          break;
        case Metric::NanEuclidean:
          if (!std::isnan(a)) s += a * a;
          break;
        case Metric::Manhattan:
          s += a;
          break;
        case Metric::Chebyshev:
          s = std::max(s, a);
          break;
        case Metric::Minkowski:
          s += w_.empty() ? std::pow(a, p_) : w_[j] * std::pow(a, p_);
          break;
        case Metric::Cosine:
        case Metric::Haversine:
        case Metric::Correlation:
        case Metric::Ratio:
        case Metric::Precomputed:
          s = 1;
          break;
        case Metric::SEuclidean:
          s += a * a / v_[j];
          break;
        case Metric::Mahalanobis:
          for (size_t i = 0; i < w; ++i) s += a * std::fabs(vi_[j * w + i]) * std::fabs(y[i]);
          break;
      }
    }
    return s;
  }

  // The reduced distance: squared (Euclidean, nan_euclidean, seuclidean,
  // mahalanobis), to the power p (Minkowski), haversine's, or the distance.
  bool squared() const {
    return metric_ == Metric::Euclidean || metric_ == Metric::SEuclidean || metric_ == Metric::Mahalanobis ||
           metric_ == Metric::NanEuclidean;
  }

  double toReduced(double d) const {
    if (squared()) return d * d;
    if (metric_ == Metric::Minkowski) return std::pow(d, p_);
    if (metric_ == Metric::Haversine) {
      const double t = std::sin(0.5 * d);
      return t * t;
    }
    return d;
  }

  double distanceOf(double reduced) const {
    if (squared()) return std::sqrt(reduced);
    if (metric_ == Metric::Minkowski) return std::pow(reduced, 1.0 / p_);
    if (metric_ == Metric::Haversine) return 2 * std::asin(std::sqrt(reduced));
    return reduced;
  }

  double reducedDistance(const double* x, double xNorm, size_t i) const {
    const size_t w = inputWidth();
    if (metric_ == Metric::Precomputed) {
      if (x[i] < 0) {
        throw ValueError("'" + inputNames()[i] + "' is negative, and " + label() +
                         " reads precomputed distances (as in scikit-learn)");
      }
      return x[i];
    }
    const double* y = &points_[i * w];
    double s = 0;
    switch (metric_) {
      case Metric::Euclidean:
        for (size_t j = 0; j < w; ++j) {
          const double d = x[j] - y[j];
          s += d * d;
        }
        return s;
      case Metric::Manhattan:
        for (size_t j = 0; j < w; ++j) s += std::fabs(x[j] - y[j]);
        return s;
      case Metric::Chebyshev:
        for (size_t j = 0; j < w; ++j) s = std::max(s, std::fabs(x[j] - y[j]));
        return s;
      case Metric::Minkowski:
        return metrics::minkowskiReduced(x, y, w, p_, w_.empty() ? nullptr : w_.data());
      case Metric::SqEuclidean:
        for (size_t j = 0; j < w; ++j) {
          const double d = x[j] - y[j];
          s += d * d;
        }
        return s;
      case Metric::NanEuclidean: {
        // Over the columns both have, scaled to every column: s / count * n
        // (nan_euclidean_distances). With none in common scikit-learn's
        // distance is NaN; it sorts last here (infinity), and unsettled()
        // leaves such a row out.
        double count = 0;
        for (size_t j = 0; j < w; ++j) {
          if (std::isnan(x[j]) || std::isnan(y[j])) continue;
          const double d = x[j] - y[j];
          s += d * d;
          count += 1;
        }
        return count == 0 ? kNoDistance : s / count * static_cast<double>(w);
      }
      case Metric::Correlation: {
        // 1 - (x - mean x) . (y - mean y) / (|x - mean x| |y - mean y|),
        // clipped to [0, 2], as scipy's; a constant row has none (NaN).
        const double mx = meanOf(x);
        const double nx = centredNorm(x, mx);
        if (nx == 0 || norms_[i] == 0) return kNoDistance;
        for (size_t j = 0; j < w; ++j) s += (x[j] - mx) * (y[j] - means_[i]);
        return std::min(2.0, std::max(0.0, 1 - s / (nx * norms_[i])));
      }
      case Metric::Ratio:
        return metrics::ratioDistance(ratio_, x, y, w);
      case Metric::Precomputed:
        break;  // above
      case Metric::Cosine: {
        // 1 - (x / |x|) . (y / |y|), clipped to [0, 2]; a zero vector stays
        // zero (sklearn's normalize), so its distance to anything is 1.
        const double nx = xNorm == 0 ? 1 : xNorm;
        const double ny = norms_[i] == 0 ? 1 : norms_[i];
        for (size_t j = 0; j < w; ++j) s += (x[j] / nx) * (y[j] / ny);
        return std::min(2.0, std::max(0.0, 1 - s));
      }
      case Metric::SEuclidean:
        for (size_t j = 0; j < w; ++j) {
          const double d = x[j] - y[j];
          s += (d * d / v_[j]);
        }
        return s;
      case Metric::Mahalanobis: {
        // buffer = x - y; d += (sum_j VI[i, j] buffer[j]) * buffer[i].
        for (size_t i = 0; i < w; ++i) {
          double t = 0;
          for (size_t j = 0; j < w; ++j) t += vi_[i * w + j] * (x[j] - y[j]);
          s += t * (x[i] - y[i]);
        }
        return s;
      }
      case Metric::Haversine: {
        const double s0 = std::sin(0.5 * (x[0] - y[0]));
        const double s1 = std::sin(0.5 * (x[1] - y[1]));
        return (s0 * s0 + std::cos(x[0]) * std::cos(y[0]) * s1 * s1);
      }
    }
    return s;
  }

  void allDistances(const double* x, std::vector<Hit>& hits) const {
    const double xNorm = metric_ == Metric::Cosine ? euclideanNorm(x) : 0;
    hits.resize(n_);
    if (metric_ == Metric::Euclidean) {
      // The default metric, in a loop of its own: reducedDistance() serves
      // every metric and is too large to inline here, which cost 7% a row.
      // The same sums in the same order, so the same bits.
      const size_t w = inputWidth();
      const double* y = points_.data();
      for (size_t i = 0; i < n_; ++i, y += w) {
        double s = 0;
        for (size_t j = 0; j < w; ++j) {
          const double d = x[j] - y[j];
          s += d * d;
        }
        hits[i] = {s, i};
      }
      return;
    }
    for (size_t i = 0; i < n_; ++i) hits[i] = {reducedDistance(x, xNorm, i), i};
  }

  std::vector<double> points_, norms_, sizes_;
  std::vector<double> v_, vi_;  // seuclidean's variances, mahalanobis's inverse covariance
  std::vector<double> w_;       // Minkowski's weights (empty: none)
  std::vector<double> means_;   // correlation: each point's mean
  metrics::Ratio ratio_ = metrics::Ratio::None;
  Metric metric_ = Metric::Euclidean;
  // nan_euclidean with no column in common, correlation with a constant row.
  static constexpr double kNoDistance = std::numeric_limits<double>::infinity();
  double p_ = 2;
  double reducedRadius_ = 0;
};

class NeighborsClassifier : public Neighbors {
 public:
  NeighborsClassifier(const StepInput& in, bool radius) : Neighbors(in, radius), numClasses_(in.numClasses) {
    const std::vector<int64_t> labels =
        integers(in.json, "labels", in.path, n_, 0, static_cast<int64_t>(numClasses_) - 1);
    labels_.assign(labels.begin(), labels.end());
    if (radius) {
      const Value& o = member(in.json, "outlier_class", in.path);
      if (!o.isNull()) {
        outlierClass_ =
            static_cast<int64_t>(wholeNumber(number(in.json, "outlier_class", in.path), in.path + "outlier_class", 0,
                                             static_cast<int64_t>(numClasses_) - 1));
      }
      // "outlier_zeros" (0.22): an outlier_label that isn't one of the classes
      // an ensemble reads this model's predict_proba for: a row of zeros, as
      // scikit-learn gives it. predict has no class to give such a row.
      if (const Value* z = in.json.find("outlier_zeros"); z && !z->isNull()) {
        if (z->type() != Value::Type::Bool) fail("'" + in.path + "outlier_zeros' must be true or false");
        outlierZeros_ = z->number() != 0;
        if (outlierZeros_ && outlierClass_ >= 0) {
          fail("'" + in.path + "outlier_zeros' is only for a null 'outlier_class'");
        }
      }
      // "outlier_value" (0.22): what predict gives such a row, as a number
      // (a stacking member's outlier_label, which the final estimator reads).
      if (const Value* v = in.json.find("outlier_value"); v && !v->isNull()) {
        if (!outlierZeros_) fail("'" + in.path + "outlier_value' needs 'outlier_zeros'");
        outlierValue_ = number(in.json, "outlier_value", in.path);
        if (!std::isfinite(outlierValue_)) fail("'" + in.path + "outlier_value' must be a finite number");
        hasOutlierValue_ = true;
      }
    }
  }

  bool isClassifier() const override { return true; }
  double magnitude(const double*) const override { return 1; }

 protected:
  bool ownSupports(Method m) const override { return m == Method::Predict || m == Method::PredictProba; }
  size_t ownWidth(Method m) const override { return m == Method::PredictProba ? numClasses_ : 1; }
  void ownCompute(Method m, const double* x, double* out) const override {
    std::vector<double> votes(numClasses_);
    const bool none = vote(x, votes.data());
    if (m == Method::Predict) {
      // The class with the most votes, the first on a tie (sklearn's mode,
      // weighted_mode and argmax all pick the smallest class index).
      size_t best = 0;
      for (size_t c = 1; c < numClasses_; ++c) {
        if (votes[c] > votes[best]) best = c;
      }
      if (none && hasOutlierValue_) {
        out[0] = outlierValue_;
        return;
      }
      if (none && outlierZeros_) {
        throw ValueError("no training point lies within radius " + formatDouble(radiusValue_) + " of this row, and " +
                         label() + "'s outlier_label isn't one of the classes it predicts here");
      }
      out[0] = static_cast<double>(none ? static_cast<size_t>(outlierClass_) : best);
      return;
    }
    normalize(votes.data(), out);
  }

  bool sameAnswer(size_t i, size_t j) const override { return labels_[i] == labels_[j]; }

 public:
  bool predictScores(const double* x, std::vector<double>& out) const override {
    std::vector<double> votes(numClasses_);
    vote(x, votes.data());
    out.resize(numClasses_);
    normalize(votes.data(), out.data());
    return true;
  }

 private:
  // Adds each neighbour's weight to its class, nearest first. Returns true
  // for a radius row with no neighbours, whose votes are then the outlier
  // class's.
  bool vote(const double* x, double* votes) const {
    const std::vector<Hit>& hits = neighbours(x);
    if (hits.empty()) {
      if (outlierZeros_) return true;  // every vote 0
      if (outlierClass_ < 0) {
        throw ValueError("no training point lies within radius " + formatDouble(radiusValue_) + " of this row, and " +
                         label() + " has no outlier_label to give it (as in scikit-learn)");
      }
      votes[outlierClass_] = 1;
      return true;
    }
    std::vector<double> w;
    weightsOf(hits, w);
    for (size_t i = 0; i < hits.size(); ++i) votes[labels_[hits[i].index]] += w.empty() ? 1.0 : w[i];
    return false;
  }

  // votes / their sum (numpy's sum over the classes).
  void normalize(const double* votes, double* out) const {
    double total = numpySum(votes, numClasses_);
    if (total == 0) total = 1;
    for (size_t c = 0; c < numClasses_; ++c) out[c] = votes[c] / total;
  }

  size_t numClasses_;
  std::vector<size_t> labels_;
  int64_t outlierClass_ = -1;
  bool outlierZeros_ = false;  // "outlier_zeros"
  bool hasOutlierValue_ = false;
  double outlierValue_ = 0;  // "outlier_value"
};

class NeighborsRegressor : public Neighbors {
 public:
  NeighborsRegressor(const StepInput& in, bool radius) : Neighbors(in, radius) {
    targets_ = numbers(in.json, "targets", in.path, n_);
    for (double v : targets_) {
      if (!std::isfinite(v)) fail("'" + in.path + "targets' must hold finite numbers");
    }
  }

  bool isClassifier() const override { return false; }

  // The largest target among the neighbours: the mean is a sum of them.
  double magnitude(const double* x) const override {
    double best = 0;
    for (const Hit& h : neighbours(x)) best = std::max(best, std::fabs(targets_[h.index]));
    return best;
  }

 protected:
  // The mean of the neighbours' targets (numpy's mean), or their average
  // weighted by 1 / distance. NaN for a radius row with no neighbours.
  void ownCompute(Method, const double* x, double* out) const override {
    const std::vector<Hit>& hits = neighbours(x);
    if (hits.empty()) {
      out[0] = std::numeric_limits<double>::quiet_NaN();
      return;
    }
    std::vector<double> y(hits.size());
    for (size_t i = 0; i < hits.size(); ++i) y[i] = targets_[hits[i].index];
    std::vector<double> w;
    weightsOf(hits, w);
    if (w.empty()) {
      out[0] = numpySum(y.data(), y.size()) / static_cast<double>(y.size());
      return;
    }
    double num = 0;
    for (size_t i = 0; i < y.size(); ++i) num += y[i] * w[i];
    out[0] = num / numpySum(w.data(), w.size());
  }

  bool sameAnswer(size_t i, size_t j) const override { return targets_[i] == targets_[j]; }

 private:
  std::vector<double> targets_;
};

// LocalOutlierFactor with novelty=True, as sklearn's score_samples: over the
// k nearest points, reach_i = max(d_i, k_distance[i]); the row's lrd is
// 1 / (mean(reach) + 1e-10), and its score is -mean(lrd[i] / lrd_row).
// decision_function is score - offset; predict is -1 below 0, else 1.
class LocalOutlierFactor : public Neighbors {
 public:
  explicit LocalOutlierFactor(const StepInput& in) : Neighbors(in, false, false) {
    kDistance_ = numbers(in.json, "k_distance", in.path, n_);
    lrd_ = numbers(in.json, "lrd", in.path, n_);
    for (size_t i = 0; i < n_; ++i) {
      if (!std::isfinite(kDistance_[i]) || kDistance_[i] < 0) {
        fail("'" + in.path + "k_distance' must hold finite numbers of at least 0");
      }
      if (!std::isfinite(lrd_[i]) || lrd_[i] < 0) fail("'" + in.path + "lrd' must hold finite numbers of at least 0");
    }
    offset_ = number(in.json, "offset", in.path);
    if (!std::isfinite(offset_)) fail("'" + in.path + "offset' must be a finite number");
  }

  bool isClassifier() const override { return false; }

  // sklearn's distances differ from the exact ones by about DBL_EPSILON
  // times the size of their terms (Euclidean: squared, so relative to d^2;
  // cosine: relative to d), and the score moves with them in proportion.
  double magnitude(const double* x) const override {
    double spread = 1;
    const double score = scoreOf(x, &spread);
    return std::fabs(score) * spread + std::fabs(offset_);
  }

 protected:
  bool ownSupports(Method m) const override {
    return m == Method::Predict || m == Method::DecisionFunction || m == Method::ScoreSamples;
  }

  void ownCompute(Method m, const double* x, double* out) const override {
    const double score = scoreOf(x, nullptr);
    const double decision = score - offset_;
    if (m == Method::ScoreSamples) {
      out[0] = score;
    } else if (m == Method::DecisionFunction) {
      out[0] = decision;
    } else {
      out[0] = decision < 0 ? -1 : 1;
    }
  }

  bool sameAnswer(size_t i, size_t j) const override { return lrd_[i] == lrd_[j] && kDistance_[i] == kDistance_[j]; }

 private:
  double scoreOf(const double* x, double* spread) const {
    const std::vector<Hit>& hits = neighbours(x);
    const double xs = spread ? size(x) : 0;
    std::vector<double> reach(hits.size());
    for (size_t i = 0; i < hits.size(); ++i) {
      const size_t j = hits[i].index;
      const double d = distanceOf(hits[i].reduced);
      reach[i] = std::max(d, kDistance_[j]);
      if (spread && d >= kDistance_[j] && d > 0) {
        if (metric_ == Metric::Euclidean || metric_ == Metric::NanEuclidean) {
          *spread = std::max(*spread, (xs + sizes_[j]) / (d * d));
        }
        if (metric_ == Metric::SqEuclidean) *spread = std::max(*spread, (xs + sizes_[j]) / d);
        if (cosineLike()) *spread = std::max(*spread, 1 / d);
      }
    }
    const double k = static_cast<double>(hits.size());
    const double lrd = 1.0 / (numpySum(reach.data(), reach.size()) / k + 1e-10);
    std::vector<double> ratios(hits.size());
    for (size_t i = 0; i < hits.size(); ++i) ratios[i] = lrd_[hits[i].index] / lrd;
    return -(numpySum(ratios.data(), ratios.size()) / k);
  }

  std::vector<double> kDistance_, lrd_;
  double offset_ = 0;
};

// NearestNeighbors: the stored points, the metric, n_neighbors (for
// kneighbors) and radius (for radius_neighbors).
class NearestNeighbors : public Neighbors {
 public:
  explicit NearestNeighbors(const StepInput& in) : Neighbors(in, false, false) {
    const double radius = number(in.json, "radius", in.path);
    if (!(radius >= 0 && std::isfinite(radius))) fail("'" + in.path + "radius' must be a finite number of at least 0");
    setQueryRadius(radius);
  }

  bool isClassifier() const override { return false; }
  double magnitude(const double*) const override { return 1; }

 protected:
  bool ownSupports(Method) const override { return false; }
  void ownCompute(Method, const double*, double*) const override {}
  bool sameAnswer(size_t, size_t) const override { return true; }
};

// NearestCentroid. The decision for class k is -d^2 + 2 log(prior_k), d the
// distance from x to centroid k with both divided by "std" (the within-class
// standard deviations, where not 0), as _decision_function computes it;
// predict_log_proba is its log-softmax and predict_proba that exp'd. predict
// is the argmax of the decision, except with uniform priors ("uniform", which
// the exporter decides with np.isclose as predict does), where scikit-learn
// takes the nearest centroid by the plain distance. Euclidean distances are
// computed directly, the exact value sklearn's BLAS form approximates.
class NearestCentroid : public Estimator {
 public:
  explicit NearestCentroid(const StepInput& in) : Estimator(in), k_(in.numClasses) {
    const size_t w = in.width();
    const std::string& metric = string(in.json, "metric", in.path);
    if (metric != "euclidean" && metric != "manhattan") {
      fail("'" + in.path + "metric' must be 'euclidean' or 'manhattan' (got '" + metric + "')");
    }
    manhattan_ = metric == "manhattan";
    centroids_ = matrix(in.json, "centroids", in.path, k_, w);
    std_ = numbersOf(member(in.json, "std", in.path), in.path + "std", w, "the step has input columns:");
    prior_ = numbersOf(member(in.json, "class_prior", in.path), in.path + "class_prior", k_, "the model has classes:");
    for (size_t i = 0; i < w; ++i) {
      if (!std::isfinite(std_[i]) || std_[i] < 0) fail("'" + in.path + "std' must hold finite numbers, none below 0");
    }
    for (size_t k = 0; k < k_; ++k) {
      if (!(prior_[k] > 0 && prior_[k] <= 1)) fail("'" + in.path + "class_prior' must hold numbers in (0, 1]");
      logPrior_.push_back(2.0 * std::log(prior_[k]));
    }
    for (double c : centroids_) {
      if (!std::isfinite(c)) fail("'" + in.path + "centroids' must hold finite numbers");
    }
    uniform_ = boolean(in.json, "uniform", in.path);
  }

  bool isClassifier() const override { return true; }
  // scikit-learn offers the scores' methods for the Euclidean metric only.
  bool supports(Method m) const override {
    return m == Method::Predict || (!manhattan_ && (m == Method::PredictProba || m == Method::PredictLogProba ||
                                                    m == Method::DecisionFunction));
  }
  size_t width(Method m) const override {
    if (m == Method::Predict) return 1;
    if (m == Method::DecisionFunction && k_ == 2) return 1;
    return k_;
  }

  void compute(Method m, const double* x, double* out) const override {
    if (m == Method::Predict) {
      out[0] = static_cast<double>(uniform_ ? nearest(x).first : best(x).first);
      return;
    }
    std::vector<double> s(k_);
    scores(x, s.data());
    if (m == Method::DecisionFunction) {
      if (k_ == 2) {
        out[0] = s[1] - s[0];
      } else {
        std::copy(s.begin(), s.end(), out);
      }
      return;
    }
    // DiscriminantAnalysisPredictionMixin.predict_log_proba.
    double max = s[0];
    for (size_t k = 1; k < k_; ++k) max = std::fmax(max, s[k]);
    std::vector<double> e(k_);
    for (size_t k = 0; k < k_; ++k) {
      s[k] = s[k] - max;
      e[k] = std::exp(s[k]);
    }
    const double logSum = std::log(numpySum(e.data(), k_));
    for (size_t k = 0; k < k_; ++k) {
      out[k] = s[k] - logSum;
      if (m == Method::PredictProba) out[k] = std::exp(out[k]);
    }
  }

  double magnitude(const double* x) const override {
    const size_t w = inputWidth();
    double best = 1;
    for (size_t k = 0; k < k_; ++k) {
      double s = std::fabs(logPrior_[k]);
      for (size_t j = 0; j < w; ++j) {
        const double d = std_[j] != 0 ? std_[j] : 1;
        const double a = std::fabs(x[j]) / d, c = std::fabs(centroids_[k * w + j]) / d;
        s += manhattan_ ? a + c : a * a + c * c;
        if (uniform_) {  // predict: the plain distances
          const double pa = std::fabs(x[j]), pc = std::fabs(centroids_[k * w + j]);
          s += manhattan_ ? pa + pc : pa * pa + pc * pc;
        }
      }
      best = std::fmax(best, s);
    }
    return best;
  }

  // The two nearest centroids (or best scores) too close for sklearn's
  // rounding to settle.
  bool unsettled(const double* x) const override {
    const double tolerance = 1e-9 * magnitude(x);
    const auto r = uniform_ ? nearest(x) : best(x);
    return r.second <= tolerance;
  }

 private:
  // The reduced distance (Euclidean: squared) from x to centroid k, both
  // divided by `scale` where `divide`.
  double distance(const double* x, size_t k, bool divide) const {
    const size_t w = inputWidth();
    double s = 0;
    for (size_t j = 0; j < w; ++j) {
      double a = x[j], c = centroids_[k * w + j];
      if (divide && std_[j] != 0) {
        a /= std_[j];
        c /= std_[j];
      }
      const double d = a - c;
      s += manhattan_ ? std::fabs(d) : d * d;
    }
    return s;
  }

  void scores(const double* x, double* s) const {
    for (size_t k = 0; k < k_; ++k) {
      double d = distance(x, k, true);
      if (manhattan_) d = d * d;  // distances **= 2
      s[k] = -d + logPrior_[k];
    }
  }

  // The nearest centroid by the plain distance, and its lead over the next.
  std::pair<size_t, double> nearest(const double* x) const {
    size_t bestK = 0;
    double first = INFINITY, second = INFINITY;
    for (size_t k = 0; k < k_; ++k) {
      const double d = distance(x, k, false);
      if (d < first) {
        second = first;
        first = d;
        bestK = k;
      } else if (d < second) {
        second = d;
      }
    }
    return {bestK, second - first};
  }

  // The class with the largest score (the first of equals), and its lead.
  std::pair<size_t, double> best(const double* x) const {
    std::vector<double> s(k_);
    scores(x, s.data());
    size_t bestK = 0;
    for (size_t k = 1; k < k_; ++k) {
      if (s[k] > s[bestK]) bestK = k;
    }
    double lead = INFINITY;
    for (size_t k = 0; k < k_; ++k) {
      if (k != bestK) lead = std::fmin(lead, s[bestK] - s[k]);
    }
    return {bestK, lead};
  }

  size_t k_;
  bool manhattan_ = false;
  bool uniform_ = true;
  std::vector<double> centroids_, std_, prior_, logPrior_;
};

// The search NeighbourSearch describes, on the same distances as the models.
class GraphNeighbors : public Neighbors, public NeighbourSearch {
 public:
  GraphNeighbors(const StepInput& in, bool radius) : Neighbors(in, radius, false) {
    if (radius) setQueryRadius(radiusValue_);
    // The close-neighbour check of unsettled(): a distance near 0 has the
    // largest relative error, which the graphs and Isomap show.
    distanceWeights_ = true;
    for (double s : sizes_) maxSize_ = std::fmax(maxSize_, s);
  }

  bool isClassifier() const override { return false; }
  double magnitude(const double*) const override { return 1; }

  size_t points() const override { return n_; }
  const double* point(size_t i) const override { return &points_[i * inputWidth()]; }

  void search(const double* x, std::vector<std::pair<double, size_t>>& out) const override {
    const std::vector<Hit>& hits = neighbours(x);
    out.clear();
    for (const Hit& h : hits) out.emplace_back(h.reduced, h.index);
    std::sort(out.begin(), out.end(), [](const std::pair<double, size_t>& a, const std::pair<double, size_t>& b) {
      return a.first < b.first || (a.first == b.first && a.second < b.second);
    });
    for (auto& h : out) h.first = distanceOf(h.first);
  }

  bool unsettled(const double* x) const override { return Neighbors::unsettled(x); }

  double distanceScale(const double* x) const override {
    if (metric_ == Metric::Euclidean || metric_ == Metric::NanEuclidean) return 4 * std::sqrt(size(x) + maxSize_) + 1;
    if (cosineLike()) return static_cast<double>(inputWidth()) + 1;
    return size(x) + maxSize_ + 1;
  }

 protected:
  bool ownSupports(Method) const override { return false; }
  void ownCompute(Method, const double*, double*) const override {}
  // Any tie at the cut changes the graph.
  bool sameAnswer(size_t, size_t) const override { return false; }

 private:
  double maxSize_ = 0;
};

// The neighbour graph scikit-learn's kneighbors_graph and
// radius_neighbors_graph write (CSR), written out: a column per stored
// point, the distance ("distance") or 1 ("connectivity") at each neighbour,
// 0 elsewhere. "n_neighbors" is the count the graph takes
// (KNeighborsTransformer's n_neighbors, plus one in "distance" mode).
class NeighborsTransformer : public Transformer {
 public:
  explicit NeighborsTransformer(const StepInput& in) : Transformer(in) {
    search_ = makeNeighbourSearch(in);
    const std::string& mode = string(in.json, "mode", in.path);
    if (mode != "distance" && mode != "connectivity") {
      fail("'" + in.path + "mode' must be 'distance' or 'connectivity' (got '" + mode + "')");
    }
    distance_ = mode == "distance";
    if (search_->points() > kMaxOutputColumns) fail(in.label + " stores more points than a row can have columns");
    std::string prefix;
    for (char c : string(in.json, "type", in.path)) {
      prefix += static_cast<char>(c >= 'A' && c <= 'Z' ? c - 'A' + 'a' : c);
    }
    for (size_t i = 0; i < search_->points(); ++i) {
      outputNames_.push_back(prefix + std::to_string(i));
      outputKinds_.push_back(ColumnKind::Number);
    }
  }

  bool acceptsMissing() const override { return false; }
  bool exact() const override { return false; }
  bool mayBeUnsettled() const override { return true; }
  bool unsettled(const double* in) const override { return search_->unsettled(in); }

  void transform(const double* in, double* out) const override {
    std::vector<std::pair<double, size_t>> hits;
    search_->search(in, hits);
    std::fill(out, out + outputWidth(), 0.0);
    for (const auto& h : hits) out[h.second] = distance_ ? h.first : 1.0;
  }
  double magnitude(const double* in) const override { return search_->distanceScale(in); }

 private:
  std::unique_ptr<NeighbourSearch> search_;
  bool distance_ = true;
};
}  // namespace

std::unique_ptr<Estimator> makeNearestCentroid(const StepInput& in) {
  return std::make_unique<NearestCentroid>(in);
}

std::unique_ptr<Estimator> makeLocalOutlierFactor(const StepInput& in) {
  return std::make_unique<LocalOutlierFactor>(in);
}

std::unique_ptr<Estimator> makeNearestNeighbors(const StepInput& in) {
  return std::make_unique<NearestNeighbors>(in);
}

std::unique_ptr<NeighbourSearch> makeNeighbourSearch(const StepInput& in) {
  return std::make_unique<GraphNeighbors>(
      in, in.json.find("n_neighbors") == nullptr || in.json.find("n_neighbors")->isNull());
}

std::unique_ptr<Transformer> makeNeighborsTransformer(const StepInput& in) {
  return std::make_unique<NeighborsTransformer>(in);
}

std::unique_ptr<Estimator> makeKNeighborsClassifier(const StepInput& in) {
  return std::make_unique<NeighborsClassifier>(in, false);
}
std::unique_ptr<Estimator> makeRadiusNeighborsClassifier(const StepInput& in) {
  return std::make_unique<NeighborsClassifier>(in, true);
}
std::unique_ptr<Estimator> makeKNeighborsRegressor(const StepInput& in) {
  return std::make_unique<NeighborsRegressor>(in, false);
}
std::unique_ptr<Estimator> makeRadiusNeighborsRegressor(const StepInput& in) {
  return std::make_unique<NeighborsRegressor>(in, true);
}

}  // namespace learnkit

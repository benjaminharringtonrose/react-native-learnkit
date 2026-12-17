// KMeans and MiniBatchKMeans: predict (the nearest centre) and transform
// (the distance to each centre).
//
// scikit-learn computes both through BLAS from the expanded form
// |x|^2 - 2 x.c + |c|^2, so they match within the parity tolerance; a
// cluster that differs from sklearn's must be tied with it within that
// tolerance.
//
// Core file: C++17.
#include <algorithm>
#include <cfloat>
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

// "centers": cluster_centers_, one row per cluster. "center_norms": their
// squared norms as sklearn's row_norms(centers, squared=True) gives them.
class KMeans : public Estimator {
 public:
  explicit KMeans(const StepInput& in) : Estimator(in) {
    const Value& rows = array(in.json, "centers", in.path);
    if (rows.size() == 0) fail("'" + in.path + "centers' must not be empty");
    for (size_t i = 0; i < rows.size(); ++i) {
      const std::string name = in.path + "centers[" + std::to_string(i) + "]";
      std::vector<double> c = numbersOf(rows.at(i), name, in.width(), "the step receives columns:");
      if (c.size() != in.width()) {
        fail("'" + name + "' must have " + std::to_string(in.width()) + " values (one per column)");
      }
      for (size_t j = 0; j < c.size(); ++j) {
        if (!std::isfinite(c[j])) fail("'" + name + "[" + std::to_string(j) + "]' must be a finite number");
      }
      centers_.push_back(std::move(c));
    }
    norms_ =
        numbersOf(member(in.json, "center_norms", in.path), in.path + "center_norms", centers_.size(), "'centers' has");
    if (norms_.size() != centers_.size()) {
      fail("'" + in.path + "center_norms' must have " + std::to_string(centers_.size()) + " values");
    }
  }

  bool isClassifier() const override { return false; }
  bool supports(Method m) const override { return m == Method::Predict || m == Method::Transform; }
  size_t width(Method m) const override { return m == Method::Transform ? centers_.size() : 1; }

  void compute(Method m, const double* x, double* out) const override {
    if (m == Method::Transform) {
      // euclidean_distances: -2 x.c, then + |x|^2, then + |c|^2, at least 0.
      double xx = 0;
      for (size_t j = 0; j < inputWidth(); ++j) xx += x[j] * x[j];
      for (size_t k = 0; k < centers_.size(); ++k) {
        double d = -2 * dot(k, x);
        d += xx;
        d += norms_[k];
        out[k] = std::sqrt(std::max(d, 0.0));
      }
      return;
    }
    // The first centre with the smallest |c|^2 - 2 x.c.
    size_t label = 0;
    double best = 0;
    for (size_t k = 0; k < centers_.size(); ++k) {
      const double d = norms_[k] + -2 * dot(k, x);
      if (k == 0 || d < best) {
        best = d;
        label = k;
      }
    }
    out[0] = static_cast<double>(label);
  }

  // For ties in predict: the size of |c|^2 and 2 x.c.
  double magnitude(const double* x) const override {
    double m = 1.0;
    for (size_t k = 0; k < centers_.size(); ++k) m = std::fmax(m, std::fabs(norms_[k]) + 2 * absDot(k, x));
    return m;
  }

  // A distance d comes from d^2, whose error grows with the terms' size S;
  // sqrt divides that error by 2d. So the scale is S / d, with d no smaller
  // than sqrt(DBL_EPSILON * S), where a distance of 0 can land.
  double transformMagnitude(const double* x) const override {
    double xx = 0;
    for (size_t j = 0; j < inputWidth(); ++j) xx += x[j] * x[j];
    double m = 1.0;
    for (size_t k = 0; k < centers_.size(); ++k) {
      const double size = xx + std::fabs(norms_[k]) + 2 * absDot(k, x);
      const double d2 = std::max(-2 * dot(k, x) + xx + norms_[k], 0.0);
      const double d = std::max(std::sqrt(d2), std::sqrt(DBL_EPSILON * size));
      if (d > 0) m = std::fmax(m, size / d);
    }
    return m;
  }

  // Larger is nearer: -(|c|^2 - 2 x.c).
  bool predictScores(const double* x, std::vector<double>& out) const override {
    out.resize(centers_.size());
    for (size_t k = 0; k < centers_.size(); ++k) out[k] = -(norms_[k] + -2 * dot(k, x));
    return true;
  }

  std::vector<std::string> transformNames() const override {
    std::vector<std::string> names;
    for (size_t k = 0; k < centers_.size(); ++k) names.push_back("distance" + std::to_string(k));
    return names;
  }

 private:
  double dot(size_t k, const double* x) const {
    double s = 0;
    for (size_t j = 0; j < inputWidth(); ++j) s += x[j] * centers_[k][j];
    return s;
  }
  double absDot(size_t k, const double* x) const {
    double s = 0;
    for (size_t j = 0; j < inputWidth(); ++j) s += std::fabs(x[j] * centers_[k][j]);
    return s;
  }

  std::vector<std::vector<double>> centers_;
  std::vector<double> norms_;
};

}  // namespace

std::unique_ptr<Estimator> makeKMeans(const StepInput& in) {
  return std::make_unique<KMeans>(in);
}

}  // namespace learnkit

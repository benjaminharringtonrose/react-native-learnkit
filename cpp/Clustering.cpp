// KMeans and MiniBatchKMeans: predict (the nearest centre) and transform
// (the distance to each centre). The same nearest centre is
// AffinityPropagation's and MeanShift's predict (no transform), and Birch's
// over its subclusters, each mapped to its cluster's label (0.20).
// BisectingKMeans goes down its bisection tree, choosing the nearer of two
// centres at each node.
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
#include <limits>
#include <string>
#include <vector>

#include "Inference.h"
#include "Params.h"
#include "Steps.h"

// Same operations in the same order as scikit-learn, never fused.
#if defined(__clang__)
#pragma clang fp contract(off)
#endif

namespace learnkit {

namespace {

using namespace params;

// Rows of `width` finite numbers at `key` (at least one), and their squared
// norms at `normsKey`, one per row.
void readCenters(const StepInput& in, const char* key, const char* normsKey, std::vector<std::vector<double>>* centers,
                 std::vector<double>* norms) {
  const Value& rows = array(in.json, key, in.path);
  if (rows.size() == 0) fail("'" + in.path + key + "' must not be empty");
  const std::string has = "'" + std::string(key) + "' has";
  for (size_t i = 0; i < rows.size(); ++i) {
    const std::string name = in.path + key + "[" + std::to_string(i) + "]";
    std::vector<double> c = numbersOf(rows.at(i), name, in.width(), "the step receives columns:");
    if (c.size() != in.width()) {
      fail("'" + name + "' must have " + std::to_string(in.width()) + " values (one per column)");
    }
    for (size_t j = 0; j < c.size(); ++j) {
      if (!std::isfinite(c[j])) fail("'" + name + "[" + std::to_string(j) + "]' must be a finite number");
    }
    centers->push_back(std::move(c));
  }
  *norms = numbersOf(member(in.json, normsKey, in.path), in.path + normsKey, centers->size(), has.c_str());
  if (norms->size() != centers->size()) {
    fail("'" + in.path + normsKey + "' must have " + std::to_string(centers->size()) + " values");
  }
}

double dotOf(const std::vector<double>& c, const double* x) {
  double s = 0;
  for (size_t j = 0; j < c.size(); ++j) s += x[j] * c[j];
  return s;
}

// "centers": cluster_centers_ (Birch: subcluster_centers_), one row per
// cluster. "center_norms": their squared norms as sklearn's
// row_norms(centers, squared=True) gives them. Birch's "labels": each
// subcluster's label (subcluster_labels_). `transform`: whether the step
// has one.
class KMeans : public Estimator {
 public:
  KMeans(const StepInput& in, bool transform, bool inertia) : Estimator(in), transform_(transform), inertia_(inertia) {
    readCenters(in, "centers", "center_norms", &centers_, &norms_);
    if (in.json.find("labels")) {
      // A label is a cluster number; there are at most as many as subclusters.
      const std::vector<double> labels =
          numbersOf(member(in.json, "labels", in.path), in.path + "labels", centers_.size(), "'centers' has");
      if (labels.size() != centers_.size()) {
        fail("'" + in.path + "labels' must have " + std::to_string(centers_.size()) + " values (one per centre)");
      }
      for (size_t k = 0; k < labels.size(); ++k) {
        labels_.push_back(static_cast<size_t>(wholeNumber(labels[k], in.path + "labels[" + std::to_string(k) + "]", 0,
                                                          static_cast<int64_t>(centers_.size()) - 1)));
        numLabels_ = std::max(numLabels_, labels_.back() + 1);
      }
    }
  }

  bool isClassifier() const override { return false; }
  bool supports(Method m) const override {
    return m == Method::Predict || (transform_ && m == Method::Transform) || (m == Method::ScoreTerm && inertia());
  }
  // KMeans's and MiniBatchKMeans's score: -inertia. AffinityPropagation,
  // MeanShift and Birch have none.
  ScoreKind scoreKind() const override { return inertia() ? ScoreKind::NegInertia : ScoreKind::None; }
  size_t width(Method m) const override { return m == Method::Transform ? centers_.size() : 1; }
  size_t numClusters() const override { return labels_.empty() ? centers_.size() : numLabels_; }

  void compute(Method m, const double* x, double* out) const override {
    if (m == Method::ScoreTerm) {
      // _inertia_dense: the squared distance to the nearest centre (as
      // predict picks it), summed directly.
      const size_t k = nearest(x);
      double d = 0;
      for (size_t j = 0; j < inputWidth(); ++j) {
        const double diff = x[j] - centers_[k][j];
        d += diff * diff;
      }
      out[0] = d;
      return;
    }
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
    const size_t label = nearest(x);
    out[0] = static_cast<double>(labels_.empty() ? label : labels_[label]);
  }

  // The first centre with the smallest |c|^2 - 2 x.c.
  size_t nearest(const double* x) const {
    size_t label = 0;
    double best = 0;
    for (size_t k = 0; k < centers_.size(); ++k) {
      const double d = norms_[k] + -2 * dot(k, x);
      if (k == 0 || d < best) {
        best = d;
        label = k;
      }
    }
    return label;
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

  // Larger is nearer: -(|c|^2 - 2 x.c); with labels, a label's nearest
  // centre.
  bool predictScores(const double* x, std::vector<double>& out) const override {
    if (labels_.empty()) {
      out.resize(centers_.size());
      for (size_t k = 0; k < centers_.size(); ++k) out[k] = -(norms_[k] + -2 * dot(k, x));
      return true;
    }
    out.assign(numLabels_, -std::numeric_limits<double>::infinity());
    for (size_t k = 0; k < centers_.size(); ++k)
      out[labels_[k]] = std::max(out[labels_[k]], -(norms_[k] + -2 * dot(k, x)));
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

  bool inertia() const { return inertia_; }  // KMeans, MiniBatchKMeans, BisectingKMeans

  bool transform_;
  bool inertia_;
  std::vector<std::vector<double>> centers_;
  std::vector<double> norms_;
  std::vector<size_t> labels_;  // empty: the centre's own number
  size_t numLabels_ = 0;
};

// BisectingKMeans: "centers" and "center_norms" as KMeans (cluster_centers_,
// for transform), and its bisection tree as node arrays: "left" and "right"
// (a node's two children, -1 at a leaf), "label" (a leaf's cluster, -1
// elsewhere), "node_centers" (each node's centre, with the training mean
// added as scikit-learn adds it) and "node_center_norms". predict goes down
// from node 0, to the child whose centre is nearer (the left on a tie), as
// _predict_recursive does with KMeans's labels for two centres.
class BisectingKMeans : public Estimator {
 public:
  explicit BisectingKMeans(const StepInput& in) : Estimator(in), flat_(in, true, true) {
    readCenters(in, "node_centers", "node_center_norms", &nodeCenters_, &nodeNorms_);
    const size_t n = nodeCenters_.size();
    const int64_t last = static_cast<int64_t>(n) - 1;
    left_ = integers(in.json, "left", in.path, n, -1, last);
    right_ = integers(in.json, "right", in.path, n, -1, last);
    label_ = integers(in.json, "label", in.path, n, -1, static_cast<int64_t>(flat_.width(Method::Transform)) - 1);
    for (size_t i = 0; i < n; ++i) {
      const std::string at = "[" + std::to_string(i) + "]";
      const bool leaf = left_[i] < 0;
      if (leaf != (right_[i] < 0))
        fail("'" + in.path + "left" + at + "' and 'right" + at + "' must both be -1 or neither");
      // Children come after their parent, so the walk ends.
      if (!leaf && (left_[i] <= static_cast<int64_t>(i) || right_[i] <= static_cast<int64_t>(i))) {
        fail("'" + in.path + "left" + at + "' and 'right" + at + "' must name nodes after node " + std::to_string(i));
      }
      if (leaf != (label_[i] >= 0)) fail("'" + in.path + "label" + at + "' must be a cluster at a leaf, -1 elsewhere");
    }
  }

  bool isClassifier() const override { return false; }
  bool supports(Method m) const override { return flat_.supports(m); }
  ScoreKind scoreKind() const override { return ScoreKind::NegInertia; }  // over cluster_centers_, not the tree
  size_t width(Method m) const override { return flat_.width(m); }
  size_t numClusters() const override { return flat_.numClusters(); }

  void compute(Method m, const double* x, double* out) const override {
    if (m == Method::Transform || m == Method::ScoreTerm) return flat_.compute(m, x, out);
    size_t node = 0;
    while (left_[node] >= 0) {
      const size_t l = static_cast<size_t>(left_[node]), r = static_cast<size_t>(right_[node]);
      const double dl = nodeNorms_[l] + -2 * dotOf(nodeCenters_[l], x);
      const double dr = nodeNorms_[r] + -2 * dotOf(nodeCenters_[r], x);
      node = dr < dl ? r : l;
    }
    out[0] = static_cast<double>(label_[node]);
  }

  // A row is settled when no node on its path is a near tie; the scale is
  // the largest |c|^2 + 2 |x.c| among the centres on the path.
  double magnitude(const double* x) const override {
    double m = 1.0;
    size_t node = 0;
    while (left_[node] >= 0) {
      for (int64_t c : {left_[node], right_[node]}) {
        double a = 0;
        for (size_t j = 0; j < inputWidth(); ++j) a += std::fabs(x[j] * nodeCenters_[c][j]);
        m = std::fmax(m, std::fabs(nodeNorms_[c]) + 2 * a);
      }
      node = static_cast<size_t>(nearer(node, x));
    }
    return m;
  }
  double transformMagnitude(const double* x) const override { return flat_.transformMagnitude(x); }
  std::vector<std::string> transformNames() const override { return flat_.transformNames(); }

  // Ties at any node on the path: the cluster sklearn gave is accepted when
  // the two centres at the node where the paths split are within the
  // parity tolerance. Scores: 0 for the predicted cluster and for the other
  // side's clusters at a near-tied node on the path, -inf elsewhere.
  bool predictScores(const double* x, std::vector<double>& out) const override {
    out.assign(flat_.width(Method::Transform), -std::numeric_limits<double>::infinity());
    const double scale = magnitude(x);
    size_t node = 0;
    while (left_[node] >= 0) {
      const size_t l = static_cast<size_t>(left_[node]), r = static_cast<size_t>(right_[node]);
      const double dl = nodeNorms_[l] + -2 * dotOf(nodeCenters_[l], x);
      const double dr = nodeNorms_[r] + -2 * dotOf(nodeCenters_[r], x);
      const size_t next = dr < dl ? r : l;
      if (closeEnough(dl, dr, scale)) markLeaves(next == l ? r : l, out);
      node = next;
    }
    out[static_cast<size_t>(label_[node])] = 0;
    return true;
  }

 private:
  int64_t nearer(size_t node, const double* x) const {
    const size_t l = static_cast<size_t>(left_[node]), r = static_cast<size_t>(right_[node]);
    return nodeNorms_[r] + -2 * dotOf(nodeCenters_[r], x) < nodeNorms_[l] + -2 * dotOf(nodeCenters_[l], x)
               ? right_[node]
               : left_[node];
  }
  void markLeaves(size_t node, std::vector<double>& out) const {
    std::vector<size_t> stack{node};
    while (!stack.empty()) {
      const size_t i = stack.back();
      stack.pop_back();
      if (left_[i] < 0) {
        out[static_cast<size_t>(label_[i])] = 0;
      } else {
        stack.push_back(static_cast<size_t>(left_[i]));
        stack.push_back(static_cast<size_t>(right_[i]));
      }
    }
  }

  KMeans flat_;  // cluster_centers_: transform
  std::vector<std::vector<double>> nodeCenters_;
  std::vector<double> nodeNorms_;
  std::vector<int64_t> left_, right_, label_;
};

}  // namespace

std::unique_ptr<Estimator> makeKMeans(const StepInput& in) {
  return std::make_unique<KMeans>(in, true, true);
}
std::unique_ptr<Estimator> makeNearestCentre(const StepInput& in) {
  return std::make_unique<KMeans>(in, false, false);
}
std::unique_ptr<Estimator> makeBirch(const StepInput& in) {
  return std::make_unique<KMeans>(in, true, false);
}
std::unique_ptr<Estimator> makeBisectingKMeans(const StepInput& in) {
  return std::make_unique<BisectingKMeans>(in);
}

}  // namespace learnkit

// Tree models: DecisionTree*, RandomForest*, ExtraTrees*, GradientBoosting*,
// HistGradientBoosting* and IsolationForest.
//
// Every tree is stored as sklearn numbers its nodes (so `apply` reports
// sklearn's leaf ids), and all the trees of an estimator share one flat node
// array. The sums run in sklearn's order, one operation at a time, so the
// outputs are bit-identical to sklearn's except where a libm function (exp,
// pow) is involved.
//
// Core file: C++17.
#include <algorithm>
#include <array>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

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

// Split thresholds: numbers, or the strings "inf" and "-inf" (a split that
// sends every non-missing value one way has an infinite threshold, which
// strict JSON can't write as a number).
std::vector<double> thresholds(const Value& obj, const std::string& path, size_t n) {
  const Value& v = member(obj, "threshold", path);
  if (!v.isArray() || v.size() != n) {
    fail("'" + path + "threshold' must be an array of " + std::to_string(n) + " numbers");
  }
  std::vector<double> out(n);
  for (size_t i = 0; i < n; ++i) {
    if (v.type() == Value::Type::NumberArray) {
      out[i] = v.numberAt(i);
      continue;
    }
    const Value& e = v.at(i);
    if (e.type() == Value::Type::Number) {
      out[i] = e.number();
    } else if (e.isString() && (e.string() == "inf" || e.string() == "-inf")) {
      out[i] = e.string() == "inf" ? INFINITY : -INFINITY;
    } else {
      fail("'" + path + "threshold[" + std::to_string(i) + "]' must be a number, \"inf\" or \"-inf\"");
    }
  }
  return out;
}

double expit(double x) {
  // scipy.special.expit
  return 1.0 / (1.0 + std::exp(-x));
}

// sklearn.utils.extmath.softmax, in place.
void softmax(double* v, size_t n) {
  double max = v[0];
  for (size_t k = 1; k < n; ++k) {
    if (v[k] > max) max = v[k];
  }
  double sum = 0;
  for (size_t k = 0; k < n; ++k) {
    v[k] -= max;
    v[k] = std::exp(v[k]);
    sum += v[k];
  }
  for (size_t k = 0; k < n; ++k) v[k] /= sum;
}

// First index of the largest value (np.argmax).
size_t argmax(const double* v, size_t n) {
  size_t best = 0;
  for (size_t k = 1; k < n; ++k) {
    if (v[k] > v[best]) best = k;
  }
  return best;
}

// ---------------------------------------------------------------------------
// Trees
// ---------------------------------------------------------------------------

enum class Split : uint8_t { Numeric, Bitset, Hash };

struct Node {
  double threshold = 0;
  int32_t feature = 0;
  int32_t left = -1;  // -1 for a leaf; else a node index within the tree
  int32_t right = -1;
  bool missingLeft = false;
  Split split = Split::Numeric;
  uint32_t category = 0;  // Bitset: index into Trees::bitsets_; Hash: the seed
};

// A set of category codes 0-255, as sklearn's 8 x 32-bit bitsets.
using Bitset = std::array<uint32_t, 8>;

bool inBitset(const Bitset& b, unsigned code) {
  return (b[code / 32] >> (code % 32)) & 1u;
}

// sklearn.tree._utils.mix_uint32 ("lowbias32"), for SPLIT_CATEGORICAL_HASH.
uint32_t mixUint32(uint32_t x) {
  x ^= x >> 16;
  x *= 0x7feb352du;
  x ^= x >> 15;
  x *= 0x846ca68bu;
  x ^= x >> 16;
  return x;
}

// Reads category codes (whole numbers 0-255) into a bitset.
Bitset readBitset(const Value& v, const std::string& name) {
  if (!v.isArray()) fail("'" + name + "' must be an array of category codes");
  Bitset b{};
  for (size_t i = 0; i < v.size(); ++i) {
    const double d =
        v.type() == Value::Type::NumberArray ? v.numberAt(i) : (v.at(i).isNumber() ? v.at(i).number() : -1);
    const auto code = static_cast<unsigned>(wholeNumber(d, name + "[" + std::to_string(i) + "]", 0, 255));
    b[code / 32] |= 1u << (code % 32);
  }
  return b;
}

// The trees of one estimator. A tree in the file is
// { children_left, children_right, feature, threshold, missing_go_to_left,
//   value, categories? }, sklearn's tree_ arrays; value holds `valueWidth`
// numbers per node (internal nodes are written as 0 and never read).
// `categories`, when present, has per node null (a numeric split or a leaf),
// the category codes that go left (a categorical split), or
// {"hash_seed": n} (sklearn's SPLIT_CATEGORICAL_HASH).
class Trees {
 public:
  explicit Trees(size_t valueWidth) : valueWidth_(valueWidth) {}

  // HistGradientBoosting's known_categories: per column null or the codes
  // the model saw in fitting. A code outside them goes where missing values
  // go. Call before add().
  void setKnown(const Value& json, const std::string& path, size_t width) {
    const Value& v = member(json, "known_categories", path);
    if (v.isNull()) return;
    if (v.type() != Value::Type::Array || v.size() != width) {
      fail("'" + path + "known_categories' must be null or one entry per column");
    }
    known_.assign(width, -1);
    for (size_t j = 0; j < width; ++j) {
      if (v.at(j).isNull()) continue;
      known_[j] = static_cast<int32_t>(bitsets_.size());
      bitsets_.push_back(readBitset(v.at(j), path + "known_categories[" + std::to_string(j) + "]"));
    }
  }

  // Appends the tree in `json`. Its features index the step's columns
  // through `featureMap` when given (IsolationForest's column subsets).
  void add(const Value& json, const std::string& path, size_t width, const std::vector<size_t>* featureMap = nullptr) {
    if (!json.isObject()) fail("'" + path + "' must be an object");
    const std::string p = path + ".";
    const Value& leftJson = member(json, "children_left", p);
    const size_t n = leftJson.isArray() ? leftJson.size() : 0;
    if (n == 0) fail("'" + p + "children_left' must be a non-empty array");
    if (n > static_cast<size_t>(INT32_MAX)) fail("'" + path + "' has too many nodes");
    const auto maxNode = static_cast<int64_t>(n) - 1;
    const auto left = integers(json, "children_left", p, n, -1, maxNode);
    const auto right = integers(json, "children_right", p, n, -1, maxNode);
    const size_t treeWidth = featureMap ? featureMap->size() : width;
    const auto feature = integers(json, "feature", p, n, -2, static_cast<int64_t>(treeWidth) - 1);
    const auto threshold = thresholds(json, p, n);
    const auto missing = integers(json, "missing_go_to_left", p, n, 0, 1);
    const auto value = numbers(json, "value", p, n * valueWidth_);
    const Value* categories = json.find("categories");
    if (categories && !categories->isNull() && (categories->type() != Value::Type::Array || categories->size() != n)) {
      fail("'" + p + "categories' must be null or one entry per node");
    }
    if (categories && categories->isNull()) categories = nullptr;

    roots_.push_back(nodes_.size());
    // Each node's depth: the longest walk from the root that reaches it
    // (children come after their parents, so a parent's is final first).
    std::vector<size_t> depth(n, 0);
    size_t deepest = 0;
    for (size_t i = 0; i < n; ++i) {
      deepest = std::max(deepest, depth[i]);
      if (left[i] > static_cast<int64_t>(i) && right[i] > static_cast<int64_t>(i)) {
        depth[static_cast<size_t>(left[i])] = std::max(depth[static_cast<size_t>(left[i])], depth[i] + 1);
        depth[static_cast<size_t>(right[i])] = std::max(depth[static_cast<size_t>(right[i])], depth[i] + 1);
      }
    }
    slots_.push_back(deepest + 1);  // at most n: backed by the file's nodes
    for (size_t i = 0; i < n; ++i) {
      Node node;
      if (left[i] != -1) {
        // Children come after their parent, as sklearn builds trees, so a
        // walk always ends at a leaf.
        const auto self = static_cast<int64_t>(i);
        if (left[i] <= self || right[i] <= self || feature[i] < 0) {
          fail("'" + p + "children_left[" + std::to_string(i) + "]': node " + std::to_string(i) +
               " must split on a feature into two later nodes");
        }
        node.left = static_cast<int32_t>(left[i]);
        node.right = static_cast<int32_t>(right[i]);
        node.feature = static_cast<int32_t>(featureMap ? (*featureMap)[feature[i]] : feature[i]);
        node.threshold = threshold[i];
        node.missingLeft = missing[i] != 0;
        if (categories) readCategories(categories->at(i), p + "categories[" + std::to_string(i) + "]", node);
        if (node.split != Split::Numeric) numeric_ = false;
      }
      nodes_.push_back(node);
    }
    values_.insert(values_.end(), value.begin(), value.end());
  }

  size_t size() const { return roots_.size(); }

  // The leaf (sklearn's node id within tree t) that row x reaches. NaN goes
  // where missing_go_to_left says; otherwise left when x <= threshold, or
  // for a categorical split when the category code goes left.
  size_t leaf(size_t t, const double* x) const {
    const Node* base = &nodes_[roots_[t]];
    const Node* node = base;
    if (numeric_) {
      // Numeric splits only (most models): the same test as goesLeft(),
      // written without a branch on the value. Which way a row goes is as
      // good as random to the processor, and a wrong guess at each node was
      // most of a forest's time; this way only reaching the leaf is guessed.
      while (node->left >= 0) {
        const double v = x[node->feature];
        const bool left = (v <= node->threshold) | ((v != v) & node->missingLeft);
        // right, or left where `left`: a mask, since the compiler turns
        // `left ? a : b` back into a branch.
        node = base + (node->right ^ ((node->left ^ node->right) & -static_cast<int32_t>(left)));
      }
      return static_cast<size_t>(node - base);
    }
    while (node->left >= 0) node = base + (goesLeft(*node, x) ? node->left : node->right);
    return static_cast<size_t>(node - base);
  }

  const double* value(size_t t, size_t leaf) const { return &values_[(roots_[t] + leaf) * valueWidth_]; }

  // Calls f(t, leaf(t, x)) for every tree, in order. Trees with numeric
  // splits are walked kTogether at a time, a level of each per round: down
  // one tree every step waits for the node before it to arrive from memory,
  // and several trees' waits overlap. A tree already at its leaf stays
  // there (the masks), so a round has no branch, and there are as many
  // rounds as the deepest of the trees has levels.
  template <typename F>
  void forEachLeaf(const double* x, F&& f) const {
    const size_t n = roots_.size();
    if (!numeric_ || n == 1) {
      for (size_t t = 0; t < n; ++t) f(t, leaf(t, x));
      return;
    }
    const Node* nodes = nodes_.data();
    for (size_t first = 0; first < n; first += kTogether) {
      const size_t count = std::min(kTogether, n - first);
      const Node* base[kTogether];
      int32_t at[kTogether];
      size_t rounds = 0;
      for (size_t i = 0; i < count; ++i) {
        base[i] = nodes + roots_[first + i];
        at[i] = 0;
        rounds = std::max(rounds, slots_[first + i]);
      }
      for (size_t r = 1; r < rounds; ++r) {
        int32_t done = -1;  // all ones while every tree seen this round is at a leaf
        for (size_t i = 0; i < count; ++i) {
          const Node& node = base[i][at[i]];
          const double v = x[node.feature];
          const bool left = (v <= node.threshold) | ((v != v) & node.missingLeft);
          const int32_t next = node.right ^ ((node.left ^ node.right) & -static_cast<int32_t>(left));
          const int32_t leaf = node.left >> 31;  // all ones at a leaf
          at[i] = (at[i] & leaf) | (next & ~leaf);
          done &= leaf;
        }
        if (done) break;
      }
      for (size_t i = 0; i < count; ++i) f(first + i, static_cast<size_t>(at[i]));
    }
  }

  // decision_path's width: each tree's slot (its depth + 1), side by side.
  size_t pathWidth() const {
    size_t w = 0;
    for (size_t s : slots_) w += s;
    return w;
  }

  // The nodes row x visits in each tree, from the root (0) to the leaf, as
  // the walk in leaf() takes them; each tree's slot is padded with -1.
  void paths(const double* x, double* out) const {
    for (size_t t = 0; t < roots_.size(); ++t) {
      const Node* base = &nodes_[roots_[t]];
      const Node* node = base;
      size_t k = 0;
      out[k++] = 0;
      while (node->left >= 0 && k < slots_[t]) {
        node = base + (goesLeft(*node, x) ? node->left : node->right);
        out[k++] = static_cast<double>(node - base);
      }
      for (; k < slots_[t]; ++k) out[k] = -1;
      out += slots_[t];
    }
  }

 private:
  bool goesLeft(const Node& node, const double* x) const {
    const double v = x[node.feature];
    if (std::isnan(v)) return node.missingLeft;
    if (node.split == Split::Numeric) return v <= node.threshold;
    return categoryGoesLeft(node, v);
  }

  void readCategories(const Value& v, const std::string& name, Node& node) {
    if (v.isNull()) return;
    if (v.isObject()) {
      node.split = Split::Hash;
      node.category = static_cast<uint32_t>(
          wholeNumber(number(v, "hash_seed", name + "."), name + ".hash_seed", 0, static_cast<int64_t>(UINT32_MAX)));
      return;
    }
    if (!known_.empty() && known_[static_cast<size_t>(node.feature)] < 0) {
      fail("'" + name + "' is a categorical split on column " + std::to_string(node.feature) +
           ", which has no known_categories");
    }
    node.split = Split::Bitset;
    node.category = static_cast<uint32_t>(bitsets_.size());
    bitsets_.push_back(readBitset(v, name));
  }

  // sklearn casts the value to a uint8 category code. The encoders give whole
  // codes from 0, and NaN for unknown categories, which never get here.
  bool categoryGoesLeft(const Node& node, double v) const {
    const bool valid = v >= 0 && v < 256;
    const unsigned code = valid ? static_cast<unsigned>(v) : 0;
    if (node.split == Split::Hash) return valid && (mixUint32(node.category ^ code) & 1u);
    if (valid && inBitset(bitsets_[node.category], code)) return true;
    if (!known_.empty()) {
      // HistGradientBoosting: a category the model never saw is missing.
      const int32_t k = known_[static_cast<size_t>(node.feature)];
      if (!valid || !inBitset(bitsets_[static_cast<size_t>(k)], code)) return node.missingLeft;
    }
    return false;
  }

  static constexpr size_t kTogether = 16;
  size_t valueWidth_;
  bool numeric_ = true;  // no categorical split in any tree
  std::vector<Node> nodes_;
  std::vector<size_t> roots_;
  std::vector<size_t> slots_;  // per tree: its depth + 1
  std::vector<double> values_;
  std::vector<Bitset> bitsets_;
  std::vector<int32_t> known_;  // per column: index into bitsets_, or -1
};

// Reads "trees": a list of trees.
void readTrees(const Value& json, const std::string& path, size_t width, Trees& trees) {
  const Value& list = array(json, "trees", path);
  if (list.size() == 0) fail("'" + path + "trees' must not be empty");
  for (size_t t = 0; t < list.size(); ++t) {
    trees.add(list.at(t), path + "trees[" + std::to_string(t) + "]", width);
  }
}

// Reads "trees": a list of stages, each a list of `k` trees (one per class).
size_t readStages(const Value& json, const std::string& path, size_t width, size_t k, Trees& trees) {
  const Value& stages = array(json, "trees", path);
  if (stages.size() == 0) fail("'" + path + "trees' must not be empty");
  for (size_t s = 0; s < stages.size(); ++s) {
    const std::string sp = path + "trees[" + std::to_string(s) + "]";
    const Value& stage = stages.at(s);
    if (stage.type() != Value::Type::Array || stage.size() != k) {
      fail("'" + sp + "' must be an array of " + std::to_string(k) + " trees");
    }
    for (size_t j = 0; j < k; ++j) trees.add(stage.at(j), sp + "[" + std::to_string(j) + "]", width);
  }
  return stages.size();
}

// What the tree models share: the input checks sklearn makes, which the
// exporter records by trying the fitted model ("accepts_missing",
// "accepts_infinite").
class TreeModel : public Estimator {
 public:
  TreeModel(const StepInput& in, bool float32) : Estimator(in), float32_(float32) {
    missing_ = boolean(in.json, "accepts_missing", in.path);
    infinite_ = boolean(in.json, "accepts_infinite", in.path);
  }
  bool acceptsMissing() const override { return missing_; }
  bool acceptsInfinite() const override { return infinite_; }
  bool float32Input() const override { return float32_; }

 private:
  bool float32_;
  bool missing_ = false;
  bool infinite_ = false;
};

// ---------------------------------------------------------------------------
// DecisionTree*, RandomForest*, ExtraTrees*
// ---------------------------------------------------------------------------

// predict_proba = the mean of the trees' leaf values (each a row of class
// fractions): summed in tree order, then divided by the number of trees.
// predict = the class with the largest probability.
class ForestClassifier : public TreeModel {
 public:
  explicit ForestClassifier(const StepInput& in)
      : TreeModel(in, true), numClasses_(in.numClasses), trees_(in.numClasses) {
    readTrees(in.json, in.path, in.width(), trees_);
  }

  bool isClassifier() const override { return true; }
  bool supports(Method m) const override {
    return m == Method::Predict || m == Method::PredictProba || m == Method::Apply || m == Method::DecisionPath;
  }
  size_t width(Method m) const override {
    if (m == Method::PredictProba) return numClasses_;
    if (m == Method::Apply) return trees_.size();
    if (m == Method::DecisionPath) return trees_.pathWidth();
    return 1;
  }

  void compute(Method m, const double* x, double* out) const override {
    if (m == Method::DecisionPath) return trees_.paths(x, out);
    if (m == Method::Apply) {
      for (size_t t = 0; t < trees_.size(); ++t) out[t] = static_cast<double>(trees_.leaf(t, x));
      return;
    }
    std::vector<double> scratch;
    double* proba = out;
    if (m == Method::Predict) {
      scratch.resize(numClasses_);
      proba = scratch.data();
    }
    for (size_t k = 0; k < numClasses_; ++k) proba[k] = 0;
    trees_.forEachLeaf(x, [&](size_t t, size_t leaf) {
      const double* v = trees_.value(t, leaf);
      for (size_t k = 0; k < numClasses_; ++k) proba[k] += v[k];
    });
    const auto n = static_cast<double>(trees_.size());
    for (size_t k = 0; k < numClasses_; ++k) proba[k] /= n;
    if (m == Method::Predict) out[0] = static_cast<double>(argmax(proba, numClasses_));
  }

  double magnitude(const double*) const override { return 1; }

 private:
  size_t numClasses_;
  Trees trees_;
};

// predict = the mean of the trees' leaf values.
class ForestRegressor : public TreeModel {
 public:
  explicit ForestRegressor(const StepInput& in) : TreeModel(in, true), trees_(1) {
    readTrees(in.json, in.path, in.width(), trees_);
  }

  bool isClassifier() const override { return false; }
  bool supports(Method m) const override {
    return m == Method::Predict || m == Method::Apply || m == Method::DecisionPath;
  }
  size_t width(Method m) const override {
    if (m == Method::Apply) return trees_.size();
    if (m == Method::DecisionPath) return trees_.pathWidth();
    return 1;
  }

  void compute(Method m, const double* x, double* out) const override {
    if (m == Method::DecisionPath) return trees_.paths(x, out);
    if (m == Method::Apply) {
      for (size_t t = 0; t < trees_.size(); ++t) out[t] = static_cast<double>(trees_.leaf(t, x));
      return;
    }
    double sum = 0;
    trees_.forEachLeaf(x, [&](size_t t, size_t leaf) { sum += trees_.value(t, leaf)[0]; });
    out[0] = sum / static_cast<double>(trees_.size());
  }

  double magnitude(const double* x) const override {
    double s = 0;
    for (size_t t = 0; t < trees_.size(); ++t) s += std::fabs(trees_.value(t, trees_.leaf(t, x))[0]);
    return s;
  }

 private:
  Trees trees_;
};

// ---------------------------------------------------------------------------
// Boosting: GradientBoosting* and HistGradientBoosting*
// ---------------------------------------------------------------------------

enum class BoostProba { None, Logistic, Exponential, Softmax };
enum class Link { Identity, Log };
// How GradientBoosting turns its init estimator's prediction into raw values
// (the loss's link): identity (regression), logit (binomial), half_logit
// (exponential), multinomial (log of p over its geometric mean).
enum class InitLink { Identity, Logit, HalfLogit, Multinomial };

// raw_k = start_k, then raw_k += scale * leaf value for each stage in order
// (GradientBoosting: start = the init estimator's raw prediction, scale =
// learning_rate; HistGradientBoosting: start = 0 + baseline, the shrinkage is
// already in the leaf values, so no scale).
class Boosting : public TreeModel {
 public:
  Boosting(const StepInput& in, size_t numClasses, bool hist)
      : TreeModel(in, !hist), hist_(hist), numClasses_(numClasses), k_(numClasses > 2 ? numClasses : 1), trees_(1) {
    // One raw score is a binary model: two probabilities.
    if (numClasses == 1) fail(in.label + " needs at least two classes");
    const Value& json = in.json;
    const size_t width = in.width();
    const std::string& path = in.path;
    const Value* initEstimator = hist ? nullptr : json.find("init_estimator");
    if (initEstimator && !initEstimator->isNull()) {
      // init an estimator (0.22): its predict (regressor) or predict_proba
      // (classifier), through the loss's link, on the row as the trees see
      // it (float32). No "init", so older runtimes refuse the file.
      if (!initEstimator->isObject()) fail("'" + path + "init_estimator' must be an object");
      const std::string& link = string(json, "init_link", path);
      if (numClasses == 0 && link == "identity") {
        initLink_ = InitLink::Identity;
      } else if (k_ == 1 && numClasses > 0 && link == "logit") {
        initLink_ = InitLink::Logit;
      } else if (k_ == 1 && numClasses > 0 && link == "half_logit") {
        initLink_ = InitLink::HalfLogit;
      } else if (k_ > 1 && link == "multinomial") {
        initLink_ = InitLink::Multinomial;
      } else {
        fail("'" + path + "init_link' must be identity for a regressor, logit or half_logit for two classes, " +
             "multinomial for more (got '" + link + "')");
      }
      init_ = readNestedPipeline(*initEstimator, path + "init_estimator.", in.label + ", init",
                                 in, numClasses > 0 ? Task::Classification : Task::Regression, in.label);
      if (numClasses > 0 && !init_->supports(Method::PredictProba)) {
        fail(in.label + ", init: needs predict_proba");
      }
      start_.assign(k_, 0.0);
    } else {
      start_ = numbers(json, hist ? "baseline" : "init", path, k_);
    }
    if (hist) {
      for (double& s : start_) s = 0.0 + s;  // np.zeros(...) += baseline
    } else {
      scale_ = number(json, "learning_rate", path);
    }
    if (hist && json.find("known_categories")) trees_.setKnown(json, path, width);
    stages_ = readStages(json, path, width, k_, trees_);
    if (numClasses > 0) {
      const std::string& proba = string(json, "proba", path);
      if (proba == "logistic" && k_ == 1) {
        proba_ = BoostProba::Logistic;
      } else if (proba == "exponential" && k_ == 1) {
        proba_ = BoostProba::Exponential;
      } else if (proba == "softmax" && k_ > 1) {
        proba_ = BoostProba::Softmax;
      } else {
        fail("'" + path + "proba' must be logistic or exponential for two classes, softmax for more (got '" + proba +
             "')");
      }
    } else if (hist) {
      const std::string& link = string(json, "link", path);
      if (link == "identity") {
        link_ = Link::Identity;
      } else if (link == "log") {
        link_ = Link::Log;
      } else {
        fail("'" + path + "link' must be identity or log (got '" + link + "')");
      }
    }
  }

  bool isClassifier() const override { return numClasses_ > 0; }

  bool supports(Method m) const override {
    if (m == Method::Predict || m == Method::StagedPredict) return true;
    if (m == Method::Apply) return !hist_;
    return numClasses_ > 0 && (m == Method::PredictProba || m == Method::DecisionFunction ||
                               m == Method::StagedPredictProba || m == Method::StagedDecisionFunction);
  }

  size_t width(Method m) const override {
    if (isStaged(m)) return stages_ * width(stagedBase(m));
    if (m == Method::PredictProba) return numClasses_;
    if (m == Method::DecisionFunction) return k_;
    if (m == Method::Apply) return stages_ * k_;
    return 1;
  }

  void compute(Method m, const double* x, double* out) const override {
    if (m == Method::Apply) {
      // GradientBoosting.apply: (n_estimators, K) leaf ids per row.
      for (size_t t = 0; t < trees_.size(); ++t) out[t] = static_cast<double>(trees_.leaf(t, x));
      return;
    }
    std::vector<double> raw(numClasses_ > k_ ? numClasses_ : k_);
    if (isStaged(m)) {
      // _staged_raw_predict: the raw values after each stage, as raw()
      // adds them, each written out as the method writes the last.
      const Method base = stagedBase(m);
      const size_t w = width(base);
      std::vector<double> stage(raw.size());
      start(x, raw.data());
      for (size_t st = 0; st < stages_; ++st) {
        addStage(x, st, raw.data());
        std::copy(raw.begin(), raw.end(), stage.begin());
        finish(base, stage.data(), out + st * w);
      }
      return;
    }
    this->raw(x, raw.data());
    finish(m, raw.data(), out);
  }

  bool unsettled(const double* x) const override { return init_ && init_->unsettled(x); }

  double magnitude(const double* x) const override {
    std::vector<double> begin(numClasses_ > k_ ? numClasses_ : k_);
    start(x, begin.data());
    // An init estimator's scale, through the link's slope (1 / p for a
    // probability's logit).
    double initScale = 0;
    if (init_) {
      initScale = init_->magnitude(x);
      if (initLink_ != InitLink::Identity) {
        std::vector<double> p(numClasses_);
        init_->compute(Method::PredictProba, x, p.data());
        double least = 1;
        for (double v : p) least = std::fmin(least, std::fmax(std::fmin(v, 1 - v), DBL_EPSILON));
        initScale = std::fmax(initScale, 1.0) / least;
      }
    }
    double best = 0;
    for (size_t k = 0; k < k_; ++k) {
      double s = std::fabs(begin[k]) + initScale;
      for (size_t st = 0; st < stages_; ++st) {
        const size_t t = st * k_ + k;
        double v = trees_.value(t, trees_.leaf(t, x))[0];
        if (!hist_) v = scale_ * v;
        s += std::fabs(v);
      }
      if (s > best) best = s;
    }
    return best;
  }

 private:
  // predict, predict_proba or decision_function from the raw values (which
  // softmax overwrites).
  void finish(Method m, double* raw, double* out) const {
    switch (m) {
      case Method::DecisionFunction:
        for (size_t k = 0; k < k_; ++k) out[k] = raw[k];
        return;
      case Method::Predict:
        if (numClasses_ == 0) {
          out[0] = link_ == Link::Log ? std::exp(raw[0]) : raw[0];
        } else if (k_ == 1) {
          // GradientBoosting: raw >= 0; HistGradientBoosting: raw > 0.
          out[0] = (hist_ ? raw[0] > 0 : raw[0] >= 0) ? 1 : 0;
        } else {
          out[0] = static_cast<double>(argmax(raw, k_));
        }
        return;
      case Method::PredictProba:
        if (proba_ == BoostProba::Softmax) {
          softmax(raw, k_);
          for (size_t k = 0; k < k_; ++k) out[k] = raw[k];
        } else {
          // HalfBinomialLoss / ExponentialLoss.predict_proba
          const double p = proba_ == BoostProba::Exponential ? expit(2 * raw[0]) : expit(raw[0]);
          out[1] = p;
          out[0] = 1 - out[1];
        }
        return;
      default:
        break;
    }
    fail(std::string("this model has no ") + methodName(m));
  }

  // The raw values before the first stage: "init", or the init estimator's
  // as sklearn's _init_raw_predictions computes them. `out` holds at least
  // max(k, classes) values.
  void start(const double* x, double* out) const {
    if (!init_) {
      for (size_t k = 0; k < k_; ++k) out[k] = start_[k];
      return;
    }
    if (initLink_ == InitLink::Identity) {
      init_->compute(Method::Predict, x, out);
      return;
    }
    std::vector<double> p(numClasses_);
    init_->compute(Method::PredictProba, x, p.data());
    // np.clip(p, eps, 1 - eps)
    for (double& v : p) v = std::fmin(std::fmax(v, DBL_EPSILON), 1 - DBL_EPSILON);
    if (initLink_ == InitLink::Logit) {
      out[0] = logit(p[1]);
    } else if (initLink_ == InitLink::HalfLogit) {
      out[0] = 0.5 * logit(p[1]);
    } else {
      // scipy's gmean: exp(mean(log p)); then log(p / gm).
      std::vector<double> logs(numClasses_);
      for (size_t k = 0; k < numClasses_; ++k) logs[k] = std::log(p[k]);
      const double gm = std::exp(numpySum(logs.data(), numClasses_) / static_cast<double>(numClasses_));
      for (size_t k = 0; k < numClasses_; ++k) out[k] = std::log(p[k] / gm);
    }
  }

  void raw(const double* x, double* out) const {
    start(x, out);
    // Every stage's trees in order, as addStage() adds them.
    trees_.forEachLeaf(x, [&](size_t t, size_t leaf) {
      const double v = trees_.value(t, leaf)[0];
      if (hist_) {
        out[t % k_] += v;
      } else {
        const double scaled = scale_ * v;
        out[t % k_] += scaled;
      }
    });
  }

  // Stage `st`'s trees added to the raw values.
  void addStage(const double* x, size_t st, double* out) const {
    for (size_t k = 0; k < k_; ++k) {
      const size_t t = st * k_ + k;
      const double v = trees_.value(t, trees_.leaf(t, x))[0];
      if (hist_) {
        out[k] += v;
      } else {
        const double scaled = scale_ * v;
        out[k] += scaled;
      }
    }
  }

  bool hist_;
  size_t numClasses_;  // 0 for a regressor
  size_t k_;           // trees per stage: 1, or one per class beyond two
  std::vector<double> start_;
  std::unique_ptr<Estimator> init_;  // GradientBoosting's init estimator, if any
  InitLink initLink_ = InitLink::Identity;
  double scale_ = 1;
  size_t stages_ = 0;
  BoostProba proba_ = BoostProba::None;
  Link link_ = Link::Identity;
  Trees trees_;
};

// ---------------------------------------------------------------------------
// IsolationForest
// ---------------------------------------------------------------------------

// Each tree's value is its depth term per node, (decision path length +
// average path length) - 1, as sklearn sums it. score_samples =
// -2 ** -(sum of depth terms / denominator); decision_function =
// score_samples - offset; predict = -1 where the decision is below 0, else 1.
class IsolationForest : public TreeModel {
 public:
  explicit IsolationForest(const StepInput& in) : TreeModel(in, true), trees_(1) {
    const Value& json = in.json;
    const size_t width = in.width();
    const std::string& path = in.path;
    denominator_ = number(json, "denominator", path);
    offset_ = number(json, "offset", path);
    const Value& list = array(json, "trees", path);
    if (list.size() == 0) fail("'" + path + "trees' must not be empty");
    const Value& features = member(json, "features", path);
    if (!features.isNull() && (features.type() != Value::Type::Array || features.size() != list.size())) {
      fail("'" + path + "features' must be null or one array of column indices per tree");
    }
    for (size_t t = 0; t < list.size(); ++t) {
      const std::string tp = path + "trees[" + std::to_string(t) + "]";
      if (features.isNull()) {
        trees_.add(list.at(t), tp, width);
        continue;
      }
      const Value& f = features.at(t);
      if (!f.isArray() || f.size() == 0) fail("'" + path + "features[" + std::to_string(t) + "]' must not be empty");
      std::vector<size_t> map(f.size());
      for (size_t j = 0; j < f.size(); ++j) {
        const double c = f.numberAt(j);
        if (c < 0 || c != std::floor(c) || c >= static_cast<double>(width)) {
          fail("'" + path + "features[" + std::to_string(t) + "][" + std::to_string(j) +
               "]' must be a column index below " + std::to_string(width));
        }
        map[j] = static_cast<size_t>(c);
      }
      trees_.add(list.at(t), tp, width, &map);
    }
  }

  bool isClassifier() const override { return false; }
  bool supports(Method m) const override {
    return m == Method::Predict || m == Method::DecisionFunction || m == Method::ScoreSamples;
  }
  size_t width(Method) const override { return 1; }

  void compute(Method m, const double* x, double* out) const override {
    double depths = 0;
    trees_.forEachLeaf(x, [&](size_t t, size_t leaf) { depths += trees_.value(t, leaf)[0]; });
    // For a single training sample, sklearn sets the ratio to 1.
    const double ratio = denominator_ != 0 ? depths / denominator_ : 1.0;
    const double score = -std::pow(2.0, -ratio);
    const double decision = score - offset_;
    if (m == Method::ScoreSamples) {
      out[0] = score;
    } else if (m == Method::DecisionFunction) {
      out[0] = decision;
    } else {
      out[0] = decision < 0 ? -1 : 1;
    }
  }

  double magnitude(const double*) const override { return 1; }

 private:
  Trees trees_;
  double denominator_ = 0;
  double offset_ = 0;
};

}  // namespace

namespace {

// RandomTreesEmbedding.transform: each tree's leaf for the row (input cast to
// float32, as the trees read it), one-hot encoded as one_hot_encoder_ does:
// "leaves" lists each tree's leaf ids in its categories_' order, and the
// output has a column per tree and leaf, tree after tree. A leaf no training
// row reached is an unknown category, which sklearn's encoder refuses.
class RandomTreesEmbedding : public Transformer {
 public:
  explicit RandomTreesEmbedding(const StepInput& in) : Transformer(in), trees_(0) {
    readTrees(in.json, in.path, in.width(), trees_);
    missing_ = boolean(in.json, "accepts_missing", in.path);
    infinite_ = boolean(in.json, "accepts_infinite", in.path);
    const Value& treeList = array(in.json, "trees", in.path);
    const Value& list = array(in.json, "leaves", in.path);
    if (list.size() != trees_.size()) fail("'" + in.path + "leaves' must have one entry per tree");
    for (size_t t = 0; t < trees_.size(); ++t) {
      const std::string path = in.path + "leaves[" + std::to_string(t) + "]";
      const size_t nodes = treeList.at(t).find("children_left")->size();
      const Value& lv = list.at(t);
      if (!lv.isArray() || lv.size() == 0) fail("'" + path + "' must be a non-empty list of node ids");
      const std::vector<double> ids = numberArray(lv, path);
      const size_t n = ids.size();
      std::vector<int64_t> leaves(n);
      for (size_t i = 0; i < n; ++i) {
        leaves[i] = wholeNumber(ids[i], path + "[" + std::to_string(i) + "]", 0, static_cast<int64_t>(nodes) - 1);
      }
      std::vector<int32_t> column(nodes, -1);
      for (size_t i = 0; i < n; ++i) {
        if (i > 0 && leaves[i] <= leaves[i - 1]) fail("'" + path + "' must be increasing");
        column[static_cast<size_t>(leaves[i])] = static_cast<int32_t>(outputNames_.size());
        outputNames_.push_back("randomtreesembedding_" + std::to_string(t) + "_" + std::to_string(leaves[i]));
      }
      columns_.push_back(std::move(column));
    }
    outputKinds_.assign(outputNames_.size(), ColumnKind::Number);
  }

  bool acceptsMissing() const override { return missing_; }
  bool acceptsInfinite() const override { return infinite_; }
  bool float32Input() const override { return true; }
  bool sparseOutput() const override { return true; }

  // apply: each tree's leaf node id.
  size_t applyWidth() const override { return trees_.size(); }
  void apply(const double* in, double* out) const override {
    const size_t w = inputWidth();
    std::vector<double> x(w);
    for (size_t j = 0; j < w; ++j) x[j] = toFloat32(in[j]);
    for (size_t t = 0; t < trees_.size(); ++t) out[t] = static_cast<double>(trees_.leaf(t, x.data()));
  }

  void transform(const double* in, double* out) const override {
    SparseRow row;
    transformToSparse(in, row);
    row.toDense(out);
  }

  void transformToSparse(const double* in, SparseRow& out) const override {
    const size_t w = inputWidth();
    std::vector<double> x(w);
    for (size_t j = 0; j < w; ++j) x[j] = toFloat32(in[j]);
    out.reset(outputWidth());
    for (size_t t = 0; t < trees_.size(); ++t) {
      const size_t leaf = trees_.leaf(t, x.data());
      const int32_t c = columns_[t][leaf];
      if (c < 0) {
        throw ValueError("the row reaches leaf " + std::to_string(leaf) + " of tree " + std::to_string(t) + " of " +
                         label() + ", which no training row reached (an unknown category to its encoder)");
      }
      out.index.push_back(static_cast<size_t>(c));
      out.value.push_back(1.0);
    }
  }

 private:
  Trees trees_;
  bool missing_ = false;
  bool infinite_ = false;
  std::vector<std::vector<int32_t>> columns_;  // per tree: node id -> output column, or -1
};

}  // namespace

std::unique_ptr<Transformer> makeRandomTreesEmbedding(const StepInput& in) {
  return std::make_unique<RandomTreesEmbedding>(in);
}

std::unique_ptr<Estimator> makeForestClassifier(const StepInput& in) {
  return std::make_unique<ForestClassifier>(in);
}

std::unique_ptr<Estimator> makeForestRegressor(const StepInput& in) {
  return std::make_unique<ForestRegressor>(in);
}

std::unique_ptr<Estimator> makeGradientBoostingClassifier(const StepInput& in) {
  return std::make_unique<Boosting>(in, in.numClasses, false);
}

std::unique_ptr<Estimator> makeGradientBoostingRegressor(const StepInput& in) {
  return std::make_unique<Boosting>(in, 0, false);
}

std::unique_ptr<Estimator> makeHistGradientBoostingClassifier(const StepInput& in) {
  return std::make_unique<Boosting>(in, in.numClasses, true);
}

std::unique_ptr<Estimator> makeHistGradientBoostingRegressor(const StepInput& in) {
  return std::make_unique<Boosting>(in, 0, true);
}

std::unique_ptr<Estimator> makeIsolationForest(const StepInput& in) {
  return std::make_unique<IsolationForest>(in);
}

}  // namespace learnkit

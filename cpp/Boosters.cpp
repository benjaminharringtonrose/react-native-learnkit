// XGBoost and LightGBM: XGBClassifier, XGBRegressor, LGBMClassifier,
// LGBMRegressor and (0.22) the rankers, from the library's own model. An XGBoost step carries the
// booster's JSON (Booster.save_raw("json"), trimmed by the exporter to the
// fields read here); a LightGBM step carries the model text
// (Booster.model_to_string()). Both are lowered into one node array.
//
// The loading and traversal come from react-native-forest. The arithmetic
// repeats each library's: XGBoost compares features as float32 with x < t,
// adds the leaves in float32 in tree order starting from its base margin,
// and transforms in float32 (expf; the softmax adds its terms in a double).
// LightGBM compares doubles with x <= t and computes in double.
//
// Every number read from the model that becomes an index or a count is
// checked before use: the model may come from a download.
//
// Core file: C++17.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "JsonValue.h"
#include "Params.h"
#include "Steps.h"

#if defined(__clang__)
#pragma clang fp contract(off)
#endif

namespace learnkit {

namespace {

using params::fail;

// How raw scores (margins) become predictions.
enum class Transform : uint8_t {
  Identity,
  Sigmoid,       // 1 / (1 + exp(-scale * x)), on every output
  Softmax,       // across outputs
  Exp,           // poisson, gamma, tweedie
  SignedSquare,  // LightGBM reg_sqrt: sign(x) * x^2
  Log1pExp,      // LightGBM cross_entropy_lambda: log(1 + exp(x))
};

namespace node_flags {
constexpr uint8_t kDefaultLeft = 1 << 0;   // missing values go left
constexpr uint8_t kCategorical = 1 << 1;   // categorical split
constexpr uint8_t kMissingNaN = 1 << 2;    // NaN is "missing" (else NaN counts as 0)
constexpr uint8_t kMissingZero = 1 << 3;   // |x| <= 1e-35 is "missing" (LightGBM zero_as_missing)
constexpr uint8_t kCatInSetLeft = 1 << 4;  // categories in the set go left (LightGBM); else right (XGBoost)
constexpr uint8_t kLeaf = 1 << 5;
// A leaf with more than one value, in Ensemble::leafData from catBegin
// (catWords values): an XGBoost multi-output tree's leaf vector, one value
// per output (kVectorLeaf); a LightGBM linear tree's model, its constant then
// (feature, coefficient) pairs (kLinearLeaf; value is the leaf's plain
// output, for a row with a NaN in one of the features).
constexpr uint8_t kVectorLeaf = 1 << 6;
constexpr uint8_t kLinearLeaf = 1 << 7;
}  // namespace node_flags

// Trees in depth-first pre-order: children always follow their parent.
struct Node {
  double value = 0;       // threshold, or a leaf's output
  int32_t feature = 0;    // split column; a leaf's number in the library
  int32_t left = -1;      // absolute node index
  int32_t right = -1;     // absolute node index
  uint32_t catBegin = 0;  // first word of the node's category bitset in catBits (a leaf's: in leafData)
  uint32_t catWords = 0;  // its length in 32-bit words (a leaf's: values in leafData)
  uint8_t flags = 0;
  bool isLeaf() const { return (flags & node_flags::kLeaf) != 0; }
};

constexpr double kZeroThreshold = 1e-35;

struct Ensemble {
  bool xgboost = true;  // XGBoost: float32, x < t; LightGBM: double, x <= t
  std::string objective;
  size_t numFeatures = 0;
  size_t numGroups = 1;  // outputs per row: classes for multiclass
  size_t treesPerIteration = 1;
  std::vector<double> baseMargin;  // per group (XGBoost: float32 values)
  Transform transform = Transform::Identity;
  double sigmoidScale = 1.0;
  bool averageOutput = false;  // LightGBM random forest
  // A classifier that predicts classes, not probabilities: XGBoost's
  // binary:hinge (class 1 when the margin is above 0) and multi:softmax (the
  // largest margin).
  bool classesOnly = false;
  // XGBoost's gblinear (0.22): no trees, a weight per feature per output and
  // a bias per output, weights[feature * numGroups + g] and
  // weights[numFeatures * numGroups + g].
  bool linear = false;
  std::vector<float> weights;

  std::vector<Node> nodes;
  std::vector<uint32_t> treeRoots;
  std::vector<uint32_t> treeGroups;
  std::vector<double> treeWeights;  // XGBoost DART; empty = all 1
  std::vector<uint32_t> catBits;
  std::vector<double> leafData;  // the leaves with several values (node_flags::kVectorLeaf, kLinearLeaf)

  size_t numTrees() const { return treeRoots.size(); }
};

// ---------------------------------------------------------------------------
// Checked conversions
// ---------------------------------------------------------------------------

int64_t whole(double v, const std::string& what, int64_t lo, int64_t hi) {
  if (!(v >= static_cast<double>(lo) && v <= static_cast<double>(hi)) || v != std::floor(v)) {
    fail(what + " must be a whole number from " + std::to_string(lo) + " to " + std::to_string(hi));
  }
  return static_cast<int64_t>(v);
}

int64_t parseWhole(const std::string& s, const std::string& what, int64_t lo, int64_t hi) {
  const char* p = s.c_str();
  char* end = nullptr;
  const double v = parseDouble(p, &end);
  if (end == p) fail(what + " must be a number");
  while (*end == ' ' || *end == '\t') ++end;
  if (*end) fail(what + " must be a number");
  return whole(v, what, lo, hi);
}

// A tree in the library's own numbering, before lowering.
struct SourceNode {
  bool leaf = false;
  int64_t feature = -1;  // a leaf's: its number in the library (apply's output)
  double value = 0;
  int64_t left = -1;  // source ids (their meaning depends on the loader)
  int64_t right = -1;
  uint8_t flags = 0;
  std::vector<uint32_t> bits;  // category bitset
  std::vector<double> extra;   // a leaf's values in leafData (kVectorLeaf, kLinearLeaf)
};

// A tree whose leaves hold a value for every output (XGBoost's
// multi_strategy="multi_output_tree"), in Ensemble::treeGroups.
constexpr uint32_t kAllGroups = std::numeric_limits<uint32_t>::max();

// Appends a tree in depth-first pre-order. `resolve(ref)` maps a child
// reference to an index in `src`, or -1 for a bad one.
template <typename Resolve>
void appendTree(Ensemble& m, const std::vector<SourceNode>& src, const std::string& where, Resolve&& resolve) {
  if (m.nodes.size() + src.size() > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
    fail(where + ": too many nodes");
  }
  const int32_t base = static_cast<int32_t>(m.nodes.size());
  m.treeRoots.push_back(static_cast<uint32_t>(base));
  struct Item {
    int64_t srcIdx;
    int32_t parentOut;
    bool isLeft;
  };
  std::vector<Item> stack{{0, -1, false}};
  size_t emitted = 0;
  while (!stack.empty()) {
    const Item it = stack.back();
    stack.pop_back();
    if (it.srcIdx < 0 || static_cast<size_t>(it.srcIdx) >= src.size())
      fail(where + " refers to a node it doesn't have");
    if (++emitted > src.size()) fail(where + " has a cycle");
    const SourceNode& s = src[static_cast<size_t>(it.srcIdx)];
    const int32_t outIdx = static_cast<int32_t>(m.nodes.size());
    if (it.parentOut >= 0) {
      Node& parent = m.nodes[static_cast<size_t>(it.parentOut)];
      (it.isLeft ? parent.left : parent.right) = outIdx;
    }
    Node n;
    n.value = s.value;
    if (s.leaf) {
      n.flags = node_flags::kLeaf | s.flags;
      n.left = outIdx;
      n.right = outIdx;
      n.feature = static_cast<int32_t>(s.feature);  // the leaf's number, below the node count
      if (!s.extra.empty()) {
        if (m.leafData.size() + s.extra.size() > std::numeric_limits<uint32_t>::max())
          fail(where + ": too many values");
        n.catBegin = static_cast<uint32_t>(m.leafData.size());
        n.catWords = static_cast<uint32_t>(s.extra.size());
        m.leafData.insert(m.leafData.end(), s.extra.begin(), s.extra.end());
      }
    } else {
      if (s.feature < 0 || static_cast<uint64_t>(s.feature) >= m.numFeatures) {
        fail(where + " splits on column " + std::to_string(s.feature) + ", but the step receives " +
             std::to_string(m.numFeatures));
      }
      n.feature = static_cast<int32_t>(s.feature);
      n.flags = s.flags;
      if (s.flags & node_flags::kCategorical) {
        n.catBegin = static_cast<uint32_t>(m.catBits.size());
        n.catWords = static_cast<uint32_t>(s.bits.size());
        m.catBits.insert(m.catBits.end(), s.bits.begin(), s.bits.end());
      }
    }
    m.nodes.push_back(n);
    if (!s.leaf) {
      // Right first, so the left subtree comes straight after its parent.
      stack.push_back({resolve(s.right), outIdx, false});
      stack.push_back({resolve(s.left), outIdx, true});
    }
  }
}

// At most 2^20 categories per split: a bitset of 32,768 words, and each
// word is backed by a number in the file.
constexpr double kMaxCategory = 1 << 20;

std::vector<uint32_t> bitsetFromCategories(const std::vector<double>& cats, const std::string& where) {
  std::vector<uint32_t> bits;
  for (double c : cats) {
    const uint32_t v = static_cast<uint32_t>(whole(c, where + " category", 0, static_cast<int64_t>(kMaxCategory)));
    const size_t word = v >> 5;
    if (word >= bits.size()) bits.resize(word + 1, 0);
    bits[word] |= 1u << (v & 31);
  }
  return bits;
}

// ---------------------------------------------------------------------------
// XGBoost
// ---------------------------------------------------------------------------

const Value& at(const Value& obj, const char* key, const std::string& path) {
  if (!obj.isObject()) fail("'" + path + "' must be an object");
  const Value* v = obj.find(key);
  if (!v) fail("the XGBoost model has no '" + path + "." + key + "'");
  return *v;
}

std::vector<double> numbersAt(const Value& obj, const char* key, const std::string& path) {
  const Value& v = at(obj, key, path);
  if (!v.isArray()) fail("'" + path + "." + key + "' must be an array of numbers");
  std::vector<double> out(v.size());
  for (size_t i = 0; i < out.size(); ++i) {
    if (v.type() == Value::Type::NumberArray) {
      out[i] = v.numberAt(i);
    } else if (v.at(i).isNumber()) {  // XGBoost before 3 writes default_left as true/false
      out[i] = v.at(i).number();
    } else {
      fail("'" + path + "." + key + "[" + std::to_string(i) + "]' must be a number");
    }
  }
  return out;
}

// "5E-1" (XGBoost < 3), "[5E-1]" or "[a,b,c]" (XGBoost >= 3), or a number.
std::vector<double> parseBaseScore(const Value& v, const std::string& path) {
  if (v.type() == Value::Type::Number) return {v.number()};
  if (!v.isString()) fail("'" + path + "' must be a string or a number");
  std::string s = v.string();
  for (char& c : s) {
    if (c == '[' || c == ']' || c == ',') c = ' ';
  }
  std::vector<double> out;
  const char* p = s.c_str();
  while (*p) {
    if (*p == ' ') {
      ++p;
      continue;
    }
    char* end = nullptr;
    const double d = parseDouble(p, &end);
    if (end == p || !std::isfinite(d)) fail("'" + path + "' must hold finite numbers (got '" + v.string() + "')");
    out.push_back(d);
    p = end;
  }
  if (out.empty()) fail("'" + path + "' is empty");
  return out;
}

// XGBoost's ObjFunction::ProbToMargin, in float32 as XGBoost computes it.
float probToMargin(const std::string& objective, float p, const std::string& path) {
  if (objective == "binary:logistic" || objective == "reg:logistic") {
    if (!(p > 0 && p < 1)) fail("'" + path + "' must be between 0 and 1 for " + objective);
    return -std::log(1.0f / p - 1.0f);
  }
  if (objective == "count:poisson" || objective == "reg:gamma" || objective == "reg:tweedie" ||
      objective == "survival:cox" || objective == "survival:aft") {
    if (!(p > 0)) fail("'" + path + "' must be positive for " + objective);
    return std::log(p);
  }
  return p;
}

Transform xgboostTransform(const std::string& objective) {
  if (objective == "binary:logistic" || objective == "reg:logistic") return Transform::Sigmoid;
  if (objective == "multi:softprob") return Transform::Softmax;
  if (objective == "count:poisson" || objective == "reg:gamma" || objective == "reg:tweedie" ||
      objective == "survival:cox" || objective == "survival:aft") {
    return Transform::Exp;
  }
  if (objective == "reg:squarederror" || objective == "reg:linear" || objective == "reg:squaredlogerror" ||
      objective == "reg:pseudohubererror" || objective == "reg:absoluteerror" || objective == "reg:quantileerror" ||
      objective == "binary:logitraw" || objective == "binary:hinge" || objective == "multi:softmax" ||
      objective == "rank:pairwise" || objective == "rank:ndcg" || objective == "rank:map") {
    return Transform::Identity;  // ranking scores, margins, and the classes-only classifiers' margins
  }
  throw UnsupportedError("XGBoost objective '" + objective + "' isn't supported");
}

// Lowers one tree; returns whether its leaves hold a value per output
// (multi_strategy="multi_output_tree": size_leaf_vector above 1, the leaf
// vectors in leaf_weights, a leaf's right_children its index there).
bool lowerXGBoostTree(Ensemble& m, const Value& tree, const std::string& path) {
  double leafSize = 1;
  if (const Value* tp = tree.isObject() ? tree.find("tree_param") : nullptr) {
    if (const Value* slv = tp->isObject() ? tp->find("size_leaf_vector") : nullptr) {
      if (slv->isString()) {
        leafSize = parseDouble(slv->string().c_str(), nullptr);
      } else if (slv->isNumber()) {
        leafSize = slv->number();
      }
    }
  }
  const bool vector = leafSize > 1;
  std::vector<double> leafWeights;
  if (vector) {
    if (leafSize != static_cast<double>(m.numGroups)) {
      fail("'" + path + "' has leaf vectors of " + std::to_string(leafSize) + " values, but the model has " +
           std::to_string(m.numGroups) + " outputs");
    }
    if (!tree.find("leaf_weights")) {
      fail("'" + path +
           "' is a multi-output tree without 'leaf_weights' (XGBoost 3 writes them; save the model "
           "with a newer XGBoost)");
    }
    leafWeights = numbersAt(tree, "leaf_weights", path);
    if (leafWeights.size() % m.numGroups != 0) fail("'" + path + ".leaf_weights' isn't whole leaf vectors");
  }
  const std::vector<double> left = numbersAt(tree, "left_children", path);
  const std::vector<double> right = numbersAt(tree, "right_children", path);
  const std::vector<double> feat = numbersAt(tree, "split_indices", path);
  const std::vector<double> cond = numbersAt(tree, "split_conditions", path);
  const std::vector<double> defLeft = numbersAt(tree, "default_left", path);
  const size_t n = left.size();
  if (n == 0) fail("'" + path + "' has no nodes");
  if (right.size() != n || feat.size() != n || cond.size() != n || defLeft.size() != n) {
    fail("'" + path + "' has node arrays of different lengths");
  }
  std::vector<double> splitType;
  if (tree.find("split_type")) splitType = numbersAt(tree, "split_type", path);
  if (!splitType.empty() && splitType.size() != n) fail("'" + path + ".split_type' has the wrong length");

  const int64_t maxId = static_cast<int64_t>(n) - 1;
  std::vector<SourceNode> src(n);
  for (size_t i = 0; i < n; ++i) {
    SourceNode& s = src[i];
    const std::string node = path + " node " + std::to_string(i);
    if (!std::isfinite(cond[i])) fail(node + ": split_conditions must be finite");
    if (left[i] < 0) {
      s.leaf = true;
      s.feature = static_cast<int64_t>(i);  // XGBoost numbers a leaf as a node
      // XGBoost keeps leaf values as float32.
      s.value = static_cast<double>(static_cast<float>(cond[i]));
      if (vector) {
        const int64_t leaves = static_cast<int64_t>(leafWeights.size() / m.numGroups);
        const size_t l = static_cast<size_t>(whole(right[i], node + " leaf index (right_children)", 0, leaves - 1));
        s.flags = node_flags::kVectorLeaf;
        for (size_t g = 0; g < m.numGroups; ++g) {
          const double w = leafWeights[l * m.numGroups + g];
          if (!std::isfinite(w)) fail(node + ": leaf_weights must be finite");
          s.extra.push_back(static_cast<double>(static_cast<float>(w)));
        }
      }
    } else {
      s.feature = whole(feat[i], node + " split_indices", 0, std::numeric_limits<int32_t>::max());
      s.value = static_cast<double>(static_cast<float>(cond[i]));
      s.left = whole(left[i], node + " left_children", 1, maxId);
      s.right = whole(right[i], node + " right_children", 1, maxId);
      s.flags = node_flags::kMissingNaN | (defLeft[i] != 0 ? node_flags::kDefaultLeft : 0);
    }
  }
  bool anyCategorical = false;
  for (size_t i = 0; i < splitType.size(); ++i) anyCategorical |= splitType[i] != 0 && !src[i].leaf;
  if (anyCategorical) {
    const std::vector<double> cats = numbersAt(tree, "categories", path);
    const std::vector<double> catNodes = numbersAt(tree, "categories_nodes", path);
    const std::vector<double> segs = numbersAt(tree, "categories_segments", path);
    const std::vector<double> sizes = numbersAt(tree, "categories_sizes", path);
    if (segs.size() != catNodes.size() || sizes.size() != catNodes.size()) {
      fail("'" + path + "' has category arrays of different lengths");
    }
    std::unordered_map<int64_t, size_t> nodeToCat;
    for (size_t k = 0; k < catNodes.size(); ++k) {
      nodeToCat[whole(catNodes[k], path + " categories_nodes", 0, maxId)] = k;
    }
    const int64_t total = static_cast<int64_t>(cats.size());
    for (size_t i = 0; i < n; ++i) {
      if (splitType[i] == 0 || src[i].leaf) continue;
      std::vector<double> nodeCats;
      const auto it = nodeToCat.find(static_cast<int64_t>(i));
      if (it != nodeToCat.end()) {
        const int64_t beg = whole(segs[it->second], path + " categories_segments", 0, total);
        const int64_t len = whole(sizes[it->second], path + " categories_sizes", 0, total - beg);
        nodeCats.assign(cats.begin() + beg, cats.begin() + beg + len);
      }
      src[i].flags |= node_flags::kCategorical;
      src[i].bits = bitsetFromCategories(nodeCats, path + " node " + std::to_string(i));
    }
  }
  appendTree(m, src, path, [](int64_t ref) { return ref; });
  return vector;
}

// The base margin of each output: base_score, kept by XGBoost in float32 and
// turned into a margin there.
void setBaseMargin(Ensemble& m, const Value& lmp, const std::string& lp) {
  std::vector<double> base =
      parseBaseScore(at(lmp, "base_score", lp + ".learner_model_param"), lp + ".learner_model_param.base_score");
  if (base.size() == 1) base.resize(m.numGroups, base[0]);
  if (base.size() != m.numGroups) fail("'" + lp + ".learner_model_param.base_score' must have one value per output");
  m.baseMargin.resize(m.numGroups);
  for (size_t g = 0; g < m.numGroups; ++g) {
    m.baseMargin[g] = static_cast<double>(
        probToMargin(m.objective, static_cast<float>(base[g]), lp + ".learner_model_param.base_score"));
  }
}

// gblinear (0.22): model.weights, (num_feature + 1) * outputs float32
// values, the biases last; the outputs are as many as the weights say,
// checked against num_class and num_target.
Ensemble loadXGBoostLinear(Ensemble& m, const Value& model, const std::string& mp, int64_t numClass,
                           int64_t numTarget, const Value& lmp, const std::string& lp) {
  const std::vector<double> w = numbersAt(model, "weights", mp);
  const size_t perOutput = m.numFeatures + 1;
  const size_t groups = static_cast<size_t>(std::max<int64_t>({numClass, numTarget, 1}));
  if (w.size() / perOutput != groups || w.size() % perOutput != 0) {
    fail("'" + mp + ".weights' must have (num_feature + 1) * " + std::to_string(groups) + " values; it has " +
         std::to_string(w.size()));
  }
  m.linear = true;
  m.numGroups = groups;
  m.weights.reserve(w.size());
  for (double v : w) {
    if (!std::isfinite(v)) fail("'" + mp + ".weights' must hold finite numbers");
    m.weights.push_back(static_cast<float>(v));
  }
  setBaseMargin(m, lmp, lp);
  m.treesPerIteration = 1;
  return m;
}

Ensemble loadXGBoost(const Value& doc, const std::string& path) {
  Ensemble m;
  m.xgboost = true;
  const Value& learner = at(doc, "learner", path);
  const std::string lp = path + ".learner";
  const Value& lmp = at(learner, "learner_model_param", lp);
  auto count = [&](const char* key, int64_t lo, int64_t hi) -> int64_t {
    const Value& v = at(lmp, key, lp + ".learner_model_param");
    const std::string name = "'" + lp + ".learner_model_param." + key + "'";
    if (v.isString()) return parseWhole(v.string(), name, lo, hi);
    if (v.type() != Value::Type::Number) fail(name + " must be a number");
    return whole(v.number(), name, lo, hi);
  };
  m.numFeatures = static_cast<size_t>(count("num_feature", 0, std::numeric_limits<int32_t>::max()));
  const int64_t numClass = count("num_class", 0, 1 << 20);
  int64_t numTarget = 1;
  if (lmp.isObject() && lmp.find("num_target")) numTarget = count("num_target", 1, 1 << 20);

  const Value& objective = at(learner, "objective", lp);
  const Value& objName = at(objective, "name", lp + ".objective");
  if (!objName.isString()) fail("'" + lp + ".objective.name' must be a string");
  m.objective = objName.string();
  m.transform = xgboostTransform(m.objective);
  m.classesOnly = m.objective == "binary:hinge" || m.objective == "multi:softmax";
  if (m.transform == Transform::Softmax && numClass < 2) fail("XGBoost multi:softprob needs num_class of 2 or more");

  const Value& gb = at(learner, "gradient_booster", lp);
  const std::string gp = lp + ".gradient_booster";
  const Value& gbName = at(gb, "name", gp);
  if (!gbName.isString()) fail("'" + gp + ".name' must be a string");
  const Value* model = nullptr;
  const Value* weightDrop = nullptr;
  std::string mp;
  if (gbName.string() == "gbtree") {
    model = &at(gb, "model", gp);
    mp = gp + ".model";
    weightDrop = model->find("weight_drop");  // XGBoost 3.4 and later keep DART weights here
  } else if (gbName.string() == "dart") {
    model = &at(at(gb, "gbtree", gp), "model", gp + ".gbtree");
    mp = gp + ".gbtree.model";
    weightDrop = gb.find("weight_drop");
  } else if (gbName.string() == "gblinear") {
    return loadXGBoostLinear(m, at(gb, "model", gp), gp + ".model", numClass, numTarget, lmp, lp);
  } else {
    throw UnsupportedError("XGBoost booster '" + gbName.string() + "' isn't supported (gbtree, dart and gblinear are)");
  }

  const Value& trees = at(*model, "trees", mp);
  if (trees.type() != Value::Type::Array || trees.size() == 0) fail("'" + mp + ".trees' must be a list of trees");
  const std::vector<double> treeInfo = numbersAt(*model, "tree_info", mp);
  if (treeInfo.size() != trees.size()) fail("'" + mp + ".tree_info' must have one entry per tree");

  // Outputs: one per class, per target, or one. Every output needs a tree,
  // or a value in a multi-output tree's leaf vectors, so a huge count can't
  // size an allocation the file doesn't back.
  const int64_t groups = std::max<int64_t>({numClass, numTarget, 1});
  const Value* firstLeaves = trees.size() > 0 && trees.at(0).isObject() ? trees.at(0).find("leaf_weights") : nullptr;
  const size_t backed = std::max(trees.size(), firstLeaves && firstLeaves->isArray() ? firstLeaves->size() : 0);
  if (static_cast<uint64_t>(groups) > backed) {
    fail("the XGBoost model has " + std::to_string(groups) + " outputs but " + std::to_string(trees.size()) + " trees");
  }
  m.numGroups = static_cast<size_t>(groups);
  setBaseMargin(m, lmp, lp);

  int64_t numParallel = 1;
  if (const Value* p = model->find("gbtree_model_param")) {
    if (const Value* np = p->isObject() ? p->find("num_parallel_tree") : nullptr) {
      const std::string name = "'" + mp + ".gbtree_model_param.num_parallel_tree'";
      numParallel = np->isString() ? parseWhole(np->string(), name, 1, 1 << 20) : whole(np->number(), name, 1, 1 << 20);
    }
  }
  m.treesPerIteration = static_cast<size_t>(groups * numParallel);

  size_t vectorTrees = 0;
  for (size_t t = 0; t < trees.size(); ++t) {
    const std::string tp = mp + ".trees[" + std::to_string(t) + "]";
    const bool vector = lowerXGBoostTree(m, trees.at(t), tp);
    const uint32_t group = static_cast<uint32_t>(whole(treeInfo[t], tp + " tree_info", 0, groups - 1));
    m.treeGroups.push_back(vector ? kAllGroups : group);
    if (vector) ++vectorTrees;
  }
  // Multi-output trees: one tree (per parallel tree) each round, for every
  // output.
  if (vectorTrees > 0) {
    if (vectorTrees != trees.size()) fail("'" + mp + ".trees' mixes multi-output trees with single-output ones");
    m.treesPerIteration = static_cast<size_t>(numParallel);
  }
  if (m.numTrees() % m.treesPerIteration != 0) m.treesPerIteration = m.numTrees();

  if (weightDrop) {
    if (!weightDrop->isArray()) fail("'weight_drop' must be an array of numbers");
    std::vector<double> w = weightDrop->numbers();
    if (!w.empty()) {
      if (w.size() != m.numTrees()) fail("'weight_drop' must have one weight per tree");
      for (double x : w) {
        if (!std::isfinite(x)) fail("'weight_drop' must hold finite numbers");
      }
      if (!std::all_of(w.begin(), w.end(), [](double x) { return x == 1.0; })) m.treeWeights = std::move(w);
    }
  }
  return m;
}

// ---------------------------------------------------------------------------
// LightGBM
// ---------------------------------------------------------------------------

struct KeyValues {
  std::unordered_map<std::string, std::string> values;
  std::vector<std::string> flags;  // lines without '=' (e.g. "average_output")

  const std::string* get(const std::string& k) const {
    const auto it = values.find(k);
    return it == values.end() ? nullptr : &it->second;
  }
  const std::string& require(const std::string& k, const std::string& where) const {
    const std::string* v = get(k);
    if (!v) fail("the LightGBM model has no '" + k + "' in " + where);
    return *v;
  }
};

std::vector<double> parseDoubles(const std::string& s, const std::string& what) {
  std::vector<double> out;
  const char* p = s.c_str();
  while (*p) {
    while (*p == ' ' || *p == '\t') ++p;
    if (!*p) break;
    char* end = nullptr;
    const double d = parseDouble(p, &end);
    if (end == p) fail("could not read a number in " + what);
    out.push_back(d);
    p = end;
  }
  return out;
}

std::vector<int64_t> parseInts(const std::string& s, const std::string& what, int64_t lo, int64_t hi) {
  std::vector<int64_t> out;
  for (double d : parseDoubles(s, what)) out.push_back(whole(d, what, lo, hi));
  return out;
}

std::vector<std::string> splitWords(const std::string& s) {
  std::vector<std::string> out;
  size_t i = 0;
  while (i < s.size()) {
    while (i < s.size() && (s[i] == ' ' || s[i] == '\t')) ++i;
    const size_t b = i;
    while (i < s.size() && s[i] != ' ' && s[i] != '\t') ++i;
    if (i > b) out.push_back(s.substr(b, i - b));
  }
  return out;
}

void lowerLightGBMTree(Ensemble& m, const KeyValues& kv, const std::string& where) {
  bool linear = false;
  if (const std::string* lin = kv.get("is_linear")) linear = parseWhole(*lin, where + " is_linear", 0, 1) != 0;
  const std::vector<double> leafValue = parseDoubles(kv.require("leaf_value", where), where + " leaf_value");
  const int64_t numLeaves =
      parseWhole(kv.require("num_leaves", where), where + " num_leaves", 1, static_cast<int64_t>(leafValue.size()));
  if (static_cast<size_t>(numLeaves) != leafValue.size()) fail(where + ": leaf_value must have num_leaves values");
  for (double v : leafValue) {
    if (!std::isfinite(v)) fail(where + ": leaf_value must be finite");
  }
  const int64_t numInternal = numLeaves - 1;
  std::vector<SourceNode> src(static_cast<size_t>(numInternal + numLeaves));
  for (int64_t l = 0; l < numLeaves; ++l) {
    SourceNode& s = src[static_cast<size_t>(numInternal + l)];
    s.leaf = true;
    s.feature = l;  // LightGBM numbers leaves on their own
    s.value = leafValue[static_cast<size_t>(l)];
  }
  if (linear) {
    // linear_tree=True: each leaf's model, leaf_const plus num_features
    // (feature, coefficient) pairs, the features and coefficients of every
    // leaf one after another.
    const std::vector<double> constant = parseDoubles(kv.require("leaf_const", where), where + " leaf_const");
    const std::vector<int64_t> counts =
        parseInts(kv.require("num_features", where), where + " num_features", 0, static_cast<int64_t>(m.numFeatures));
    if (constant.size() != leafValue.size() || counts.size() != leafValue.size()) {
      fail(where + ": leaf_const and num_features must have num_leaves values");
    }
    const std::string* featText = kv.get("leaf_features");
    const std::string* coeffText = kv.get("leaf_coeff");
    const std::vector<int64_t> features =
        featText ? parseInts(*featText, where + " leaf_features", 0, static_cast<int64_t>(m.numFeatures) - 1)
                 : std::vector<int64_t>();
    const std::vector<double> coeffs =
        coeffText ? parseDoubles(*coeffText, where + " leaf_coeff") : std::vector<double>();
    size_t total = 0;
    for (int64_t c : counts) total += static_cast<size_t>(c);
    if (features.size() != total || coeffs.size() != total) {
      fail(where + ": leaf_features and leaf_coeff must hold num_features values per leaf");
    }
    size_t at = 0;
    for (int64_t l = 0; l < numLeaves; ++l) {
      SourceNode& s = src[static_cast<size_t>(numInternal + l)];
      const double c = constant[static_cast<size_t>(l)];
      if (!std::isfinite(c)) fail(where + ": leaf_const must be finite");
      s.flags = node_flags::kLinearLeaf;
      s.extra.push_back(c);
      for (int64_t k = 0; k < counts[static_cast<size_t>(l)]; ++k, ++at) {
        if (!std::isfinite(coeffs[at])) fail(where + ": leaf_coeff must be finite");
        s.extra.push_back(static_cast<double>(features[at]));
        s.extra.push_back(coeffs[at]);
      }
    }
  }
  if (numInternal == 0) {
    appendTree(m, src, where, [](int64_t r) { return r; });
    return;
  }
  const size_t ni = static_cast<size_t>(numInternal);
  const std::vector<int64_t> feature =
      parseInts(kv.require("split_feature", where), where + " split_feature", 0, std::numeric_limits<int32_t>::max());
  const std::vector<double> threshold = parseDoubles(kv.require("threshold", where), where + " threshold");
  const std::vector<int64_t> decision = parseInts(kv.require("decision_type", where), where + " decision_type", 0, 255);
  // Children: a non-negative id is an internal node; -1 - l is leaf l.
  const std::vector<int64_t> left =
      parseInts(kv.require("left_child", where), where + " left_child", -numLeaves, numInternal - 1);
  const std::vector<int64_t> right =
      parseInts(kv.require("right_child", where), where + " right_child", -numLeaves, numInternal - 1);
  if (feature.size() != ni || threshold.size() != ni || decision.size() != ni || left.size() != ni ||
      right.size() != ni) {
    fail(where + ": the split arrays must have num_leaves - 1 values each");
  }
  std::vector<int64_t> catBoundaries, catThreshold;
  if (const std::string* nc = kv.get("num_cat")) {
    if (parseWhole(*nc, where + " num_cat", 0, numInternal) > 0) {
      catThreshold = parseInts(kv.require("cat_threshold", where), where + " cat_threshold", 0, 0xFFFFFFFFLL);
      catBoundaries = parseInts(kv.require("cat_boundaries", where), where + " cat_boundaries", 0,
                                static_cast<int64_t>(catThreshold.size()));
    }
  }
  for (size_t i = 0; i < ni; ++i) {
    SourceNode& s = src[i];
    s.feature = feature[i];
    s.left = left[i];
    s.right = right[i];
    const int64_t dt = decision[i];
    const bool categorical = (dt & 1) != 0;
    const bool defaultLeft = (dt & 2) != 0;
    const int missingType = static_cast<int>((dt >> 2) & 3);  // 0 none, 1 zero, 2 NaN
    if (defaultLeft) s.flags |= node_flags::kDefaultLeft;
    if (categorical) {
      s.flags |= node_flags::kCategorical | node_flags::kCatInSetLeft;
      const int64_t c =
          whole(threshold[i], where + " categorical threshold", 0, static_cast<int64_t>(catBoundaries.size()) - 2);
      const int64_t b = catBoundaries[static_cast<size_t>(c)];
      const int64_t e = catBoundaries[static_cast<size_t>(c + 1)];
      if (e < b) fail(where + ": cat_boundaries must not decrease");
      for (int64_t k = b; k < e; ++k) s.bits.push_back(static_cast<uint32_t>(catThreshold[static_cast<size_t>(k)]));
    } else {
      if (std::isnan(threshold[i])) fail(where + ": threshold must be a number");
      s.value = threshold[i];
      if (missingType == 2) {
        s.flags |= node_flags::kMissingNaN;
      } else if (missingType == 1) {
        s.flags |= node_flags::kMissingZero;
      }
    }
  }
  appendTree(m, src, where, [numInternal](int64_t ref) { return ref >= 0 ? ref : numInternal + (-1 - ref); });
}

void applyLightGBMObjective(Ensemble& m, const std::string& line) {
  const std::vector<std::string> words = splitWords(line);
  m.objective = words.empty() ? "" : words[0];
  bool sqrt = false;
  double sigmoid = 1.0;
  for (size_t i = 1; i < words.size(); ++i) {
    if (words[i] == "sqrt") sqrt = true;
    if (words[i].rfind("sigmoid:", 0) == 0) {
      sigmoid = parseDouble(words[i].c_str() + 8, nullptr);
      if (!std::isfinite(sigmoid)) fail("the LightGBM objective's sigmoid must be finite");
    }
  }
  const std::string& o = m.objective;
  if (o == "binary" || o == "multiclassova") {
    m.transform = Transform::Sigmoid;
    m.sigmoidScale = sigmoid;
  } else if (o == "multiclass") {
    m.transform = Transform::Softmax;
  } else if (o == "cross_entropy" || o == "xentropy") {
    m.transform = Transform::Sigmoid;
  } else if (o == "cross_entropy_lambda" || o == "xentlambda") {
    m.transform = Transform::Log1pExp;
  } else if (o == "poisson" || o == "gamma" || o == "tweedie") {
    m.transform = Transform::Exp;
  } else if (sqrt) {
    m.transform = Transform::SignedSquare;
  } else if (o == "regression" || o == "regression_l1" || o == "huber" || o == "fair" || o == "quantile" ||
             o == "mape" || o == "lambdarank" || o == "rank_xendcg") {
    m.transform = Transform::Identity;
  } else {
    throw UnsupportedError("LightGBM objective '" + o + "' isn't supported");
  }
}

Ensemble loadLightGBM(const std::string& text) {
  Ensemble m;
  m.xgboost = false;
  KeyValues header, tree;
  bool inTree = false, headerDone = false, sawEnd = false;
  std::string treeName;
  size_t treesSeen = 0;

  auto finishHeader = [&]() {
    if (headerDone) return;
    headerDone = true;
    const std::string* nc = header.get("num_class");
    // Each output needs a tree: checked once the trees are read.
    m.numGroups = nc ? static_cast<size_t>(parseWhole(*nc, "LightGBM num_class", 1, 1 << 20)) : 1;
    const std::string* tpi = header.get("num_tree_per_iteration");
    m.treesPerIteration =
        tpi ? static_cast<size_t>(parseWhole(*tpi, "LightGBM num_tree_per_iteration", 1, 1 << 20)) : m.numGroups;
    if (m.treesPerIteration != m.numGroups) fail("LightGBM num_tree_per_iteration must equal num_class");
    m.numFeatures =
        static_cast<size_t>(parseWhole(header.require("max_feature_idx", "the header"), "LightGBM max_feature_idx", -1,
                                       std::numeric_limits<int32_t>::max() - 1) +
                            1);
    applyLightGBMObjective(m, header.require("objective", "the header"));
    m.averageOutput = std::find(header.flags.begin(), header.flags.end(), "average_output") != header.flags.end();
  };
  auto finishTree = [&]() {
    if (!inTree) return;
    lowerLightGBMTree(m, tree, treeName);
    m.treeGroups.push_back(static_cast<uint32_t>(treesSeen % m.treesPerIteration));
    ++treesSeen;
    tree = KeyValues();
    inTree = false;
  };

  size_t pos = 0;
  while (pos < text.size()) {
    size_t eol = text.find('\n', pos);
    if (eol == std::string::npos) eol = text.size();
    size_t end = eol;
    if (end > pos && text[end - 1] == '\r') --end;
    const std::string_view line(text.data() + pos, end - pos);
    pos = eol + 1;
    if (line.empty()) continue;
    if (line == "end of trees") {
      finishHeader();
      finishTree();
      sawEnd = true;
      break;
    }
    if (line.rfind("Tree=", 0) == 0) {
      finishHeader();
      finishTree();
      inTree = true;
      treeName = "LightGBM tree " + std::string(line.substr(5));
      continue;
    }
    const size_t eq = line.find('=');
    KeyValues& target = inTree ? tree : header;
    if (eq == std::string_view::npos) {
      target.flags.emplace_back(line);
    } else {
      target.values[std::string(line.substr(0, eq))] = std::string(line.substr(eq + 1));
    }
  }
  finishHeader();
  if (!sawEnd) finishTree();
  if (m.numTrees() == 0) fail("the LightGBM model has no trees");
  // A non-zero multiple of num_class, so every output has a tree.
  if (m.numTrees() % m.treesPerIteration != 0) fail("the LightGBM model's tree count isn't a multiple of num_class");
  m.baseMargin.assign(m.numGroups, 0.0);
  return m;
}

// ---------------------------------------------------------------------------
// Prediction
// ---------------------------------------------------------------------------

bool bitsetContains(const uint32_t* bits, uint32_t words, double x) {
  // x >= 0 and finite here. LightGBM and XGBoost truncate to an integer.
  if (x >= 4294967296.0) return false;
  const uint32_t pos = static_cast<uint32_t>(x);
  const uint32_t word = pos >> 5;
  if (word >= words) return false;
  return (bits[word] >> (pos & 31)) & 1u;
}

// The next node from `n` for value x (float32-rounded for XGBoost).
int32_t step(const Node& n, double x, bool lessOrEqual, const uint32_t* catBits) {
  using namespace node_flags;
  const bool defaultLeft = (n.flags & kDefaultLeft) != 0;
  if (n.flags & kCategorical) {
    const bool inSetGoesLeft = (n.flags & kCatInSetLeft) != 0;
    if (std::isnan(x)) {
      if (inSetGoesLeft) return n.right;      // LightGBM: NaN goes right
      return defaultLeft ? n.left : n.right;  // XGBoost: NaN is missing
    }
    if (x < 0 || std::isinf(x)) {
      // LightGBM sends negative categories right; XGBoost counts an invalid
      // category as not in the set, which goes left.
      return inSetGoesLeft ? n.right : n.left;
    }
    const bool in = bitsetContains(catBits + n.catBegin, n.catWords, x);
    return (in == inSetGoesLeft) ? n.left : n.right;
  }
  if (std::isnan(x)) {
    if (n.flags & kMissingNaN) return defaultLeft ? n.left : n.right;
    x = 0.0;
  }
  if ((n.flags & kMissingZero) && x >= -kZeroThreshold && x <= kZeroThreshold) return defaultLeft ? n.left : n.right;
  if (lessOrEqual) return x <= n.value ? n.left : n.right;
  return x < n.value ? n.left : n.right;
}

// The leaf tree t sends row x to.
const Node& leafOf(const Ensemble& m, size_t t, const double* x) {
  const Node* nodes = m.nodes.data();
  const uint32_t* cats = m.catBits.data();
  const Node* n = nodes + m.treeRoots[t];
  while (!n->isLeaf()) {
    double v = x[n->feature];
    if (m.xgboost) v = static_cast<double>(static_cast<float>(v));
    n = nodes + step(*n, v, !m.xgboost, cats);
  }
  return *n;
}

// Whether every split is numeric, so that forEachLeaf() can walk the trees
// together.
bool numericOnly(const Ensemble& m) {
  for (const Node& n : m.nodes) {
    if (!n.isLeaf() && (n.flags & node_flags::kCategorical)) return false;
  }
  return m.numFeatures > 0;
}

// Calls f(t, leafOf(m, t, x)) for every tree, in order. With `together`
// (numericOnly()), 16 trees are walked at a time, a level of each per round,
// by step()'s rules written without branches: down one tree each step waits
// for the node before it to arrive from memory, and several trees' waits
// overlap. A tree at its leaf stays there (the masks), and the rounds end
// when all of them are.
template <typename F>
void forEachLeaf(const Ensemble& m, bool together, const double* x, F&& f) {
  const size_t n = m.numTrees();
  if (!together || n == 1) {
    for (size_t t = 0; t < n; ++t) f(t, leafOf(m, t, x));
    return;
  }
  using namespace node_flags;
  constexpr size_t kTogether = 16;
  const Node* nodes = m.nodes.data();
  const bool xgboost = m.xgboost;
  for (size_t first = 0; first < n; first += kTogether) {
    const size_t count = std::min(kTogether, n - first);
    int32_t at[kTogether];
    for (size_t i = 0; i < count; ++i) at[i] = static_cast<int32_t>(m.treeRoots[first + i]);
    for (;;) {
      int32_t done = -1;  // all ones while every tree seen this round is at a leaf
      for (size_t i = 0; i < count; ++i) {
        const Node& node = nodes[at[i]];
        const int32_t leaf = -static_cast<int32_t>((node.flags & kLeaf) != 0);  // all ones at a leaf
        // A leaf's `feature` is its number, not a column: column 0 is read
        // for it, and the result dropped.
        double v = x[node.feature & ~leaf];
        if (xgboost) v = static_cast<double>(static_cast<float>(v));
        const bool nan = v != v;
        const double z = nan ? 0.0 : v;  // NaN counts as 0 unless it is "missing"
        const bool missing = (nan & ((node.flags & kMissingNaN) != 0)) |
                             (((node.flags & kMissingZero) != 0) & (z >= -kZeroThreshold) & (z <= kZeroThreshold));
        const bool below = xgboost ? z < node.value : z <= node.value;
        const bool left = missing ? (node.flags & kDefaultLeft) != 0 : below;
        const int32_t next = node.right ^ ((node.left ^ node.right) & -static_cast<int32_t>(left));
        at[i] = (at[i] & leaf) | (next & ~leaf);
        done &= leaf;
      }
      if (done) break;
    }
    for (size_t i = 0; i < count; ++i) f(first + i, nodes[at[i]]);
  }
}

// A leaf's output for row x (its output for group g, for a multi-output
// tree). A LightGBM linear leaf: leaf_const plus each coefficient times its
// feature, in order, or the leaf's plain value when one of them is NaN
// (LightGBM's Tree::Predict).
double leafValue(const Ensemble& m, const Node& n, const double* x, size_t g = 0) {
  if (n.flags & node_flags::kVectorLeaf) return m.leafData[n.catBegin + g];
  if (!(n.flags & node_flags::kLinearLeaf)) return n.value;
  const double* d = m.leafData.data() + n.catBegin;
  double out = d[0];
  for (uint32_t k = 1; k + 1 < n.catWords; k += 2) {
    const double v = x[static_cast<size_t>(d[k])];
    if (std::isnan(v)) return n.value;
    out += d[k + 1] * v;
  }
  return out;
}

class Booster : public Estimator {
 public:
  ScoreKind scoreKind() const override { return ranker_ ? ScoreKind::None : ScoreKind::Default; }
  Booster(const StepInput& in, bool xgboost, size_t numClasses, bool ranker = false)
      : Estimator(in), numClasses_(numClasses), ranker_(ranker) {
    // "probabilities" (optional, 0.22): an XGBClassifier with binary:hinge or
    // multi:softmax offers predict_proba as the wrapper gives it. The
    // library's own file doesn't: XGBoost's predict gives classes.
    probabilities_ = in.json.find("probabilities") && params::boolean(in.json, "probabilities", in.path);
    // "missing" (optional, 0.22): XGBoost's missing value other than NaN. A
    // value equal to it in float32 is missing, as NaN still is.
    if (const Value* mv = in.json.find("missing"); mv && !mv->isNull()) {
      if (!xgboost) fail("'" + in.path + "missing' is for XGBoost models");
      const double v = params::number(in.json, "missing", in.path);
      if (std::isnan(v)) fail("'" + in.path + "missing' must be a number (NaN is always missing)");
      missing_ = static_cast<float>(v);
      hasMissing_ = true;
    }
    const Value& booster = params::member(in.json, "booster", in.path);
    const std::string path = in.path + "booster";
    // "sorted_quantiles" (optional, 0.23): whether reg:quantileerror's
    // several quantiles come out in rising order. XGBoost sorts them from
    // 3.4; a model from an older XGBoost predicts them as the trees give
    // them, and may cross. The exporter writes false for those; XGBoost's
    // own file says which version saved it.
    if (in.json.find("sorted_quantiles")) {
      if (!xgboost) fail("'" + in.path + "sorted_quantiles' is for XGBoost models");
      sortQuantiles_ = params::boolean(in.json, "sorted_quantiles", in.path);
    } else if (const Value* version = xgboost ? booster.find("version") : nullptr;
               version && version->isArray() && version->size() == 3) {
      const double major = version->numberAt(0), minor = version->numberAt(1);
      sortQuantiles_ = major > 3 || (major == 3 && minor >= 4);
    }
    if (xgboost) {
      m_ = loadXGBoost(booster, path);
    } else {
      if (!booster.isString()) fail("'" + path + "' must be the LightGBM model text");
      m_ = loadLightGBM(booster.string());
    }
    if (m_.numFeatures != in.width()) {
      fail("the " + std::string(xgboost ? "XGBoost" : "LightGBM") + " model takes " + std::to_string(m_.numFeatures) +
           " columns, but the step receives " + std::to_string(in.width()));
    }
    together_ = numericOnly(m_);
    if (!in.outputClasses.empty()) {
      // Multilabel (an XGBClassifier fitted on a 0/1 column per label): a
      // logistic output per label.
      labels_ = in.outputClasses.size();
      for (size_t c : in.outputClasses) {
        if (c != 2) fail(in.label + ": a multilabel model has the classes [0, 1] for each label");
      }
      if (m_.numGroups != labels_ || m_.transform != Transform::Sigmoid) {
        fail(in.label + ": a multilabel model needs a logistic output per label (" + std::to_string(labels_) +
             "); the model has " + std::to_string(m_.numGroups) + " outputs and objective '" + m_.objective + "'");
      }
    } else if (numClasses_ > 0) {
      const size_t expected = numClasses_ == 2 ? 1 : numClasses_;
      if (m_.numGroups != expected) {
        fail("the model has " + std::to_string(m_.numGroups) + " outputs, but " + std::to_string(numClasses_) +
             " classes need " + std::to_string(expected));
      }
      // binary:logitraw (0.22): XGBClassifier's [1 - margin, margin], class 1 above 0.5.
      const bool binary = numClasses_ == 2 && (m_.transform == Transform::Sigmoid || m_.classesOnly ||
                                               (xgboost && m_.objective == "binary:logitraw"));
      const bool multi = numClasses_ > 2 && (m_.transform == Transform::Softmax || m_.classesOnly ||
                                             (!xgboost && m_.objective == "multiclassova"));
      if (!binary && !multi) fail("objective '" + m_.objective + "' doesn't give classes");
    } else if (m_.transform == Transform::Softmax || m_.classesOnly) {
      fail("objective '" + m_.objective + "' is for classifiers");
    }
  }

  bool isClassifier() const override { return numClasses_ > 0 || labels_ > 0; }

  // The row with XGBoost's missing value as NaN (the row itself without one).
  const double* withMissing(const double* x, std::vector<double>& buffer) const {
    if (!hasMissing_) return x;
    buffer.assign(x, x + inputWidth());
    for (double& v : buffer) {
      if (static_cast<float>(v) == missing_) v = NAN;
    }
    return buffer.data();
  }
  bool acceptsMissing() const override { return true; }
  size_t iterations() const override { return m_.linear ? 0 : m_.numTrees() / m_.treesPerIteration; }
  // XGBoost's iteration_range, LightGBM's start_iteration and num_iteration:
  // the trees of rounds [begin, end). The base margin stays; a LightGBM
  // random forest averages over the rounds kept.
  void keepIterations(size_t begin, size_t end) override {
    const size_t first = begin * m_.treesPerIteration, last = end * m_.treesPerIteration;
    const auto slice = [&](auto& v) {
      if (v.empty()) return;
      v.erase(v.begin() + static_cast<std::ptrdiff_t>(last), v.end());
      v.erase(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(first));
    };
    slice(m_.treeRoots);
    slice(m_.treeGroups);
    slice(m_.treeWeights);
  }
  // Both libraries take infinities: x < t (or x <= t) sends +inf right.
  bool acceptsInfinite() const override { return true; }
  // decision_function: the raw scores (XGBoost's output_margin, LightGBM's
  // raw_score); apply: the leaf each tree reaches (XGBoost's apply,
  // LightGBM's pred_leaf).
  // binary:hinge and multi:softmax have predict_proba too when the file says
  // so (0.22, "probabilities"), as XGBClassifier gives it: [1 - class,
  // class], and scipy's softmax of the margins. gblinear has no leaves to
  // apply.
  bool supports(Method m) const override {
    return m == Method::Predict || m == Method::DecisionFunction || (m == Method::Apply && !m_.linear) ||
           ((numClasses_ > 0 || labels_ > 0) && (!m_.classesOnly || probabilities_) && m == Method::PredictProba);
  }
  size_t width(Method m) const override {
    switch (m) {
      case Method::PredictProba:
        return labels_ > 0 ? labels_ : numClasses_;  // multilabel: each label's probability
      case Method::DecisionFunction:
        return m_.numGroups;
      case Method::Predict:
        return numClasses_ > 0 ? 1 : m_.numGroups;  // a regressor: one value per target; multilabel: per label
      case Method::Apply:
        return m_.numTrees();
      default:
        return 1;
    }
  }

  void compute(Method method, const double* row, double* out) const override {
    std::vector<double> buffer;
    const double* x = withMissing(row, buffer);
    if (method == Method::Apply) {
      for (size_t t = 0; t < m_.numTrees(); ++t) out[t] = static_cast<double>(leafOf(m_, t, x).feature);
      return;
    }
    if (method == Method::DecisionFunction) {
      outputs(x, out, true);
      return;
    }
    std::vector<double> o(std::max<size_t>(m_.numGroups, 2));
    outputs(x, o.data());
    if (labels_ > 0) {
      // XGBClassifier: each label's probability; predict, 1 above 0.5.
      for (size_t k = 0; k < labels_; ++k) out[k] = method == Method::PredictProba ? o[k] : (o[k] > 0.5 ? 1 : 0);
      return;
    }
    if (numClasses_ == 0) {
      for (size_t g = 0; g < m_.numGroups; ++g) out[g] = o[g];
      return;
    }
    if (m_.classesOnly && method == Method::PredictProba) {  // o holds the margins
      if (numClasses_ == 2) {
        const double p = o[0] > 0 ? 1 : 0;  // binary:hinge's prediction, expanded as XGBClassifier does
        out[0] = 1 - p;
        out[1] = p;
      } else {
        scipySoftmax(o.data(), out);
      }
      return;
    }
    if (m_.classesOnly) {  // o holds the margins
      if (numClasses_ == 2) {
        out[0] = o[0] > 0 ? 1 : 0;  // binary:hinge
      } else {
        size_t best = 0;  // multi:softmax: the largest margin, the first on a tie
        for (size_t k = 1; k < numClasses_; ++k) {
          if (o[k] > o[best]) best = k;
        }
        out[0] = static_cast<double>(best);
      }
      return;
    }
    if (numClasses_ == 2) {
      const double p = o[0];
      // [1 - p, p]: in float32 for XGBoost (its output is float32).
      const double q = m_.xgboost ? static_cast<double>(1.0f - static_cast<float>(p)) : 1.0 - p;
      if (method == Method::PredictProba) {
        out[0] = q;
        out[1] = p;
      } else if (m_.xgboost) {
        out[0] = p > 0.5 ? 1 : 0;  // XGBClassifier.predict
      } else {
        out[0] = p > q ? 1 : 0;  // np.argmax of [1 - p, p]
      }
      return;
    }
    if (method == Method::PredictProba) {
      for (size_t k = 0; k < numClasses_; ++k) out[k] = o[k];
    } else {
      size_t best = 0;
      for (size_t k = 1; k < numClasses_; ++k) {
        if (o[k] > o[best]) best = k;
      }
      out[0] = static_cast<double>(best);
    }
  }

  bool predictScores(const double* row, std::vector<double>& out) const override {
    std::vector<double> buffer;
    const double* x = withMissing(row, buffer);
    if (numClasses_ == 0) return false;  // a regressor, or multilabel
    std::vector<double> o(std::max<size_t>(m_.numGroups, 2));
    outputs(x, o.data());
    if (numClasses_ == 2) {
      out.assign(1, m_.classesOnly ? o[0] : o[0] - 0.5);
    } else {
      out.assign(o.begin(), o.begin() + static_cast<std::ptrdiff_t>(numClasses_));
    }
    return true;
  }

  // XGBoost's builds differ from each other: its base margin (logf) and
  // transforms (expf) use the platform's float32 libm, whose results differ
  // by an ulp between Apple's, glibc's and Emscripten's, and its Linux build
  // sums a multi-output tree's leaves a float32 step apart from the macOS
  // one. So an XGBoost margin is XGBoost's within two float32 steps at the
  // row's magnitude (as the library tests allow), and an output after the
  // transform within that error carried through it (at most twice it,
  // relative, for a softmax) plus two steps of its own.
  void alignOutput(Method method, const double* row, const double* expected, double* actual) const override {
    std::vector<double> buffer;
    const double* x = withMissing(row, buffer);
    if (!m_.xgboost) return;
    const bool margin = method == Method::DecisionFunction || (method == Method::Predict && numClasses_ == 0 &&
                                                               labels_ == 0 && m_.transform == Transform::Identity);
    const bool transformed =
        (method == Method::PredictProba && (!m_.classesOnly || numClasses_ > 2)) ||
        (method == Method::Predict && numClasses_ == 0 && labels_ == 0 && m_.transform != Transform::Identity);
    if (!margin && !transformed) return;
    const float scale = static_cast<float>(termSum(x));
    const double step =
        static_cast<double>(std::nextafter(scale, std::numeric_limits<float>::infinity()) - scale);  // one ulp
    const size_t n = width(method);
    for (size_t k = 0; k < n; ++k) {
      const double e = expected[k], a = actual[k];
      if (!std::isfinite(e) || !std::isfinite(a)) continue;
      const double size = std::max(std::fabs(e), std::fabs(a));
      const double allowed = margin ? 2 * step : size * (4 * step + 0x1p-22);
      if (std::fabs(e - a) <= allowed) actual[k] = e;
    }
  }

  double magnitude(const double* row) const override {
    std::vector<double> buffer;
    const double* x = withMissing(row, buffer);
    const double largest = termSum(x);
    if (!m_.xgboost || m_.treeWeights.empty()) return largest;
    // XGBoost DART: XGBoost's own builds differ by up to one float32 rounding
    // (2^-24 of the sum) per tree, fused multiply-add or not. As a scale for
    // the 1e-12 term of the parity rule, that's this much.
    return largest * static_cast<double>(m_.numTrees()) * (0x1p-24 / 1e-12);
  }

 private:
  // |base margin| + sum |leaf| over the leaves row x reaches, the largest
  // over outputs.
  double termSum(const double* x) const {
    std::vector<double> s(m_.numGroups);
    for (size_t g = 0; g < m_.numGroups; ++g) s[g] = std::fabs(m_.baseMargin[g]);
    if (m_.linear) {
      const size_t groups = m_.numGroups;
      for (size_t g = 0; g < groups; ++g) {
        s[g] += std::fabs(static_cast<double>(m_.weights[m_.numFeatures * groups + g]));
        for (size_t f = 0; f < m_.numFeatures; ++f) {
          if (std::isnan(x[f])) continue;
          s[g] += std::fabs(static_cast<double>(static_cast<float>(x[f])) * m_.weights[f * groups + g]);
        }
      }
    }
    forEachLeaf(m_, together_, x, [&](size_t t, const Node& leaf) {
      const uint32_t group = m_.treeGroups[t];
      for (size_t g = group == kAllGroups ? 0 : group; g < (group == kAllGroups ? m_.numGroups : group + 1u); ++g) {
        double v = leafValue(m_, leaf, x, g);
        if (!m_.treeWeights.empty()) v *= m_.treeWeights[t];
        s[g] += std::fabs(v);
      }
    });
    return *std::max_element(s.begin(), s.end());
  }

  // The library's prediction for row x: one value per output; with `raw`,
  // the scores before the objective's transform.
  void outputs(const double* x, double* out, bool raw = false) const {
    const size_t groups = m_.numGroups;
    if (m_.xgboost) {
      float margin[kMaxStack];
      std::vector<float> heap;
      float* acc = groups <= kMaxStack ? margin : (heap.resize(groups), heap.data());
      for (size_t g = 0; g < groups; ++g) acc[g] = static_cast<float>(m_.baseMargin[g]);
      if (m_.linear) {
        // gblinear's Pred: psum = bias + base margin, then psum += x * w over
        // the features present (NaN is missing), in feature order, in float32.
        for (size_t g = 0; g < groups; ++g) {
          float psum = m_.weights[m_.numFeatures * groups + g] + acc[g];
          for (size_t f = 0; f < m_.numFeatures; ++f) {
            if (std::isnan(x[f])) continue;
            const float term = static_cast<float>(x[f]) * m_.weights[f * groups + g];
            psum += term;
          }
          acc[g] = psum;
        }
      }
      forEachLeaf(m_, together_, x, [&](size_t t, const Node& leaf) {
        const uint32_t group = m_.treeGroups[t];
        // A multi-output tree adds its leaf vector, a value to each output.
        const size_t first = group == kAllGroups ? 0 : group;
        const size_t last = group == kAllGroups ? groups : first + 1;
        for (size_t g = first; g < last; ++g) {
          const float v =
              static_cast<float>(group == kAllGroups ? m_.leafData[leaf.catBegin + g] : leafValue(m_, leaf, x));
          float& a = acc[g];
          if (m_.treeWeights.empty()) {
            a += v;
          } else {
            // DART: a += leaf * weight in float32, as XGBoost's source has it
            // (and its x86-64 builds compute it). Its arm64 builds fuse the two
            // into one rounding, so magnitude() allows for that.
            const float w = static_cast<float>(m_.treeWeights[t]);
            const float weighted = v * w;
            a += weighted;
          }
        }
      });
      if (raw) {
        for (size_t g = 0; g < groups; ++g) out[g] = static_cast<double>(acc[g]);
      } else {
        transformXGBoost(acc, out);
        // Several quantiles are predicted in order, so they can't cross.
        if (groups > 1 && sortQuantiles_ && m_.objective == "reg:quantileerror") std::sort(out, out + groups);
      }
      return;
    }
    for (size_t g = 0; g < groups; ++g) out[g] = 0;
    forEachLeaf(m_, together_, x, [&](size_t t, const Node& leaf) { out[m_.treeGroups[t]] += leafValue(m_, leaf, x); });
    if (m_.averageOutput && !raw) {  // raw_score is the sum, even for a random forest
      // Whole iterations: the tree count is a multiple of treesPerIteration.
      const double iterations = static_cast<double>(m_.numTrees() / m_.treesPerIteration);
      for (size_t g = 0; g < groups; ++g) out[g] /= iterations;
    }
    if (!raw) transformLightGBM(out);
  }

  // scipy.special.softmax of float32 margins, as XGBClassifier.predict_proba
  // gives it for multi:softmax: exp(x - max) in float32, their float32 sum
  // in order (numpy's for a short row), each divided by it.
  void scipySoftmax(const double* o, double* out) const {
    const size_t n = numClasses_;
    float top = static_cast<float>(o[0]);
    for (size_t k = 1; k < n; ++k) top = std::max(top, static_cast<float>(o[k]));
    std::vector<float> e(n);
    float sum = 0;
    for (size_t k = 0; k < n; ++k) {
      e[k] = std::exp(static_cast<float>(o[k]) - top);
      sum += e[k];
    }
    for (size_t k = 0; k < n; ++k) out[k] = static_cast<double>(e[k] / sum);
  }

  // XGBoost's PredTransform, in float32.
  void transformXGBoost(float* m, double* out) const {
    const size_t groups = m_.numGroups;
    switch (m_.transform) {
      case Transform::Sigmoid:
        for (size_t g = 0; g < groups; ++g) out[g] = static_cast<double>(1.0f / (1.0f + std::exp(-m[g])));
        return;
      case Transform::Softmax: {
        // common::Softmax: the sum of the terms is kept in a double.
        float wmax = m[0];
        for (size_t g = 1; g < groups; ++g) wmax = std::fmax(m[g], wmax);
        double wsum = 0;
        for (size_t g = 0; g < groups; ++g) {
          m[g] = std::exp(m[g] - wmax);
          wsum += static_cast<double>(m[g]);
        }
        for (size_t g = 0; g < groups; ++g) out[g] = static_cast<double>(m[g] / static_cast<float>(wsum));
        return;
      }
      case Transform::Exp:
        for (size_t g = 0; g < groups; ++g) out[g] = static_cast<double>(std::exp(m[g]));
        return;
      default:
        for (size_t g = 0; g < groups; ++g) out[g] = static_cast<double>(m[g]);
        return;
    }
  }

  // LightGBM's ConvertOutput, in double.
  void transformLightGBM(double* o) const {
    const size_t groups = m_.numGroups;
    switch (m_.transform) {
      case Transform::Identity:
        return;
      case Transform::Sigmoid:
        for (size_t g = 0; g < groups; ++g) o[g] = 1.0 / (1.0 + std::exp(-m_.sigmoidScale * o[g]));
        return;
      case Transform::Softmax: {
        double wmax = o[0];
        for (size_t g = 1; g < groups; ++g) wmax = std::max(wmax, o[g]);
        double wsum = 0;
        for (size_t g = 0; g < groups; ++g) {
          o[g] = std::exp(o[g] - wmax);
          wsum += o[g];
        }
        for (size_t g = 0; g < groups; ++g) o[g] /= wsum;
        return;
      }
      case Transform::Exp:
        for (size_t g = 0; g < groups; ++g) o[g] = std::exp(o[g]);
        return;
      case Transform::SignedSquare:
        for (size_t g = 0; g < groups; ++g) o[g] = (o[g] < 0 ? -1.0 : 1.0) * o[g] * o[g];
        return;
      case Transform::Log1pExp:
        for (size_t g = 0; g < groups; ++g) {
          const double x = o[g];
          o[g] = x > 0 ? x + std::log1p(std::exp(-x)) : std::log1p(std::exp(x));
        }
        return;
    }
  }

  static constexpr size_t kMaxStack = 64;
  size_t numClasses_;  // 0 for a regressor and a multilabel classifier
  bool ranker_;        // XGBRanker, LGBMRanker: no score
  bool probabilities_ = false;
  bool hasMissing_ = false;
  float missing_ = 0;  // "missing"
  bool sortQuantiles_ = true;  // "sorted_quantiles"
  size_t labels_ = 0;  // a multilabel classifier's labels
  Ensemble m_;
  bool together_ = false;  // numericOnly(m_)
};

}  // namespace

// ---------------------------------------------------------------------------
// A library's own model file as a learnkit document
// ---------------------------------------------------------------------------

namespace {

// Names made up for a model saved without them, at most this many: a name
// takes memory that nothing else in such a file backs.
constexpr size_t kMaxUnnamedFeatures = 1 << 16;

std::vector<std::string> madeUpNames(int64_t count, const char* prefix, const std::string& library) {
  if (static_cast<uint64_t>(count) > kMaxUnnamedFeatures) {
    fail("the " + library + " model has " + std::to_string(count) + " features and no feature names; learnkit names " +
         "at most " + std::to_string(kMaxUnnamedFeatures) + " (export it with learnkit-export instead)");
  }
  std::vector<std::string> names;
  for (int64_t i = 0; i < count; ++i) names.push_back(prefix + std::to_string(i));
  return names;
}

Value text(const std::string& s) {
  return Value(s);
}

void put(Value& obj, const char* key, Value v) {
  obj.mutableObject().emplace_back(key, std::move(v));
}

// The document learnkit-export would write for the model alone, with no
// sample: one booster step, inputs named as the library names them.
// `probabilities`: a classifier offers predict_proba; `targets`: a
// regressor's outputs per row.
Value boosterDocument(const char* type, size_t numClasses, bool probabilities, size_t targets,
                      const std::vector<std::string>& names, Value booster, Value metadata, bool leaves = true) {
  Value doc = Value::makeObject();
  put(doc, "format", text("learnkit"));
  put(doc, "schema_version", Value(1.0));
  put(doc, "exporter_version", text(""));
  put(doc, "sklearn_version", text(""));
  put(doc, "metadata", std::move(metadata));
  Value features = Value::makeArray();
  for (const std::string& name : names) {
    Value f = Value::makeObject();
    put(f, "name", text(name));
    put(f, "type", text("number"));
    features.mutableArray().push_back(std::move(f));
  }
  Value input = Value::makeObject();
  put(input, "features", std::move(features));
  put(doc, "input", std::move(input));
  Value step = Value::makeObject();
  put(step, "type", text(type));
  put(step, "booster", std::move(booster));
  Value steps = Value::makeArray();
  steps.mutableArray().push_back(std::move(step));
  put(doc, "steps", std::move(steps));
  Value output = Value::makeObject();
  Value methods = Value::makeArray();
  methods.mutableArray().push_back(text("predict"));
  if (numClasses > 0) {
    put(output, "task", text("classification"));
    std::vector<double> classes;
    for (size_t k = 0; k < numClasses; ++k) classes.push_back(static_cast<double>(k));
    put(output, "classes", Value::makeNumberArray(std::move(classes)));
    if (probabilities) methods.mutableArray().push_back(text("predict_proba"));
  } else {
    put(output, "task", text("regression"));
    if (targets > 1) put(output, "targets", Value(static_cast<double>(targets)));
  }
  methods.mutableArray().push_back(text("decision_function"));
  if (leaves) methods.mutableArray().push_back(text("apply"));
  put(output, "methods", std::move(methods));
  put(doc, "output", std::move(output));
  return doc;
}

}  // namespace

Value xgboostDocument(Value booster) {
  const std::string path = "XGBoost model";
  const Value& learner = at(booster, "learner", path);
  const Value& lmp = at(learner, "learner_model_param", path + ".learner");
  const auto count = [&](const char* key, int64_t lo, int64_t hi) -> int64_t {
    const Value& v = at(lmp, key, path + ".learner.learner_model_param");
    const std::string name = std::string("XGBoost learner_model_param.") + key;
    if (v.isString()) return parseWhole(v.string(), name, lo, hi);
    if (v.type() != Value::Type::Number) fail(name + " must be a number");
    return whole(v.number(), name, lo, hi);
  };
  const int64_t numFeatures = count("num_feature", 1, std::numeric_limits<int32_t>::max());
  const int64_t numClass = count("num_class", 0, 1 << 16);
  int64_t numTarget = 1;
  if (lmp.isObject() && lmp.find("num_target")) numTarget = count("num_target", 1, 1 << 16);
  const Value& objective = at(at(learner, "objective", path + ".learner"), "name", path + ".learner.objective");
  if (!objective.isString()) fail("XGBoost objective.name must be a string");
  const std::string& name = objective.string();
  // As XGBClassifier: binary:* has two classes, multi:* num_class; but
  // binary:logitraw predicts the margin itself, as a regressor would.
  size_t numClasses = 0;
  if (name.rfind("binary:", 0) == 0 && name != "binary:logitraw") {
    numClasses = 2;
  } else if (name.rfind("multi:", 0) == 0) {
    if (numClass < 2) fail("XGBoost objective '" + name + "' needs num_class of 2 or more");
    numClasses = static_cast<size_t>(numClass);
  }
  std::vector<std::string> names;
  const Value* given = learner.find("feature_names");
  if (given && given->isArray() && given->size() > 0) {
    if (given->size() != static_cast<size_t>(numFeatures)) {
      fail("the XGBoost model has " + std::to_string(given->size()) + " feature_names for " +
           std::to_string(numFeatures) + " features");
    }
    for (size_t i = 0; i < given->size(); ++i) {
      if (given->type() != Value::Type::Array || !given->at(i).isString())
        fail("XGBoost feature_names must be strings");
      names.push_back(given->at(i).string());
    }
  } else {
    names = madeUpNames(numFeatures, "f", "XGBoost");  // XGBoost's own names: f0, f1, ...
  }
  Value metadata = Value::makeObject();
  put(metadata, "library", text("xgboost"));
  if (const Value* version = booster.find("version"); version && version->isArray() && version->size() == 3) {
    std::string v;
    for (size_t i = 0; i < 3; ++i) {
      v += (i ? "." : "") + std::to_string(whole(version->numberAt(i), "XGBoost version", 0, 1 << 20));
    }
    put(metadata, "library_version", text(v));
  }
  put(metadata, "objective", text(name));
  const bool probabilities = name != "binary:hinge" && name != "multi:softmax";
  const Value* gb = learner.find("gradient_booster");
  const Value* gbName = gb && gb->isObject() ? gb->find("name") : nullptr;
  const bool leaves = !(gbName && gbName->isString() && gbName->string() == "gblinear");
  return boosterDocument(numClasses ? "XGBClassifier" : "XGBRegressor", numClasses, probabilities,
                         static_cast<size_t>(numTarget), names, std::move(booster), std::move(metadata), leaves);
}

Value lightgbmDocument(std::string model) {
  std::string objective, numClass, maxFeature, featureNames;
  bool sawObjective = false, sawMaxFeature = false, sawNames = false;
  size_t pos = 0;
  while (pos < model.size()) {
    size_t eol = model.find('\n', pos);
    if (eol == std::string::npos) eol = model.size();
    size_t end = eol;
    if (end > pos && model[end - 1] == '\r') --end;
    const std::string_view line(model.data() + pos, end - pos);
    pos = eol + 1;
    if (line.rfind("Tree=", 0) == 0 || line == "end of trees") break;
    const size_t eq = line.find('=');
    if (eq == std::string_view::npos) continue;
    const std::string_view key = line.substr(0, eq);
    const std::string value(line.substr(eq + 1));
    if (key == "objective") {
      objective = value;
      sawObjective = true;
    } else if (key == "num_class") {
      numClass = value;
    } else if (key == "max_feature_idx") {
      maxFeature = value;
      sawMaxFeature = true;
    } else if (key == "feature_names") {
      featureNames = value;
      sawNames = true;
    }
  }
  if (!sawObjective) fail("the LightGBM model has no objective line");
  if (!sawMaxFeature) fail("the LightGBM model has no max_feature_idx line");
  const int64_t numFeatures =
      parseWhole(maxFeature, "LightGBM max_feature_idx", 0, std::numeric_limits<int32_t>::max() - 1) + 1;
  const std::string first = objective.substr(0, objective.find(' '));
  // As LGBMClassifier: binary has two classes, multiclass(ova) num_class.
  size_t numClasses = 0;
  if (first == "binary") {
    numClasses = 2;
  } else if (first == "multiclass" || first == "multiclassova" || first == "softmax" || first == "ova" ||
             first == "multiclass_ova" || first == "one_vs_all") {
    numClasses = static_cast<size_t>(parseWhole(numClass.empty() ? "0" : numClass, "LightGBM num_class", 2, 1 << 16));
  }
  std::vector<std::string> names;
  if (sawNames) {
    size_t i = 0;
    while (i <= featureNames.size()) {
      size_t j = featureNames.find(' ', i);
      if (j == std::string::npos) j = featureNames.size();
      names.push_back(featureNames.substr(i, j - i));
      i = j + 1;
    }
    if (names.size() != static_cast<size_t>(numFeatures)) {
      fail("the LightGBM model has " + std::to_string(names.size()) + " feature_names for " +
           std::to_string(numFeatures) + " features");
    }
  } else {
    names = madeUpNames(numFeatures, "Column_", "LightGBM");  // LightGBM's own names
  }
  Value metadata = Value::makeObject();
  put(metadata, "library", text("lightgbm"));
  put(metadata, "objective", text(first));
  return boosterDocument(numClasses ? "LGBMClassifier" : "LGBMRegressor", numClasses, true, 1, names,
                         Value(std::move(model)), std::move(metadata));
}

std::unique_ptr<Estimator> makeXGBClassifier(const StepInput& in) {
  return std::make_unique<Booster>(in, true, in.numClasses);
}

std::unique_ptr<Estimator> makeXGBRegressor(const StepInput& in) {
  return std::make_unique<Booster>(in, true, 0);
}

std::unique_ptr<Estimator> makeLGBMClassifier(const StepInput& in) {
  return std::make_unique<Booster>(in, false, in.numClasses);
}

std::unique_ptr<Estimator> makeLGBMRegressor(const StepInput& in) {
  return std::make_unique<Booster>(in, false, 0);
}

std::unique_ptr<Estimator> makeXGBRanker(const StepInput& in) {
  return std::make_unique<Booster>(in, true, 0, true);
}

std::unique_ptr<Estimator> makeLGBMRanker(const StepInput& in) {
  return std::make_unique<Booster>(in, false, 0, true);
}

}  // namespace learnkit

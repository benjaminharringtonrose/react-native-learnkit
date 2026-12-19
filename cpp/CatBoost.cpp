// CatBoost: CatBoostClassifier, CatBoostRegressor and (0.22) CatBoostRanker,
// whose predict is the raw score, from the library's own
// JSON model (save_model(format="json")), trimmed by the exporter to the
// fields read here.
//
// The arithmetic repeats CatBoost's evaluator (catboost/libs/model): a row
// is binarized first, each feature to the number of its borders the value
// is above (float32, x > border), and every split tests one of those
// numbers. A categorical feature is hashed as CatBoost hashes it
// (CityHash64 of the string, its low 32 bits; a whole number as its decimal
// digits) and reaches the trees as a one-hot test on the hash or through
// CTRs: a statistic of the training rows looked up by a hash of the feature
// combination, computed in float32. The leaves are added in double in tree
// order, then scaled and shifted (scale_and_bias).
//
// Every number read from the model that becomes an index or a count is
// checked before use: the model may come from a download.
//
// Core file: C++17.
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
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

using params::fail;

// ---------------------------------------------------------------------------
// CityHash64, version 1.0 (Geoff Pike and Jyrki Alakuijala, Google; MIT
// licence), as in CatBoost's util/digest/city.cpp: later CityHash versions
// give other values.
// ---------------------------------------------------------------------------

constexpr uint64_t kCity0 = 0xc3a5c85c97cb3127ULL;
constexpr uint64_t kCity1 = 0xb492b66fbe98f273ULL;
constexpr uint64_t kCity2 = 0x9ae16a3b2f90404fULL;
constexpr uint64_t kCity3 = 0xc949d7c7509e6557ULL;

uint64_t load64(const char* p) {
  uint64_t v = 0;
  for (int i = 7; i >= 0; --i) v = (v << 8) | static_cast<unsigned char>(p[i]);
  return v;
}

uint64_t load32(const char* p) {
  uint64_t v = 0;
  for (int i = 3; i >= 0; --i) v = (v << 8) | static_cast<unsigned char>(p[i]);
  return v;
}

uint64_t rotate(uint64_t v, int shift) {
  return shift == 0 ? v : ((v >> shift) | (v << (64 - shift)));
}

uint64_t shiftMix(uint64_t v) {
  return v ^ (v >> 47);
}

uint64_t hashLen16(uint64_t u, uint64_t v) {
  const uint64_t mul = 0x9ddfea08eb382d69ULL;
  uint64_t a = (u ^ v) * mul;
  a ^= (a >> 47);
  uint64_t b = (v ^ a) * mul;
  b ^= (b >> 47);
  return b * mul;
}

uint64_t hashLen0to16(const char* s, size_t len) {
  if (len > 8) {
    const uint64_t a = load64(s);
    const uint64_t b = load64(s + len - 8);
    return hashLen16(a, rotate(b + len, static_cast<int>(len))) ^ b;
  }
  if (len >= 4) {
    const uint64_t a = load32(s);
    return hashLen16(len + (a << 3), load32(s + len - 4));
  }
  if (len > 0) {
    const uint8_t a = static_cast<uint8_t>(s[0]);
    const uint8_t b = static_cast<uint8_t>(s[len >> 1]);
    const uint8_t c = static_cast<uint8_t>(s[len - 1]);
    const uint32_t y = static_cast<uint32_t>(a) + (static_cast<uint32_t>(b) << 8);
    const uint32_t z = static_cast<uint32_t>(len) + (static_cast<uint32_t>(c) << 2);
    return shiftMix(y * kCity2 ^ z * kCity3) * kCity2;
  }
  return kCity2;
}

uint64_t hashLen17to32(const char* s, size_t len) {
  const uint64_t a = load64(s) * kCity1;
  const uint64_t b = load64(s + 8);
  const uint64_t c = load64(s + len - 8) * kCity2;
  const uint64_t d = load64(s + len - 16) * kCity0;
  return hashLen16(rotate(a - b, 43) + rotate(c, 30) + d, a + rotate(b ^ kCity3, 20) - c + len);
}

std::pair<uint64_t, uint64_t> weakHashLen32WithSeeds(uint64_t w, uint64_t x, uint64_t y, uint64_t z, uint64_t a,
                                                     uint64_t b) {
  a += w;
  b = rotate(b + a + z, 21);
  const uint64_t c = a;
  a += x;
  a += y;
  b += rotate(a, 44);
  return {a + z, b + c};
}

std::pair<uint64_t, uint64_t> weakHashLen32WithSeeds(const char* s, uint64_t a, uint64_t b) {
  return weakHashLen32WithSeeds(load64(s), load64(s + 8), load64(s + 16), load64(s + 24), a, b);
}

uint64_t hashLen33to64(const char* s, size_t len) {
  uint64_t z = load64(s + 24);
  uint64_t a = load64(s) + (len + load64(s + len - 16)) * kCity0;
  uint64_t b = rotate(a + z, 52);
  uint64_t c = rotate(a, 37);
  a += load64(s + 8);
  c += rotate(a, 7);
  a += load64(s + 16);
  const uint64_t vf = a + z;
  const uint64_t vs = b + rotate(a, 31) + c;
  a = load64(s + 16) + load64(s + len - 32);
  z = load64(s + len - 8);
  b = rotate(a + z, 52);
  c = rotate(a, 37);
  a += load64(s + len - 24);
  c += rotate(a, 7);
  a += load64(s + len - 16);
  const uint64_t wf = a + z;
  const uint64_t ws = b + rotate(a, 31) + c;
  const uint64_t r = shiftMix((vf + ws) * kCity2 + (wf + vs) * kCity0);
  return shiftMix(r * kCity0 + vs) * kCity2;
}

uint64_t cityHash64(const char* s, size_t len) {
  if (len <= 32) return len <= 16 ? hashLen0to16(s, len) : hashLen17to32(s, len);
  if (len <= 64) return hashLen33to64(s, len);
  uint64_t x = load64(s);
  uint64_t y = load64(s + len - 16) ^ kCity1;
  uint64_t z = load64(s + len - 56) ^ kCity0;
  std::pair<uint64_t, uint64_t> v = weakHashLen32WithSeeds(s + len - 64, len, y);
  std::pair<uint64_t, uint64_t> w = weakHashLen32WithSeeds(s + len - 32, len * kCity1, kCity0);
  z += shiftMix(v.second) * kCity1;
  x = rotate(z + x, 39) * kCity1;
  y = rotate(y, 33) * kCity1;
  len = (len - 1) & ~static_cast<size_t>(63);
  do {
    x = rotate(x + y + v.first + load64(s + 16), 37) * kCity1;
    y = rotate(y + v.second + load64(s + 48), 42) * kCity1;
    x ^= w.second;
    y ^= v.first;
    z = rotate(z ^ w.first, 33);
    v = weakHashLen32WithSeeds(s, v.second * kCity1, x + w.first);
    w = weakHashLen32WithSeeds(s + 32, z + w.second, y);
    std::swap(z, x);
    s += 64;
    len -= 64;
  } while (len != 0);
  return hashLen16(hashLen16(v.first, w.first) + shiftMix(y) * kCity1 + z, hashLen16(v.second, w.second) + x);
}

// CatBoost's CalcCatFeatureHash.
uint32_t categoryHash(const char* s, size_t len) {
  return static_cast<uint32_t>(cityHash64(s, len) & 0xffffffffULL);
}

// CatBoost's CalcHash (catboost/libs/model/hash.h): how a feature
// combination's parts are folded into the hash its CTR table is keyed by.
uint64_t foldHash(uint64_t a, uint64_t b) {
  constexpr uint64_t magic = 0x4906ba494954cb65ULL;
  return magic * (a + magic * b);
}

// ---------------------------------------------------------------------------
// The model
// ---------------------------------------------------------------------------

// How raw scores become predictions.
enum class Transform : uint8_t {
  Identity,
  Exp,          // Poisson, Tweedie: exp(raw)
  Sigmoid,      // Logloss, CrossEntropy: one score, the second class's probability
  Softmax,      // MultiClass
  SigmoidEach,  // MultiClassOneVsAll: each class's own sigmoid
  Uncertainty,  // RMSEWithUncertainty (0.22): [raw mean, exp(2 * raw)], the mean and the variance
};

enum class CtrType : uint8_t { Borders, Buckets, BinarizedTargetMeanValue, FloatTargetMeanValue, Counter, FeatureFreq };

// One test on a row's binarized features: bins[bin] >= threshold, or
// bins[bin] == threshold for a one-hot feature.
struct Test {
  uint32_t bin = 0;
  uint32_t threshold = 0;
  uint32_t equal = 0;
};

inline uint32_t passes(const Test& t, const uint32_t* bins) {
  const uint32_t b = bins[t.bin];
  return static_cast<uint32_t>(b >= t.threshold) & (static_cast<uint32_t>(b == t.threshold) | (t.equal ^ 1u));
}

struct FloatFeature {
  size_t column = 0;
  int64_t index = 0;           // CatBoost's number for it among the float features
  std::vector<float> borders;  // ascending
  bool nanAbove = false;       // NaN counts as above every border (nan_mode Max); else below
};

struct CatFeature {
  size_t column = 0;
  int64_t index = 0;            // CatBoost's number for it among the categorical features
  bool number = false;          // the column holds whole numbers, hashed as their digits
  std::vector<int32_t> values;  // one-hot: the hashes the trees test for
  uint32_t bin = 0;             // one-hot: its binarized feature
};

// The parts of a feature combination, in the order CatBoost hashes them:
// the categorical features' hashes, then tests on float features, then on
// one-hot values.
struct Projection {
  std::vector<uint32_t> cats;  // positions in cats_
  std::vector<Test> tests;
};

bool sameProjection(const Projection& a, const Projection& b) {
  if (a.cats != b.cats || a.tests.size() != b.tests.size()) return false;
  for (size_t i = 0; i < a.tests.size(); ++i) {
    if (a.tests[i].bin != b.tests[i].bin || a.tests[i].threshold != b.tests[i].threshold ||
        a.tests[i].equal != b.tests[i].equal) {
      return false;
    }
  }
  return true;
}

// A CTR's table: what the training rows gave for each combination hash.
struct Table {
  CtrType type = CtrType::Borders;
  std::unordered_map<uint64_t, uint32_t> index;  // hash -> entry
  size_t classes = 0;                            // counts per entry (Borders, Buckets)
  std::vector<int32_t> counts;  // per entry: `classes` counts, or one (Counter, FeatureFreq, the means' count)
  std::vector<float> sums;      // the mean types: per entry
  int32_t denominator = 0;      // Counter, FeatureFreq
};

struct Ctr {
  uint32_t projection = 0;
  uint32_t table = 0;
  int32_t targetBorder = 0;
  float priorNum = 0, priorDenom = 1, shift = 0, scale = 1;
  std::vector<float> borders;  // ascending
  uint32_t bin = 0;

  // TModelCtr::Calc, in float32.
  float calc(float inClass, float total) const {
    const float ctr = (inClass + priorNum) / (total + priorDenom);
    return (ctr + shift) * scale;
  }
};

// A tree. Oblivious (symmetric): `count` tests, test i giving bit i of the
// leaf's number. Otherwise `count` nodes from `first`.
struct Tree {
  uint32_t first = 0;
  uint32_t count = 0;
  size_t leaves = 0;  // its first leaf value
};

// A node of a non-symmetric tree: a split (right when its test passes), or
// a leaf (left < 0) with its number in the tree.
struct Node {
  Test test;
  int32_t left = -1;
  int32_t right = -1;
  uint32_t leaf = 0;
};

// Space for a row's binarized features and hashes: on the stack for a model
// with few of them.
template <typename T, size_t N>
class RowBuffer {
 public:
  explicit RowBuffer(size_t n) {
    if (n > N) {
      heap_.resize(n);
      data_ = heap_.data();
    }
  }
  T* data() { return data_; }
  T& operator[](size_t i) { return data_[i]; }

 private:
  T local_[N];
  std::vector<T> heap_;
  T* data_ = local_;
};

float float32(double d, const std::string& name) {
  if (!(std::fabs(d) <= static_cast<double>(FLT_MAX))) fail("'" + name + "' must be a finite float32 number");
  return static_cast<float>(d);
}

float floatAt(const Value& obj, const char* key, const std::string& path) {
  return float32(params::number(obj, key, path), path + key);
}

int64_t wholeAt(const Value& obj, const char* key, const std::string& path, int64_t lo, int64_t hi) {
  return params::wholeNumber(params::number(obj, key, path), path + key, lo, hi);
}

// `v` as a list of numbers ("name" in messages); an empty array is one.
std::vector<double> numbersOf(const Value& v, const std::string& name) {
  if (!v.isArray()) fail("'" + name + "' must be an array of numbers");
  if (v.size() == 0) return {};
  return params::numberArray(v, name);
}

// Ascending float32 borders, none NaN.
std::vector<float> bordersOf(const Value& obj, const std::string& path) {
  const Value* v = obj.find("borders");
  if (!v || v->isNull()) return {};
  const std::vector<double> d = numbersOf(*v, path + "borders");
  std::vector<float> out(d.size());
  for (size_t i = 0; i < d.size(); ++i) {
    out[i] = float32(d[i], path + "borders[" + std::to_string(i) + "]");
    if (i > 0 && !(out[i] > out[i - 1])) fail("'" + path + "borders' must be ascending");
  }
  return out;
}

uint64_t parseHash(const Value& v, const std::string& name) {
  if (!v.isString()) fail("'" + name + "' must be a hash: a whole number as a string");
  const std::string& s = v.string();
  if (s.empty() || s.size() > 20) fail("'" + name + "' must be a hash: a whole number as a string");
  uint64_t out = 0;
  for (char c : s) {
    if (c < '0' || c > '9') fail("'" + name + "' must be a hash: a whole number as a string");
    const uint64_t digit = static_cast<uint64_t>(c - '0');
    if (out > (std::numeric_limits<uint64_t>::max() - digit) / 10) fail("'" + name + "' is too large for a hash");
    out = out * 10 + digit;
  }
  return out;
}

CtrType ctrTypeOf(const std::string& s, const std::string& name) {
  if (s == "Borders") return CtrType::Borders;
  if (s == "Buckets") return CtrType::Buckets;
  if (s == "BinarizedTargetMeanValue") return CtrType::BinarizedTargetMeanValue;
  if (s == "FloatTargetMeanValue") return CtrType::FloatTargetMeanValue;
  if (s == "Counter") return CtrType::Counter;
  if (s == "FeatureFreq") return CtrType::FeatureFreq;
  fail("'" + name + "' is '" + s + "', which isn't a CTR type this runtime knows");
}

constexpr int64_t kInt32Min = std::numeric_limits<int32_t>::min();
constexpr int64_t kInt32Max = std::numeric_limits<int32_t>::max();
constexpr size_t kMaxDepth = 24;  // of an oblivious tree: CatBoost's own limit is 16

// CatBoostRanker's losses (0.22). Its predict is the raw score for each.
constexpr const char* kRankingLosses =
    "YetiRank, YetiRankPairwise, PairLogit, PairLogitPairwise, QueryRMSE, QuerySoftMax, LambdaMart, StochasticRank";

bool rankingLoss(const std::string& loss) {
  for (const char* name : {"YetiRank", "YetiRankPairwise", "PairLogit", "PairLogitPairwise", "QueryRMSE",
                           "QuerySoftMax", "LambdaMart", "StochasticRank"}) {
    if (loss == name) return true;
  }
  return false;
}

class CatBoost : public Estimator {
 public:
  // A ranker has no score: CatBoostRanker.score is NDCG over query groups;
  // nor has RMSEWithUncertainty, whose second output isn't a target.
  ScoreKind scoreKind() const override {
    return ranker_ || transform_ == Transform::Uncertainty ? ScoreKind::None : ScoreKind::Default;
  }
  CatBoost(const StepInput& in, bool classifier, bool ranker = false)
      : Estimator(in), strings_(in.strings), numClasses_(classifier ? in.numClasses : 0), ranker_(ranker) {
    loss_ = params::string(in.json, "loss", in.path);
    transform_ = transformOf(classifier, ranker, in.path);
    const Value& model = params::member(in.json, "model", in.path);
    if (!model.isObject()) fail("'" + in.path + "model' must be the CatBoost model, an object");
    load(model, in.path + "model.", in);
    if (transform_ == Transform::Uncertainty && dim_ != 2) {
      fail("the CatBoost model has " + std::to_string(dim_) + " output" + (dim_ == 1 ? "" : "s") +
           " with loss 'RMSEWithUncertainty', which has 2 (the mean and the log of the spread)");
    }

    if (classifier && multilabel()) {
      // MultiLogloss, MultiCrossEntropy (0.22): a 0/1 label per output, a
      // logistic score each.
      labels_ = in.outputClasses.size();
      for (size_t c : in.outputClasses) {
        if (c != 2) fail(in.label + ": a multilabel model has the classes [0, 1] for each label");
      }
      if (labels_ == 0 || dim_ != labels_) {
        fail("the CatBoost model has " + std::to_string(dim_) + " output" + (dim_ == 1 ? "" : "s") + " with loss '" +
             loss_ + "', but the file lists " + std::to_string(labels_) + " labels");
      }
      numClasses_ = 0;
    } else if (classifier) {
      if (!in.outputClasses.empty()) fail(in.label + ": a CatBoost classifier has one output");
      const bool single = transform_ == Transform::Sigmoid;
      if (single ? (dim_ != 1 || numClasses_ != 2) : dim_ != numClasses_) {
        fail("the CatBoost model has " + std::to_string(dim_) + " output" + (dim_ == 1 ? "" : "s") + " with loss '" +
             loss_ + "', but the file lists " + std::to_string(numClasses_) + " classes");
      }
      // "probability_threshold" (optional, 0.22): set_probability_threshold.
      // CatBoost's predict compares the raw score with its logit.
      if (in.json.find("probability_threshold")) {
        const double t = params::number(in.json, "probability_threshold", in.path);
        if (!single || !(t > 0 && t < 1)) {
          fail("'" + in.path + "probability_threshold' must be between 0 and 1, for a model with one score");
        }
        threshold_ = std::log(t / (1 - t));
      }
    }
    // The hashes of the strings known so far, so that a row with one of
    // them isn't hashed again.
    known_.resize(in.strings.size());
    for (size_t i = 0; i < known_.size(); ++i) {
      const std::string& s = in.strings.text(static_cast<double>(i));
      known_[i] = categoryHash(s.data(), s.size());
    }
  }

  bool isClassifier() const override { return numClasses_ > 0 || labels_ > 0; }
  // A float feature's NaN goes where the model's nan_mode sends it; a
  // category has no missing value (categories() refuses it).
  bool acceptsMissing() const override { return true; }
  bool acceptsInfinite() const override { return true; }
  bool acceptsStrings() const override { return true; }

  size_t iterations() const override { return trees_.size(); }
  // CatBoost's ntree_start and ntree_end: the trees [begin, end). As
  // CatBoost, the bias is added only when the range starts at the first
  // tree; the scale always applies.
  void keepIterations(size_t begin, size_t end) override {
    trees_.erase(trees_.begin() + static_cast<std::ptrdiff_t>(end), trees_.end());
    trees_.erase(trees_.begin(), trees_.begin() + static_cast<std::ptrdiff_t>(begin));
    if (begin > 0) biased_ = false;
  }

  // decision_function: the raw scores (prediction_type="RawFormulaVal");
  // apply: the leaf each tree reaches (calc_leaf_indexes), for symmetric
  // trees only: CatBoost's JSON doesn't keep its numbers for the leaves of
  // the others.
  bool supports(Method m) const override {
    return m == Method::Predict || m == Method::DecisionFunction || (oblivious_ && m == Method::Apply) ||
           (numClasses_ > 0 && (m == Method::PredictProba || m == Method::PredictLogProba)) ||
           (labels_ > 0 && (m == Method::PredictProba || m == Method::PredictLogProba));
  }

  size_t width(Method m) const override {
    switch (m) {
      case Method::PredictProba:
      case Method::PredictLogProba:
        return labels_ > 0 ? labels_ : numClasses_;  // multilabel: each label's probability
      case Method::DecisionFunction:
        return dim_;
      case Method::Predict:
        return numClasses_ > 0 ? 1 : dim_;  // multilabel: each label
      case Method::Apply:
        return trees_.size();
      default:
        return 1;
    }
  }

  void compute(Method method, const double* x, double* out) const override {
    RowBuffer<uint32_t, 96> bins(numBins_);
    binarize(x, bins.data());
    if (method == Method::Apply) {
      for (size_t t = 0; t < trees_.size(); ++t) out[t] = static_cast<double>(leafOf(trees_[t], bins.data()));
      return;
    }
    if (method == Method::DecisionFunction || (method == Method::Predict && transform_ == Transform::Identity)) {
      raw(bins.data(), out);
      return;
    }
    RowBuffer<double, 16> scores(dim_);
    double* s = scores.data();
    raw(bins.data(), s);
    if (method == Method::Predict && labels_ > 0) {
      for (size_t k = 0; k < labels_; ++k) out[k] = s[k] > 0 ? 1 : 0;  // a probability above 0.5
      return;
    }
    if (method == Method::Predict && numClasses_ > 0) {
      if (transform_ == Transform::Sigmoid) {
        out[0] = s[0] > threshold_ ? 1 : 0;  // a probability above the threshold (0.5: a score above 0)
        return;
      }
      size_t best = 0;  // the largest score, the first on a tie
      for (size_t k = 1; k < dim_; ++k) {
        if (s[k] > s[best]) best = k;
      }
      out[0] = static_cast<double>(best);
      return;
    }
    if (method == Method::PredictLogProba) {
      // CatBoost's own (prediction_type="LogProbability"), not the log of
      // the probabilities: CalcLogSigmoid and CalcLogSoftmax.
      if (transform_ == Transform::Sigmoid) {
        out[0] = -std::log(1. + std::exp(s[0]));
        out[1] = -std::log(1. + std::exp(-s[0]));
      } else if (transform_ == Transform::SigmoidEach) {
        for (size_t k = 0; k < dim_; ++k) out[k] = -std::log(1. + std::exp(-s[k]));
      } else {
        double largest = s[0];
        for (size_t k = 1; k < dim_; ++k) largest = std::max(largest, s[k]);
        double sum = 0;
        for (size_t k = 0; k < dim_; ++k) sum += std::exp(s[k] - largest);
        const double logSum = std::log(sum);
        for (size_t k = 0; k < dim_; ++k) out[k] = s[k] - largest - logSum;
      }
      return;
    }
    switch (transform_) {
      case Transform::Exp:
        for (size_t k = 0; k < dim_; ++k) out[k] = std::exp(s[k]);
        break;
      case Transform::Uncertainty:
        out[0] = s[0];
        out[1] = std::exp(2 * s[1]);
        break;
      case Transform::Sigmoid: {
        const double p = 1. / (1. + std::exp(-s[0]));
        out[0] = 1. - p;
        out[1] = p;
        break;
      }
      case Transform::SigmoidEach:
        for (size_t k = 0; k < dim_; ++k) out[k] = 1. / (1. + std::exp(-s[k]));
        break;
      case Transform::Softmax: {
        // CatBoost's CalcSoftmax.
        double largest = s[0];
        for (size_t k = 1; k < dim_; ++k) largest = std::max(largest, s[k]);
        double sum = 0;
        for (size_t k = 0; k < dim_; ++k) {
          out[k] = std::exp(s[k] - largest);
          sum += out[k];
        }
        for (size_t k = 0; k < dim_; ++k) out[k] /= sum;
        break;
      }
      case Transform::Identity:
        for (size_t k = 0; k < dim_; ++k) out[k] = s[k];
        break;
    }
  }

  // |bias| + |scale| * the sum of |leaf| over the leaves row x reaches, the
  // largest over outputs.
  double magnitude(const double* x) const override {
    RowBuffer<uint32_t, 96> bins(numBins_);
    binarize(x, bins.data());
    RowBuffer<double, 16> sums(dim_);
    for (size_t k = 0; k < dim_; ++k) sums[k] = 0;
    for (const Tree& t : trees_) {
      const double* leaf = &leaves_[t.leaves + leafOf(t, bins.data()) * dim_];
      for (size_t k = 0; k < dim_; ++k) sums[k] += std::fabs(leaf[k]);
    }
    double largest = 0;
    for (size_t k = 0; k < dim_; ++k) {
      largest = std::max(largest, (biased_ ? std::fabs(bias_[k]) : 0.0) + std::fabs(scale_) * sums[k]);
    }
    return largest;
  }

 private:
  Transform transformOf(bool classifier, bool ranker, const std::string& path) const {
    // predict is the raw score (0.22: Cox, SurvivalAft, RMSPE,
    // MultiRMSEWithMissingValues too).
    static const char* const kPlain[] = {"RMSE",      "MAE",           "Quantile",
                                         "LogLinQuantile", "MAPE",     "Lq",
                                         "Huber",     "Expectile",     "LogCosh",
                                         "MultiRMSE", "MultiQuantile", "Cox",
                                         "SurvivalAft", "RMSPE",       "MultiRMSEWithMissingValues"};
    if (classifier) {
      if (loss_ == "Logloss" || loss_ == "CrossEntropy" || loss_ == "Focal") return Transform::Sigmoid;
      if (loss_ == "MultiClass") return Transform::Softmax;
      if (loss_ == "MultiClassOneVsAll" || multilabel()) return Transform::SigmoidEach;
      fail("'" + path + "loss' is '" + loss_ +
           "', which isn't a classifier's loss this runtime knows (Logloss, CrossEntropy, Focal, MultiClass, "
           "MultiClassOneVsAll, MultiLogloss, MultiCrossEntropy)");
    }
    if (ranker) {
      if (rankingLoss(loss_)) return Transform::Identity;  // CatBoostRanker.predict: RawFormulaVal
      fail("'" + path + "loss' is '" + loss_ + "', which isn't a ranking loss this runtime knows (" +
           std::string(kRankingLosses) + ")");
    }
    if (loss_ == "Poisson" || loss_ == "Tweedie") return Transform::Exp;
    if (loss_ == "RMSEWithUncertainty") return Transform::Uncertainty;
    for (const char* name : kPlain) {
      if (loss_ == name) return Transform::Identity;
    }
    fail("'" + path + "loss' is '" + loss_ + "', which isn't a regressor's loss this runtime knows");
  }

  // --- Loading -------------------------------------------------------------

  // What a split_index stands for: CatBoost numbers every (feature, border)
  // pair, the float features' first, then the one-hot values, then the
  // CTRs' borders.
  struct Split {
    Test test;
    char kind = 'f';      // 'f' a float feature, 'o' a one-hot value, 'c' a CTR
    int64_t feature = 0;  // CatBoost's number for the float or categorical feature
    float border = 0;
    int32_t value = 0;
  };

  void load(const Value& model, const std::string& path, const StepInput& in) {
    const Value& info = params::member(model, "features_info", path);
    if (!info.isObject()) fail("'" + path + "features_info' must be an object");
    const std::string ipath = path + "features_info.";
    for (const char* key : {"text_features", "embedding_features", "estimated_features"}) {
      if (const Value* v = info.find(key); v && !v->isNull() && v->size() > 0) {
        fail("'" + ipath + key + "': CatBoost's text and embedding features aren't supported");
      }
    }
    std::vector<Split> splits;
    std::vector<char> used(in.width(), 0);
    const auto column = [&](const Value& f, const std::string& fpath) {
      const auto j =
          static_cast<size_t>(wholeAt(f, "flat_feature_index", fpath, 0, static_cast<int64_t>(in.width()) - 1));
      if (used[j]) fail("'" + fpath + "flat_feature_index' names column " + std::to_string(j) + " a second time");
      used[j] = 1;
      return j;
    };

    if (const Value* list = info.find("float_features"); list && !list->isNull() && list->size() > 0) {
      if (list->type() != Value::Type::Array) fail("'" + ipath + "float_features' must be an array of objects");
      for (size_t i = 0; i < list->size(); ++i) {
        const Value& f = list->at(i);
        const std::string fpath = ipath + "float_features[" + std::to_string(i) + "].";
        if (!f.isObject()) fail("'" + ipath + "float_features' must be an array of objects");
        FloatFeature feature;
        feature.column = column(f, fpath);
        if (in.kinds[feature.column] != ColumnKind::Number) {
          fail("'" + in.names[feature.column] + "' is a float feature of the CatBoost model, but the column " +
               "doesn't hold numbers");
        }
        feature.index = wholeAt(f, "feature_index", fpath, 0, kInt32Max);
        feature.borders = bordersOf(f, fpath);
        const Value* nans = f.find("has_nans");
        const Value* treatment = f.find("nan_value_treatment");
        if (treatment && !treatment->isNull()) {
          if (!treatment->isString()) fail("'" + fpath + "nan_value_treatment' must be a string");
          const std::string& t = treatment->string();
          if (t != "AsIs" && t != "AsFalse" && t != "AsTrue") {
            fail("'" + fpath + "nan_value_treatment' must be AsIs, AsFalse or AsTrue");
          }
          // As CatBoost's quantization: only a feature that had NaN in
          // training substitutes it.
          feature.nanAbove = t == "AsTrue" && nans && nans->type() == Value::Type::Bool && nans->number() != 0;
        }
        const auto bin = static_cast<uint32_t>(floats_.size());
        for (size_t b = 0; b < feature.borders.size(); ++b) {
          Split s;
          s.test = {bin, static_cast<uint32_t>(b + 1), 0};
          s.kind = 'f';
          s.feature = feature.index;
          s.border = feature.borders[b];
          splits.push_back(s);
        }
        floats_.push_back(std::move(feature));
      }
    }
    numBins_ = floats_.size();

    if (const Value* list = info.find("categorical_features"); list && !list->isNull() && list->size() > 0) {
      if (list->type() != Value::Type::Array) fail("'" + ipath + "categorical_features' must be an array of objects");
      for (size_t i = 0; i < list->size(); ++i) {
        const Value& f = list->at(i);
        const std::string fpath = ipath + "categorical_features[" + std::to_string(i) + "].";
        if (!f.isObject()) fail("'" + ipath + "categorical_features' must be an array of objects");
        CatFeature feature;
        feature.column = column(f, fpath);
        const ColumnKind kind = in.kinds[feature.column];
        if (kind != ColumnKind::Number && kind != ColumnKind::String) {
          fail("'" + in.names[feature.column] + "' is a categorical feature of the CatBoost model, but the column " +
               "holds neither category strings nor numbers");
        }
        feature.number = kind == ColumnKind::Number;
        feature.index = wholeAt(f, "feature_index", fpath, 0, kInt32Max);
        if (const Value* values = f.find("values"); values && !values->isNull()) {
          const std::vector<double> d = numbersOf(*values, fpath + "values");
          for (size_t k = 0; k < d.size(); ++k) {
            feature.values.push_back(static_cast<int32_t>(
                params::wholeNumber(d[k], fpath + "values[" + std::to_string(k) + "]", kInt32Min, kInt32Max)));
          }
          feature.bin = static_cast<uint32_t>(numBins_++);
          for (size_t k = 0; k < feature.values.size(); ++k) {
            Split s;
            s.test = {feature.bin, static_cast<uint32_t>(k + 1), 1};
            s.kind = 'o';
            s.feature = feature.index;
            s.value = feature.values[k];
            splits.push_back(s);
          }
        }
        cats_.push_back(std::move(feature));
      }
    }
    if (floats_.size() + cats_.size() != in.width()) {
      fail("the CatBoost model takes " + std::to_string(floats_.size() + cats_.size()) +
           " features, but the step receives " + std::to_string(in.width()) + " columns");
    }

    if (const Value* list = info.find("ctrs"); list && !list->isNull() && list->size() > 0) {
      if (list->type() != Value::Type::Array) fail("'" + ipath + "ctrs' must be an array of objects");
      const Value* data = model.find("ctr_data");
      if (!data || !data->isObject()) fail("'" + path + "ctr_data' must hold the tables of the model's CTRs");
      std::unordered_map<std::string, uint32_t> tableOf;
      for (size_t i = 0; i < list->size(); ++i) {
        const Value& c = list->at(i);
        const std::string cpath = ipath + "ctrs[" + std::to_string(i) + "].";
        if (!c.isObject()) fail("'" + ipath + "ctrs' must be an array of objects");
        Ctr ctr;
        const CtrType type = ctrTypeOf(params::string(c, "ctr_type", cpath), cpath + "ctr_type");
        const Projection projection = projectionOf(params::member(c, "elements", cpath), cpath + "elements");
        size_t p = 0;
        while (p < projections_.size() && !sameProjection(projections_[p], projection)) ++p;
        if (p == projections_.size()) projections_.push_back(projection);
        ctr.projection = static_cast<uint32_t>(p);
        const std::string& identifier = params::string(c, "identifier", cpath);
        auto found = tableOf.find(identifier);
        if (found == tableOf.end()) {
          const Value* table = data->find(identifier);
          if (!table || !table->isObject()) {
            fail("'" + path + "ctr_data' has no table for '" + cpath + "identifier'");
          }
          found = tableOf.emplace(identifier, static_cast<uint32_t>(tables_.size())).first;
          tables_.push_back(tableFrom(*table, type, path + "ctr_data[" + std::to_string(tables_.size()) + "]."));
        } else if (tables_[found->second].type != type) {
          fail("'" + cpath + "ctr_type' differs from that of another CTR with the same identifier");
        }
        ctr.table = found->second;
        ctr.priorNum = floatAt(c, "prior_numerator", cpath);
        ctr.priorDenom = floatAt(c, "prior_denomerator", cpath);  // CatBoost's spelling
        ctr.shift = floatAt(c, "shift", cpath);
        ctr.scale = floatAt(c, "scale", cpath);
        ctr.targetBorder = static_cast<int32_t>(wholeAt(c, "target_border_idx", cpath, 0, kInt32Max));
        // The counts CatBoost's CalcCtrs reads for the type must be there.
        const Table& table = tables_[ctr.table];
        const auto border = static_cast<size_t>(ctr.targetBorder);
        if ((type == CtrType::Buckets && border >= table.classes) ||
            (type == CtrType::Borders && (table.classes < 2 || border + 1 > table.classes))) {
          fail("'" + cpath + "target_border_idx' is outside its table's " + std::to_string(table.classes) +
               " counts per entry");
        }
        ctr.borders = bordersOf(c, cpath);
        ctr.bin = static_cast<uint32_t>(numBins_++);
        for (size_t b = 0; b < ctr.borders.size(); ++b) {
          Split s;
          s.test = {ctr.bin, static_cast<uint32_t>(b + 1), 0};
          s.kind = 'c';
          s.border = ctr.borders[b];
          splits.push_back(s);
        }
        ctrs_.push_back(std::move(ctr));
      }
    }

    // scale_and_bias: [scale, [a bias per output]].
    const Value& sb = params::member(model, "scale_and_bias", path);
    if (!sb.isArray() || sb.size() != 2 || sb.type() != Value::Type::Array || !sb.at(1).isArray()) {
      fail("'" + path + "scale_and_bias' must be [scale, [a bias per output]]");
    }
    if (!params::readNumber(sb.at(0), &scale_) || !std::isfinite(scale_)) {
      fail("'" + path + "scale_and_bias[0]' must be a number");
    }
    bias_ = numbersOf(sb.at(1), path + "scale_and_bias[1]");
    dim_ = bias_.size();
    if (dim_ == 0 || dim_ > kMaxOutputColumns) {
      fail("'" + path + "scale_and_bias[1]' must hold 1 to " + std::to_string(kMaxOutputColumns) + " biases");
    }
    for (double b : bias_) {
      if (!std::isfinite(b)) fail("'" + path + "scale_and_bias[1]' must hold finite numbers");
    }

    const Value* oblivious = model.find("oblivious_trees");
    const Value* trees = model.find("trees");
    if (oblivious && !oblivious->isNull()) {
      oblivious_ = true;
      loadOblivious(*oblivious, path + "oblivious_trees", splits);
    } else if (trees && !trees->isNull()) {
      loadTrees(*trees, path + "trees", splits);
    } else {
      fail("model file is missing '" + path + "oblivious_trees' (or '" + path + "trees')");
    }
  }

  Projection projectionOf(const Value& elements, const std::string& path) const {
    if (!elements.isArray() || elements.size() == 0 || elements.type() != Value::Type::Array) {
      fail("'" + path + "' must be an array of objects");
    }
    Projection p;
    std::vector<Test> oneHot;
    for (size_t i = 0; i < elements.size(); ++i) {
      const Value& e = elements.at(i);
      const std::string epath = path + "[" + std::to_string(i) + "].";
      if (!e.isObject()) fail("'" + path + "' must be an array of objects");
      const std::string& kind = params::string(e, "combination_element", epath);
      if (kind == "cat_feature_value") {
        p.cats.push_back(static_cast<uint32_t>(catAt(e, epath)));
      } else if (kind == "float_feature") {
        const int64_t index = wholeAt(e, "float_feature_index", epath, 0, kInt32Max);
        const float border = floatAt(e, "border", epath);
        size_t f = 0;
        while (f < floats_.size() && floats_[f].index != index) ++f;
        if (f == floats_.size()) fail("'" + epath + "float_feature_index' names no float feature of the model");
        const std::vector<float>& borders = floats_[f].borders;
        const auto at = std::find(borders.begin(), borders.end(), border);
        if (at == borders.end()) fail("'" + epath + "border' isn't one of the feature's borders");
        p.tests.push_back({static_cast<uint32_t>(f), static_cast<uint32_t>(at - borders.begin() + 1), 0});
      } else if (kind == "cat_feature_exact_value") {
        const CatFeature& c = cats_[catAt(e, epath)];
        const auto value = static_cast<int32_t>(wholeAt(e, "value", epath, kInt32Min, kInt32Max));
        const auto at = std::find(c.values.begin(), c.values.end(), value);
        if (at == c.values.end()) fail("'" + epath + "value' isn't one of the feature's one-hot values");
        oneHot.push_back({c.bin, static_cast<uint32_t>(at - c.values.begin() + 1), 1});
      } else {
        fail("'" + epath + "combination_element' is '" + kind + "', which this runtime doesn't know");
      }
    }
    p.tests.insert(p.tests.end(), oneHot.begin(), oneHot.end());
    return p;
  }

  // The position in cats_ of the feature `e` names by cat_feature_index.
  size_t catAt(const Value& e, const std::string& epath) const {
    const int64_t index = wholeAt(e, "cat_feature_index", epath, 0, kInt32Max);
    size_t c = 0;
    while (c < cats_.size() && cats_[c].index != index) ++c;
    if (c == cats_.size()) fail("'" + epath + "cat_feature_index' names no categorical feature of the model");
    return c;
  }

  // hash_map: per entry the hash (a string) and then hash_stride - 1
  // numbers: a sum and a count (the mean types), a count (Counter,
  // FeatureFreq), or a count per target class.
  static Table tableFrom(const Value& json, CtrType type, const std::string& path) {
    Table t;
    t.type = type;
    const bool mean = type == CtrType::BinarizedTargetMeanValue || type == CtrType::FloatTargetMeanValue;
    const bool counter = type == CtrType::Counter || type == CtrType::FeatureFreq;
    const Value& map = params::member(json, "hash_map", path);
    if (!map.isArray()) fail("'" + path + "hash_map' must be an array");
    if (counter) t.denominator = static_cast<int32_t>(wholeAt(json, "counter_denominator", path, kInt32Min, kInt32Max));
    if (map.size() == 0) {
      t.classes = 2;
      return t;
    }
    if (map.type() != Value::Type::Array) fail("'" + path + "hash_map' must hold a hash (a string) for each entry");
    const auto stride = static_cast<size_t>(wholeAt(json, "hash_stride", path, mean ? 3 : 2,
                                                    mean      ? 3
                                                    : counter ? 2
                                                              : static_cast<int64_t>(map.size())));
    if (map.size() % stride != 0) fail("'" + path + "hash_map' must hold hash_stride values for each entry");
    const size_t entries = map.size() / stride;
    t.classes = mean || counter ? 1 : stride - 1;
    t.index.reserve(entries);
    t.counts.reserve(entries * t.classes);
    if (mean) t.sums.reserve(entries);
    for (size_t e = 0; e < entries; ++e) {
      const std::string name = path + "hash_map[" + std::to_string(e * stride) + "]";
      // A hash listed twice keeps its first entry.
      t.index.emplace(parseHash(map.at(e * stride), name), static_cast<uint32_t>(e));
      size_t k = 1;
      double d = 0;
      if (mean) {
        if (!params::readNumber(map.at(e * stride + 1), &d)) fail("'" + path + "hash_map' must hold numbers");
        t.sums.push_back(float32(d, path + "hash_map[" + std::to_string(e * stride + 1) + "]"));
        k = 2;
      }
      for (; k < stride; ++k) {
        if (!params::readNumber(map.at(e * stride + k), &d)) fail("'" + path + "hash_map' must hold numbers");
        t.counts.push_back(static_cast<int32_t>(
            params::wholeNumber(d, path + "hash_map[" + std::to_string(e * stride + k) + "]", kInt32Min, kInt32Max)));
      }
    }
    return t;
  }

  // The test a split object stands for, by its split_index, checked against
  // what the split itself says.
  static Test testOf(const Value& split, const std::string& path, const std::vector<Split>& splits) {
    if (!split.isObject()) fail("'" + path + "' must be an object");
    const std::string spath = path + ".";
    if (splits.empty()) fail("'" + spath + "split_index': the model's features have no borders to split on");
    const Split& s =
        splits[static_cast<size_t>(wholeAt(split, "split_index", spath, 0, static_cast<int64_t>(splits.size()) - 1))];
    const std::string& type = params::string(split, "split_type", spath);
    bool matches = false;
    if (type == "FloatFeature") {
      matches = s.kind == 'f' && wholeAt(split, "float_feature_index", spath, 0, kInt32Max) == s.feature &&
                floatAt(split, "border", spath) == s.border;
    } else if (type == "OneHotFeature") {
      matches = s.kind == 'o' && wholeAt(split, "cat_feature_index", spath, 0, kInt32Max) == s.feature &&
                wholeAt(split, "value", spath, kInt32Min, kInt32Max) == s.value;
    } else if (type == "OnlineCtr") {
      matches = s.kind == 'c' && floatAt(split, "border", spath) == s.border;
    } else {
      fail("'" + spath + "split_type' is '" + type + "', which this runtime doesn't know");
    }
    if (!matches) fail("'" + path + "' isn't the feature and border its split_index stands for");
    return s.test;
  }

  // The leaf values at `v` (a list, or one number), appended to leaves_.
  void appendLeaves(const Value& v, const std::string& name, size_t count) {
    if (v.isArray()) {
      const std::vector<double> d = numbersOf(v, name);
      if (d.size() != count) fail("'" + name + "' must hold " + std::to_string(count) + " values");
      leaves_.insert(leaves_.end(), d.begin(), d.end());
    } else {
      double d = 0;
      if (count != 1 || v.type() != Value::Type::Number) {
        fail("'" + name + "' must hold " + std::to_string(count) + " values");
      }
      d = v.number();
      leaves_.push_back(d);
    }
    for (size_t i = leaves_.size() - count; i < leaves_.size(); ++i) {
      if (!std::isfinite(leaves_[i])) fail("'" + name + "' must hold finite numbers");
    }
  }

  void loadOblivious(const Value& trees, const std::string& path, const std::vector<Split>& splits) {
    if (!trees.isArray() || (trees.size() > 0 && trees.type() != Value::Type::Array)) {
      fail("'" + path + "' must be an array of trees");
    }
    for (size_t t = 0; t < trees.size(); ++t) {
      const Value& tree = trees.at(t);
      const std::string tpath = path + "[" + std::to_string(t) + "].";
      if (!tree.isObject()) fail("'" + path + "' must be an array of trees");
      const Value& list = params::member(tree, "splits", tpath);
      if (!list.isArray() || (list.size() > 0 && list.type() != Value::Type::Array) || list.size() > kMaxDepth) {
        fail("'" + tpath + "splits' must be an array of at most " + std::to_string(kMaxDepth) + " splits");
      }
      Tree out;
      out.first = static_cast<uint32_t>(tests_.size());
      out.count = static_cast<uint32_t>(list.size());
      out.leaves = leaves_.size();
      for (size_t i = 0; i < list.size(); ++i) {
        tests_.push_back(testOf(list.at(i), tpath + "splits[" + std::to_string(i) + "]", splits));
      }
      appendLeaves(params::member(tree, "leaf_values", tpath), tpath + "leaf_values",
                   (size_t{1} << list.size()) * dim_);
      trees_.push_back(out);
    }
  }

  // A non-symmetric tree: {"split", "left", "right"} nodes down to
  // {"value"} leaves, lowered depth first, left before right.
  void loadTrees(const Value& trees, const std::string& path, const std::vector<Split>& splits) {
    if (!trees.isArray() || (trees.size() > 0 && trees.type() != Value::Type::Array)) {
      fail("'" + path + "' must be an array of trees");
    }
    for (size_t t = 0; t < trees.size(); ++t) {
      Tree out;
      out.first = static_cast<uint32_t>(nodes_.size());
      out.leaves = leaves_.size();
      uint32_t leaves = 0;
      lower(trees.at(t), path + "[" + std::to_string(t) + "]", splits, out.first, &leaves);
      out.count = static_cast<uint32_t>(nodes_.size()) - out.first;
      trees_.push_back(out);
    }
  }

  // Appends the subtree at `json`; returns its node, numbered from the
  // tree's first. The JSON parser bounds the nesting.
  int32_t lower(const Value& json, const std::string& path, const std::vector<Split>& splits, uint32_t first,
                uint32_t* leaves) {
    if (!json.isObject()) fail("'" + path + "' must be a tree node, an object");
    if (nodes_.size() >= static_cast<size_t>(kInt32Max)) fail("'" + path + "': the model has too many nodes");
    const auto at = nodes_.size();
    nodes_.emplace_back();
    if (const Value* value = json.find("value")) {
      nodes_[at].leaf = (*leaves)++;
      appendLeaves(*value, path + ".value", dim_);
    } else {
      const Test test = testOf(params::member(json, "split", path + "."), path + ".split", splits);
      const int32_t left = lower(params::member(json, "left", path + "."), path + ".left", splits, first, leaves);
      const int32_t right = lower(params::member(json, "right", path + "."), path + ".right", splits, first, leaves);
      nodes_[at].test = test;
      nodes_[at].left = left;
      nodes_[at].right = right;
    }
    return static_cast<int32_t>(at - first);
  }

  // --- Scoring -------------------------------------------------------------

  // The hash of categorical feature `c`'s value v; false for a string whose
  // text isn't known (it then matches nothing the model was trained on).
  bool hashOf(const CatFeature& c, double v, uint32_t* out) const {
    if (c.number) {
      if (!(std::fabs(v) <= 9007199254740992.0) || v != std::floor(v)) {
        throw ValueError("'" + inputNames()[c.column] + "' must be a whole number: it is a categorical feature of " +
                         label() + ", which takes a category as a string or a whole number");
      }
      char digits[32];
      const int n = std::snprintf(digits, sizeof(digits), "%lld", static_cast<long long>(v));
      *out = categoryHash(digits, static_cast<size_t>(n));
      return true;
    }
    if (std::isnan(v)) {
      throw ValueError("'" + inputNames()[c.column] + "' is missing: it is a categorical feature of " + label() +
                       ", and CatBoost takes no missing category");
    }
    if (v >= 0 && v < static_cast<double>(known_.size())) {
      *out = known_[static_cast<size_t>(v)];
      return true;
    }
    const std::string* s = textOf(strings_, v);
    if (!s) return false;
    *out = categoryHash(s->data(), s->size());
    return true;
  }

  // Row x as the numbers the trees test: per float feature and CTR how many
  // of its borders the value is above, per one-hot feature which of its
  // values the category is (from 1; 0 for none).
  void binarize(const double* x, uint32_t* bins) const {
    for (size_t i = 0; i < floats_.size(); ++i) {
      const FloatFeature& f = floats_[i];
      const double v = x[f.column];
      if (std::isnan(v)) {
        bins[i] = f.nanAbove ? static_cast<uint32_t>(f.borders.size()) : 0;
      } else {
        const auto value = static_cast<float>(toFloat32(v));
        bins[i] =
            static_cast<uint32_t>(std::lower_bound(f.borders.begin(), f.borders.end(), value) - f.borders.begin());
      }
    }
    if (cats_.empty()) return;
    RowBuffer<uint32_t, 32> hashes(cats_.size());
    RowBuffer<uint8_t, 32> known(cats_.size());
    for (size_t i = 0; i < cats_.size(); ++i) {
      const CatFeature& c = cats_[i];
      hashes[i] = 0;
      known[i] = hashOf(c, x[c.column], &hashes[i]) ? 1 : 0;
      if (c.values.empty()) continue;
      uint32_t bin = 0;
      if (known[i]) {
        const auto hash = static_cast<int32_t>(hashes[i]);
        for (size_t k = 0; k < c.values.size(); ++k) {
          if (c.values[k] == hash) {
            bin = static_cast<uint32_t>(k + 1);
            break;
          }
        }
      }
      bins[c.bin] = bin;
    }
    if (ctrs_.empty()) return;
    // Each combination's hash (CatBoost's CalcHashes), then each CTR's
    // value from its table (TStaticCtrProvider::CalcCtrs).
    RowBuffer<uint64_t, 32> combined(projections_.size());
    RowBuffer<uint8_t, 32> whole(projections_.size());
    for (size_t p = 0; p < projections_.size(); ++p) {
      uint64_t h = 0;
      uint8_t ok = 1;
      for (uint32_t c : projections_[p].cats) {
        ok &= known[c];
        // The hash as a signed 32-bit number, widened.
        h = foldHash(h, static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(hashes[c]))));
      }
      for (const Test& t : projections_[p].tests) h = foldHash(h, static_cast<uint64_t>(passes(t, bins)));
      combined[p] = h;
      whole[p] = ok;
    }
    for (const Ctr& ctr : ctrs_) {
      const Table& table = tables_[ctr.table];
      const uint32_t* entry = nullptr;
      if (whole[ctr.projection]) {
        const auto found = table.index.find(combined[ctr.projection]);
        if (found != table.index.end()) entry = &found->second;
      }
      float value = 0;
      switch (table.type) {
        case CtrType::BinarizedTargetMeanValue:
        case CtrType::FloatTargetMeanValue:
          value = entry ? ctr.calc(table.sums[*entry], static_cast<float>(table.counts[*entry])) : ctr.calc(0.f, 0.f);
          break;
        case CtrType::Counter:
        case CtrType::FeatureFreq:
          value =
              ctr.calc(entry ? static_cast<float>(table.counts[*entry]) : 0.f, static_cast<float>(table.denominator));
          break;
        case CtrType::Buckets: {
          int64_t good = 0, total = 0;
          if (entry) {
            const int32_t* counts = &table.counts[*entry * table.classes];
            good = counts[ctr.targetBorder];
            for (size_t k = 0; k < table.classes; ++k) total += counts[k];
          }
          value = ctr.calc(static_cast<float>(good), static_cast<float>(total));
          break;
        }
        case CtrType::Borders: {
          int64_t good = 0, total = 0;
          if (entry) {
            const int32_t* counts = &table.counts[*entry * table.classes];
            if (table.classes > 2) {
              const auto border = static_cast<size_t>(ctr.targetBorder);
              for (size_t k = 0; k <= border; ++k) total += counts[k];
              for (size_t k = border + 1; k < table.classes; ++k) good += counts[k];
              total += good;
            } else {
              good = counts[1];
              total = static_cast<int64_t>(counts[0]) + counts[1];
            }
          }
          value = ctr.calc(static_cast<float>(good), static_cast<float>(total));
          break;
        }
      }
      // A NaN (0 / 0 with no prior) is above no border.
      bins[ctr.bin] =
          static_cast<uint32_t>(std::lower_bound(ctr.borders.begin(), ctr.borders.end(), value) - ctr.borders.begin());
    }
  }

  // The number of the leaf tree t sends the row to.
  size_t leafOf(const Tree& t, const uint32_t* bins) const {
    if (oblivious_) {
      const Test* tests = tests_.data() + t.first;
      size_t leaf = 0;
      for (uint32_t i = 0; i < t.count; ++i) leaf |= static_cast<size_t>(passes(tests[i], bins)) << i;
      return leaf;
    }
    const Node* nodes = &nodes_[t.first];
    const Node* n = nodes;
    while (n->left >= 0) n = nodes + (passes(n->test, bins) ? n->right : n->left);
    return n->leaf;
  }

  // The raw scores: the leaves added in tree order, then scale * sum + bias.
  void raw(const uint32_t* bins, double* out) const {
    for (size_t k = 0; k < dim_; ++k) out[k] = 0;
    if (dim_ == 1) {
      double sum = 0;
      for (const Tree& t : trees_) sum += leaves_[t.leaves + leafOf(t, bins)];
      out[0] = sum;
    } else {
      for (const Tree& t : trees_) {
        const double* leaf = &leaves_[t.leaves + leafOf(t, bins) * dim_];
        for (size_t k = 0; k < dim_; ++k) out[k] += leaf[k];
      }
    }
    if (biased_) {
      for (size_t k = 0; k < dim_; ++k) out[k] = scale_ * out[k] + bias_[k];
    } else {
      for (size_t k = 0; k < dim_; ++k) out[k] = scale_ * out[k];
    }
  }

  const StringTable& strings_;
  size_t numClasses_ = 0;
  std::string loss_;
  bool ranker_ = false;
  Transform transform_ = Transform::Identity;
  size_t labels_ = 0;  // a multilabel classifier's labels (MultiLogloss, MultiCrossEntropy)

  bool multilabel() const { return loss_ == "MultiLogloss" || loss_ == "MultiCrossEntropy"; }
  double threshold_ = 0;  // the logit of a binary classifier's probability threshold

  std::vector<FloatFeature> floats_;
  std::vector<CatFeature> cats_;
  std::vector<Projection> projections_;
  std::vector<Table> tables_;
  std::vector<Ctr> ctrs_;
  size_t numBins_ = 0;           // floats, then one-hot features, then CTRs
  std::vector<uint32_t> known_;  // the hash of each string the model's table held when this step loaded

  bool oblivious_ = false;
  std::vector<Tree> trees_;
  std::vector<Test> tests_;  // oblivious trees
  std::vector<Node> nodes_;  // non-symmetric trees
  std::vector<double> leaves_;
  size_t dim_ = 1;  // outputs per row
  double scale_ = 1;
  std::vector<double> bias_;
  bool biased_ = true;  // false once keepIterations() drops the first tree
};

}  // namespace

namespace {

void put(Value& obj, const char* key, Value v) {
  obj.mutableObject().emplace_back(key, std::move(v));
}

bool classifierLoss(const std::string& loss) {
  return loss == "Logloss" || loss == "CrossEntropy" || loss == "MultiClass" || loss == "MultiClassOneVsAll";
}

}  // namespace

// The document learnkit-export would write for the model alone, with no
// sample: one CatBoost step, inputs named as the model names them ("0",
// "1", ... for a model fitted without names, as CatBoost calls them), a
// categorical feature a category. The loss (model_info.params) says whether
// it classifies; a classifier's labels are model_info.class_params'.
Value catboostDocument(Value model) {
  const std::string path = "CatBoost model";
  const Value* modelInfo = model.find("model_info");
  const Value* modelParams = modelInfo && modelInfo->isObject() ? modelInfo->find("params") : nullptr;
  const Value* lossFunction = modelParams && modelParams->isObject() ? modelParams->find("loss_function") : nullptr;
  const Value* lossType = lossFunction && lossFunction->isObject() ? lossFunction->find("type") : nullptr;
  if (!lossType || !lossType->isString()) {
    fail("can't tell its loss function: the file has no model_info.params.loss_function.type (save the model " +
         std::string("with save_model(format=\"json\"), or export it with learnkit-export)"));
  }
  const std::string loss = lossType->string();
  const bool classifier = classifierLoss(loss);

  // The features, by column.
  const Value* info = model.find("features_info");
  if (!info || !info->isObject()) fail("model file is missing 'features_info'");
  struct Named {
    std::string name;
    bool category = false;
    bool seen = false;
  };
  size_t count = 0;
  for (const char* key : {"float_features", "categorical_features"}) {
    if (const Value* list = info->find(key); list && list->isArray()) count += list->size();
  }
  std::vector<Named> columns(count);  // each backed by an entry of the file
  for (const char* key : {"float_features", "categorical_features"}) {
    const Value* list = info->find(key);
    if (!list || !list->isArray() || list->size() == 0) continue;
    if (list->type() != Value::Type::Array)
      fail("'features_info." + std::string(key) + "' must be an array of objects");
    for (size_t i = 0; i < list->size(); ++i) {
      const Value& f = list->at(i);
      const std::string fpath = "features_info." + std::string(key) + "[" + std::to_string(i) + "].";
      if (!f.isObject()) fail("'features_info." + std::string(key) + "' must be an array of objects");
      const auto j = static_cast<size_t>(wholeAt(f, "flat_feature_index", fpath, 0, static_cast<int64_t>(count) - 1));
      if (columns[j].seen)
        fail("'" + fpath + "flat_feature_index' names column " + std::to_string(j) + " a second time");
      columns[j].seen = true;
      columns[j].category = std::string(key) == "categorical_features";
      const Value* id = f.find("feature_id");
      columns[j].name = id && id->isString() && !id->string().empty() ? id->string() : std::to_string(j);
    }
  }
  if (count == 0) fail("the model has no features");

  // The outputs: a bias per output.
  size_t dim = 1;
  if (const Value* sb = model.find("scale_and_bias");
      sb && sb->isArray() && sb->size() == 2 && sb->type() == Value::Type::Array && sb->at(1).isArray()) {
    dim = sb->at(1).size();
  }
  if (dim == 0 || dim > kMaxOutputColumns) fail("'scale_and_bias' must hold 1 to 65536 biases");

  Value doc = Value::makeObject();
  put(doc, "format", Value(std::string("learnkit")));
  put(doc, "schema_version", Value(1.0));
  put(doc, "exporter_version", Value(std::string()));
  put(doc, "sklearn_version", Value(std::string()));
  Value metadata = Value::makeObject();
  put(metadata, "library", Value(std::string("catboost")));
  if (const Value* version = modelInfo->find("catboost_version_info"); version && version->isString()) {
    // "... Branch: tags/v1.2.10 ..." for a release build.
    const std::string& v = version->string();
    const size_t at = v.find("tags/v");
    if (at != std::string::npos) {
      size_t end = at + 6;
      while (end < v.size() && end - at < 38 && (v[end] == '.' || (v[end] >= '0' && v[end] <= '9'))) ++end;
      if (end > at + 6) put(metadata, "library_version", Value(v.substr(at + 6, end - at - 6)));
    }
  }
  put(metadata, "objective", Value(loss));
  put(doc, "metadata", std::move(metadata));

  Value features = Value::makeArray();
  for (const Named& c : columns) {
    Value f = Value::makeObject();
    put(f, "name", Value(c.name));
    put(f, "type", Value(std::string(c.category ? "category" : "number")));
    features.mutableArray().push_back(std::move(f));
  }
  Value input = Value::makeObject();
  put(input, "features", std::move(features));
  put(doc, "input", std::move(input));

  Value output = Value::makeObject();
  Value methods = Value::makeArray();
  methods.mutableArray().push_back(Value(std::string("predict")));
  if (classifier) {
    put(output, "task", Value(std::string("classification")));
    const size_t numClasses = dim == 1 ? 2 : dim;
    const Value* classParams = modelInfo->find("class_params");
    const Value* names = classParams && classParams->isObject() ? classParams->find("class_names") : nullptr;
    if (names && names->isArray() && names->size() == numClasses) {
      put(output, "classes", *names);
    } else {
      std::vector<double> classes;
      for (size_t k = 0; k < numClasses; ++k) classes.push_back(static_cast<double>(k));
      put(output, "classes", Value::makeNumberArray(std::move(classes)));
    }
    methods.mutableArray().push_back(Value(std::string("predict_proba")));
  } else {
    put(output, "task", Value(std::string("regression")));
    if (dim > 1) put(output, "targets", Value(static_cast<double>(dim)));
  }
  methods.mutableArray().push_back(Value(std::string("decision_function")));
  if (const Value* trees = model.find("oblivious_trees"); trees && !trees->isNull()) {
    methods.mutableArray().push_back(Value(std::string("apply")));
  }
  put(output, "methods", std::move(methods));

  Value step = Value::makeObject();
  const char* type = classifier ? "CatBoostClassifier" : rankingLoss(loss) ? "CatBoostRanker" : "CatBoostRegressor";
  put(step, "type", Value(std::string(type)));
  put(step, "loss", Value(loss));
  // set_probability_threshold, kept in model_info as text.
  if (const Value* t = modelInfo->find("binclass_probability_threshold"); classifier && t) {
    double v = 0.5;
    if (t->isString()) {
      char* end = nullptr;
      v = std::strtod(t->string().c_str(), &end);
      if (end == t->string().c_str() || *end) fail("model_info.binclass_probability_threshold must be a number");
    } else if (t->type() == Value::Type::Number) {
      v = t->number();
    }
    if (v != 0.5) put(step, "probability_threshold", Value(v));
  }
  put(step, "model", std::move(model));
  Value steps = Value::makeArray();
  steps.mutableArray().push_back(std::move(step));
  put(doc, "steps", std::move(steps));
  put(doc, "output", std::move(output));
  return doc;
}

std::unique_ptr<Estimator> makeCatBoostClassifier(const StepInput& in) {
  return std::make_unique<CatBoost>(in, true);
}

std::unique_ptr<Estimator> makeCatBoostRegressor(const StepInput& in) {
  return std::make_unique<CatBoost>(in, false);
}

std::unique_ptr<Estimator> makeCatBoostRanker(const StepInput& in) {
  return std::make_unique<CatBoost>(in, false, true);
}

}  // namespace learnkit

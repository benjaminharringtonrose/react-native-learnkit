// The text vectorizers: CountVectorizer with scikit-learn's word analyzer.
//
// A text column holds string ids (Steps.h); the vectorizer reads the text
// back with textOf() and repeats sklearn's analyzer (_VectorizerMixin.
// build_analyzer, analyzer="word"): lowercase (str.lower()), the words of the
// token pattern (re.findall), stop words dropped, then n-grams joined by a
// space. Each one in the vocabulary is counted. Counts are whole numbers, so
// the output is exact.
//
// Core file: C++17.
#include <algorithm>
#include <cmath>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "JsonValue.h"
#include "Params.h"
#include "Steps.h"
#include "Text.h"

// Same operations in the same order as scikit-learn, never fused.
#if defined(__clang__)
#pragma clang fp contract(off)
#endif

namespace learnkit {

namespace {

using namespace params;

// The token patterns the runtime splits text with, and the shortest word
// each keeps. In Python 3, `\w` in a str pattern is Unicode with or without
// (?u).
size_t minWordLength(const std::string& pattern, const std::string& path) {
  if (pattern == "(?u)\\b\\w\\w+\\b" || pattern == "\\b\\w\\w+\\b") return 2;
  if (pattern == "(?u)\\b\\w+\\b" || pattern == "\\b\\w+\\b") return 1;
  fail("'" + path + "token_pattern' is '" + pattern +
       "'; this runtime splits text only with scikit-learn's default r\"(?u)\\b\\w\\w+\\b\" or r\"(?u)\\b\\w+\\b\"");
}

// The longest n-gram a file may ask for. sklearn has no limit, but every
// n-gram length means another pass over the words.
constexpr int64_t kMaxNgram = 32;

// CountVectorizer: "vocabulary" (the terms, by output column), "lowercase",
// "token_pattern", "ngram_range" [min_n, max_n], "stop_words" (a list or
// null), "binary", and "unicode_version", the Unicode version of the Python
// that fitted it (str.lower() and \w follow it).
class CountVectorizer : public Transformer {
 public:
  explicit CountVectorizer(const StepInput& in) : Transformer(in), strings_(in.strings) {
    if (in.width() != 1 || in.kinds[0] != ColumnKind::Text) {
      fail(in.label + " reads one text column, but it receives " +
           (in.width() == 1 ? "'" + in.names[0] + "', which isn't text" : std::to_string(in.width()) + " columns"));
    }
    const std::string& version = string(in.json, "unicode_version", in.path);
    unicode_ = text::unicodeIndex(version);
    if (unicode_ < 0) {
      const auto known = text::unicodeVersions();
      fail("'" + in.path + "unicode_version' is '" + version + "', but this runtime knows Unicode " + known.front() +
           " to " + known.back() + "; upgrade react-native-learnkit");
    }
    lowercase_ = boolean(in.json, "lowercase", in.path);
    binary_ = boolean(in.json, "binary", in.path);
    minWord_ = minWordLength(string(in.json, "token_pattern", in.path), in.path);

    const std::vector<int64_t> range = integers(in.json, "ngram_range", in.path, 2, 1, kMaxNgram);
    if (range[0] > range[1]) fail("'" + in.path + "ngram_range' must be [min_n, max_n] with min_n <= max_n");
    minN_ = static_cast<size_t>(range[0]);
    maxN_ = static_cast<size_t>(range[1]);

    const Value* stop = in.json.find("stop_words");
    if (stop && !stop->isNull()) {
      if (!stop->isArray()) fail("'" + in.path + "stop_words' must be an array of strings or null");
      for (size_t k = 0; k < stop->size(); ++k) {
        if (stop->type() != Value::Type::Array || !stop->at(k).isString()) {
          fail("'" + in.path + "stop_words' must be an array of strings or null");
        }
        stopWords_.insert(stop->at(k).string());
      }
    }

    const Value& vocabulary = array(in.json, "vocabulary", in.path);
    if (vocabulary.size() == 0) fail("'" + in.path + "vocabulary' must not be empty");
    index_.reserve(vocabulary.size());
    outputNames_.reserve(vocabulary.size());
    for (size_t k = 0; k < vocabulary.size(); ++k) {
      if (vocabulary.type() != Value::Type::Array || !vocabulary.at(k).isString()) {
        fail("'" + in.path + "vocabulary' must be an array of strings");
      }
      const std::string& term = vocabulary.at(k).string();
      if (!index_.emplace(term, k).second) fail("'" + in.path + "vocabulary' has '" + term + "' twice");
      outputNames_.push_back(term);
    }
    outputKinds_.assign(outputNames_.size(), ColumnKind::Number);
  }

  bool acceptsMissing() const override { return false; }
  bool acceptsText() const override { return true; }
  bool sparseOutput() const override { return true; }

  void transform(const double* in, double* out) const override {
    SparseRow row;
    transformToSparse(in, row);
    row.toDense(out);
  }

  // The counts as scipy's CSR row holds them: the columns that occur, in
  // order (CountVectorizer calls sort_indices()), never a stored 0.
  void transformToSparse(const double* in, SparseRow& out) const override {
    out.reset(outputWidth());
    const std::string* doc = textOf(strings_, in[0]);
    if (!doc) throw ValueError("'" + inputNames()[0] + "' holds no text " + label());
    std::u32string chars = text::decodeUtf8(*doc);
    if (lowercase_) chars = text::lower(chars, unicode_);

    std::vector<std::string> tokens;
    for (const auto& w : text::words(chars, minWord_, unicode_)) {
      std::string token = text::encodeUtf8(w);
      if (!stopWords_.empty() && stopWords_.count(token)) continue;
      tokens.push_back(std::move(token));
    }

    // As _VectorizerMixin._word_ngrams: the words themselves for n = 1, then
    // each longer n-gram, its words joined by a space.
    std::vector<size_t>& hits = out.index;
    const auto count = [&](const std::string& term) {
      auto it = index_.find(term);
      if (it != index_.end()) hits.push_back(it->second);
    };
    if (minN_ == 1) {
      for (const auto& t : tokens) count(t);
    }
    std::string gram;
    for (size_t n = std::max<size_t>(minN_, 2); n <= maxN_ && n <= tokens.size(); ++n) {
      for (size_t i = 0; i + n <= tokens.size(); ++i) {
        gram = tokens[i];
        for (size_t k = 1; k < n; ++k) {
          gram += ' ';
          gram += tokens[i + k];
        }
        count(gram);
      }
    }
    // Each column once, with the number of times it occurred.
    std::sort(hits.begin(), hits.end());
    size_t n = 0;
    for (size_t i = 0; i < hits.size(); ++i) {
      if (n > 0 && hits[n - 1] == hits[i]) {
        out.value[n - 1] += 1.0;
      } else {
        hits[n++] = hits[i];
        out.value.push_back(1.0);
      }
    }
    hits.resize(n);
    if (binary_) std::fill(out.value.begin(), out.value.end(), 1.0);
  }

 private:
  const StringTable& strings_;
  int unicode_ = 0;
  bool lowercase_ = true;
  bool binary_ = false;
  size_t minWord_ = 2;
  size_t minN_ = 1;
  size_t maxN_ = 1;
  std::unordered_set<std::string> stopWords_;
  std::unordered_map<std::string, size_t> index_;
};

// TfidfTransformer.transform on a CSR row (its stored values, in column
// order): log(x) + 1 with sublinear_tf, times idf_ with use_idf, then the
// row's l1 or l2 norm, as sklearn's _inplace_csr_row_normalize_l1/l2 compute
// it (a sum in column order; a row whose sum is 0 is left alone).
//
// The idf product and l1 are exact. sklearn's compiled l2 sum may use fused
// multiply-adds, and numpy's log can differ in the last bit between
// machines, so l2 and sublinear_tf match within the parity tolerance.
class TfidfWeights {
 public:
  // "idf" (null without use_idf), "norm" ("l1", "l2" or null),
  // "sublinear_tf".
  void read(const Value& json, const std::string& path, size_t width) {
    const Value& idf = member(json, "idf", path);
    if (!idf.isNull()) {
      idf_ = numbersOf(idf, path + "idf", width, "the vocabulary has terms:");
      for (double v : idf_) {
        if (!std::isfinite(v)) fail("'" + path + "idf' must hold finite numbers");
      }
    }
    const Value& norm = member(json, "norm", path);
    if (norm.isNull()) {
      norm_ = Norm::None;
    } else if (norm.isString() && norm.string() == "l1") {
      norm_ = Norm::L1;
    } else if (norm.isString() && norm.string() == "l2") {
      norm_ = Norm::L2;
    } else {
      fail("'" + path + "norm' must be 'l1', 'l2' or null");
    }
    sublinear_ = boolean(json, "sublinear_tf", path);
  }

  bool exact() const { return norm_ != Norm::L2 && !sublinear_; }

  void apply(SparseRow& row) const {
    std::vector<double>& v = row.value;
    if (sublinear_) {
      for (double& x : v) {
        x = std::log(x);
        x += 1.0;
      }
    }
    if (!idf_.empty()) {
      for (size_t k = 0; k < v.size(); ++k) v[k] *= idf_[row.index[k]];
    }
    if (norm_ == Norm::L1) {
      double sum = 0.0;
      for (double x : v) sum += std::fabs(x);
      if (sum == 0.0) return;
      for (double& x : v) x /= sum;
    } else if (norm_ == Norm::L2) {
      double sum = 0.0;
      for (double x : v) sum += x * x;
      if (sum == 0.0) return;
      sum = std::sqrt(sum);
      for (double& x : v) x /= sum;
    }
  }

 private:
  enum class Norm { None, L1, L2 };
  std::vector<double> idf_;
  Norm norm_ = Norm::L2;
  bool sublinear_ = false;
};

// TfidfVectorizer: CountVectorizer's fields, then TfidfWeights' ("idf",
// "norm", "sublinear_tf").
class TfidfVectorizer : public CountVectorizer {
 public:
  explicit TfidfVectorizer(const StepInput& in) : CountVectorizer(in) {
    weights_.read(in.json, in.path, outputWidth());
  }
  bool exact() const override { return weights_.exact(); }
  void transformToSparse(const double* in, SparseRow& out) const override {
    CountVectorizer::transformToSparse(in, out);
    weights_.apply(out);
  }

 private:
  TfidfWeights weights_;
};

// TfidfTransformer on counts (from a CountVectorizer, or any numbers):
// TfidfWeights' fields. Dense input is first made a CSR row, as sklearn
// does: its zeros aren't stored.
class TfidfTransformer : public Transformer {
 public:
  explicit TfidfTransformer(const StepInput& in) : Transformer(in) {
    sameOutputs();
    weights_.read(in.json, in.path, in.width());
  }
  bool acceptsMissing() const override { return false; }
  bool exact() const override { return weights_.exact(); }
  bool sparseOutput() const override { return true; }
  bool sparseInput() const override { return true; }

  void transform(const double* in, double* out) const override {
    SparseRow row;
    transformToSparse(in, row);
    row.toDense(out);
  }
  void transformToSparse(const double* in, SparseRow& out) const override {
    out.reset(inputWidth());
    for (size_t j = 0; j < inputWidth(); ++j) {
      if (in[j] != 0) {
        out.index.push_back(j);
        out.value.push_back(in[j]);
      }
    }
    weights_.apply(out);
  }
  void transformSparse(const SparseRow& in, SparseRow& out) const override {
    out = in;
    weights_.apply(out);
  }

 private:
  TfidfWeights weights_;
};

}  // namespace

std::unique_ptr<Transformer> makeCountVectorizer(const StepInput& in) {
  return std::make_unique<CountVectorizer>(in);
}

std::unique_ptr<Transformer> makeTfidfVectorizer(const StepInput& in) {
  return std::make_unique<TfidfVectorizer>(in);
}

std::unique_ptr<Transformer> makeTfidfTransformer(const StepInput& in) {
  return std::make_unique<TfidfTransformer>(in);
}

}  // namespace learnkit

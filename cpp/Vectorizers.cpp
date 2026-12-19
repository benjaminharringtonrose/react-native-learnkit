// The text vectorizers: CountVectorizer with scikit-learn's analyzers.
//
// A text column holds string ids (Steps.h); the vectorizer reads the text
// back with textOf() and repeats sklearn's analyzer (_VectorizerMixin.
// build_analyzer). The preprocessor: lowercase (str.lower()), then
// strip_accents (0.22). analyzer="word": the words of the
// token pattern (re.findall; from 0.22 any in TokenPattern's subset), stop words dropped, then n-grams joined by a
// space. "char" and "char_wb" (0.22): n-grams of the preprocessed text's
// code points (text::charNgrams, text::charWbNgrams). Each term in the vocabulary is
// counted. Counts are whole numbers, so the output is exact.
//
// Core file: C++17.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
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

// The shortest word kept by scikit-learn's default token pattern (2) or by
// `\b\w+\b` (1), which text::words() splits by quickly; 0 for any other,
// which goes through text::TokenPattern (0.22). In Python 3, `\w` in a str
// pattern is Unicode with or without (?u).
size_t minWordLength(const std::string& pattern) {
  if (pattern == "(?u)\\b\\w\\w+\\b" || pattern == "\\b\\w\\w+\\b") return 2;
  if (pattern == "(?u)\\b\\w+\\b" || pattern == "\\b\\w+\\b") return 1;
  return 0;
}

// The longest n-gram a file may ask for. sklearn has no limit, but every
// n-gram length means another pass over the words.
constexpr int64_t kMaxNgram = 32;

// sklearn's analyzers: "analyzer" ("word", "char" or "char_wb"; optional,
// "word" when absent, 0.22), "lowercase", "ngram_range" [min_n, max_n],
// "strip_accents" (optional, 0.22: null, "unicode" or "ascii", after
// lowercasing), "unicode_version", the Unicode version of the Python that
// fitted it (str.lower(), \w, \s and NFKD follow it), and for "word" also
// "token_pattern" and
// "stop_words" (a list or null; scikit-learn ignores both for characters).
// Reads one text column.
class Analyzer {
 public:
  enum class Kind { Word, Char, CharWb };

  Analyzer(const StepInput& in, const StringTable& strings) : strings_(strings) {
    if (in.width() != 1 || in.kinds[0] != ColumnKind::Text) {
      fail(in.label + " reads one text column, but it receives " +
           (in.width() == 1 ? "'" + in.names[0] + "', which isn't text" : std::to_string(in.width()) + " columns"));
    }
    label_ = in.label;
    column_ = in.names[0];
    const std::string& version = string(in.json, "unicode_version", in.path);
    unicode_ = text::unicodeIndex(version);
    if (unicode_ < 0) {
      const auto known = text::unicodeVersions();
      fail("'" + in.path + "unicode_version' is '" + version + "', but this runtime knows Unicode " + known.front() +
           " to " + known.back() + "; upgrade react-native-learnkit");
    }
    lowercase_ = boolean(in.json, "lowercase", in.path);
    if (const Value* kind = in.json.find("analyzer")) {
      if (!kind->isString()) fail("'" + in.path + "analyzer' must be \"word\", \"char\" or \"char_wb\"");
      const std::string& k = kind->string();
      if (k == "char") {
        kind_ = Kind::Char;
      } else if (k == "char_wb") {
        kind_ = Kind::CharWb;
      } else if (k != "word") {
        fail("'" + in.path + "analyzer' is '" + k + "'; this runtime knows \"word\", \"char\" and \"char_wb\"");
      }
    }
    if (const Value* strip = in.json.find("strip_accents"); strip && !strip->isNull()) {
      const std::string what = strip->isString() ? strip->string() : "";
      if (what == "unicode") {
        accents_ = text::Accents::Unicode;
      } else if (what == "ascii") {
        accents_ = text::Accents::Ascii;
      } else {
        fail("'" + in.path + "strip_accents' must be null, \"unicode\" or \"ascii\"");
      }
    }
    if (kind_ == Kind::Word) {
      const std::string pattern = string(in.json, "token_pattern", in.path);
      minWord_ = minWordLength(pattern);
      if (minWord_ == 0) {
        try {
          pattern_ = std::make_shared<const text::TokenPattern>(pattern);
        } catch (const std::runtime_error& e) {
          fail("'" + in.path + "token_pattern' is '" + pattern + "', which this runtime can't run: " + e.what());
        }
      }
    }

    const std::vector<int64_t> range = integers(in.json, "ngram_range", in.path, 2, 1, kMaxNgram);
    if (range[0] > range[1]) fail("'" + in.path + "ngram_range' must be [min_n, max_n] with min_n <= max_n");
    minN_ = static_cast<size_t>(range[0]);
    maxN_ = static_cast<size_t>(range[1]);

    const Value* stop = in.json.find("stop_words");
    if (stop && !stop->isNull() && kind_ != Kind::Word) {
      fail("'" + in.path + "stop_words' must be null for a character analyzer: scikit-learn doesn't use them");
    }
    if (stop && !stop->isNull()) {
      if (!stop->isArray()) fail("'" + in.path + "stop_words' must be an array of strings or null");
      for (size_t k = 0; k < stop->size(); ++k) {
        if (stop->type() != Value::Type::Array || !stop->at(k).isString()) {
          fail("'" + in.path + "stop_words' must be an array of strings or null");
        }
        stopWords_.insert(stop->at(k).string());
      }
    }
  }

  // Calls `term(const std::string&)` for each term of the text with id
  // `id`, in sklearn's order. Words: the words (for min_n = 1), then each
  // longer n-gram, its words joined by a space (_VectorizerMixin._word_ngrams).
  // Characters: as text::charNgrams and text::charWbNgrams.
  template <typename F>
  void terms(double id, F&& term) const {
    const std::string* doc = textOf(strings_, id);
    if (!doc) throw ValueError("'" + column_ + "' holds no text " + label_);
    std::u32string chars = text::decodeUtf8(*doc);
    if (lowercase_) chars = text::lower(chars, unicode_);
    if (accents_ != text::Accents::Keep) chars = text::stripAccents(chars, accents_, unicode_);
    if (kind_ != Kind::Word) {
      const auto grams = kind_ == Kind::Char ? text::charNgrams(chars, minN_, maxN_, unicode_)
                                             : text::charWbNgrams(chars, minN_, maxN_, unicode_);
      for (const auto& g : grams) term(text::encodeUtf8(g));
      return;
    }

    std::vector<std::string> tokens;
    for (const auto& w : pattern_ ? pattern_->findall(chars, unicode_) : text::words(chars, minWord_, unicode_)) {
      std::string token = text::encodeUtf8(w);
      if (!stopWords_.empty() && stopWords_.count(token)) continue;
      tokens.push_back(std::move(token));
    }
    if (minN_ == 1) {
      for (const auto& t : tokens) term(t);
    }
    std::string gram;
    for (size_t n = std::max<size_t>(minN_, 2); n <= maxN_ && n <= tokens.size(); ++n) {
      for (size_t i = 0; i + n <= tokens.size(); ++i) {
        gram = tokens[i];
        for (size_t k = 1; k < n; ++k) {
          gram += ' ';
          gram += tokens[i + k];
        }
        term(gram);
      }
    }
  }

 private:
  const StringTable& strings_;
  std::string label_, column_;
  int unicode_ = 0;
  Kind kind_ = Kind::Word;
  text::Accents accents_ = text::Accents::Keep;
  bool lowercase_ = true;
  size_t minWord_ = 2;
  std::shared_ptr<const text::TokenPattern> pattern_;  // when minWord_ is 0
  size_t minN_ = 1;
  size_t maxN_ = 1;
  std::unordered_set<std::string> stopWords_;
};

// Sorts a row's columns and sums the values of equal ones, as scipy's
// sum_duplicates: a sum of 0 stays stored.
// "fit_dtype": "float32" (0.22) on a vectorizer: scikit-learn's dtype=float32,
// whose matrix holds float32 values, each step of the arithmetic stored as one.
bool float32Output(const Value& json) {
  const Value* f = json.find("fit_dtype");
  return f && f->isString() && f->string() == "float32";
}

double toFloat32(double x) { return static_cast<double>(static_cast<float>(x)); }

void roundValues(SparseRow& row) {
  for (double& x : row.value) x = toFloat32(x);
}

// scipy's sum_duplicates: in column order, summed in the matrix's dtype
// (float32: each value rounded first, then the sums in float32).
void sumDuplicates(SparseRow& row, bool float32 = false) {
  if (float32) roundValues(row);
  std::vector<std::pair<size_t, double>> entries(row.index.size());
  for (size_t k = 0; k < entries.size(); ++k) entries[k] = {row.index[k], row.value[k]};
  std::stable_sort(entries.begin(), entries.end(), [](const auto& x, const auto& y) { return x.first < y.first; });
  row.index.clear();
  row.value.clear();
  for (const auto& e : entries) {
    if (!row.index.empty() && row.index.back() == e.first) {
      row.value.back() = float32 ? toFloat32(static_cast<float>(row.value.back()) + static_cast<float>(e.second))
                                 : row.value.back() + e.second;
    } else {
      row.index.push_back(e.first);
      row.value.push_back(e.second);
    }
  }
}

// CountVectorizer: the analyzer's fields, "vocabulary" (the terms, by
// output column) and "binary".
class CountVectorizer : public Transformer {
 public:
  explicit CountVectorizer(const StepInput& in) : Transformer(in), analyzer_(in, in.strings) {
    binary_ = boolean(in.json, "binary", in.path);
    const Value& vocabulary = array(in.json, "vocabulary", in.path);
    if (vocabulary.size() == 0) fail("'" + in.path + "vocabulary' must not be empty");
    index_.reserve(vocabulary.size());
    for (size_t k = 0; k < vocabulary.size(); ++k) {
      if (vocabulary.type() != Value::Type::Array || !vocabulary.at(k).isString()) {
        fail("'" + in.path + "vocabulary' must be an array of strings");
      }
      const std::string& term = vocabulary.at(k).string();
      if (!index_.emplace(term, k).second) fail("'" + in.path + "vocabulary' has '" + term + "' twice");
      outputNames_.push_back(term);
    }
    outputKinds_.assign(outputNames_.size(), ColumnKind::Number);
    float32_ = float32Output(in.json);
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
    analyzer_.terms(in[0], [&](const std::string& term) {
      auto it = index_.find(term);
      if (it != index_.end()) {
        out.index.push_back(it->second);
        out.value.push_back(1.0);
      }
    });
    sumDuplicates(out, float32_);
    if (binary_) std::fill(out.value.begin(), out.value.end(), 1.0);
  }

 protected:
  bool float32_ = false;

 private:
  Analyzer analyzer_;
  bool binary_ = false;
  std::unordered_map<std::string, size_t> index_;
};

// sklearn's normalize() on a CSR row: _inplace_csr_row_normalize_l1 or _l2,
// summed over the stored values in order. A row whose sum is 0 is left
// alone. "norm" is "l1", "l2" or null.
enum class Norm { None, L1, L2 };

Norm readNorm(const Value& json, const std::string& path) {
  const Value& norm = member(json, "norm", path);
  if (norm.isNull()) return Norm::None;
  if (norm.isString() && norm.string() == "l1") return Norm::L1;
  if (norm.isString() && norm.string() == "l2") return Norm::L2;
  fail("'" + path + "norm' must be 'l1', 'l2' or null");
}

// With float32 values (dtype=float32), as the Cython loops do it on a
// float32 matrix: the sum still in double, l2's squares in float32, each
// quotient stored as float32.
void normalize(SparseRow& row, Norm norm, bool float32 = false) {
  std::vector<double>& v = row.value;
  if (norm == Norm::L1) {
    double sum = 0.0;
    for (double x : v) sum += std::fabs(x);
    if (sum == 0.0) return;
    for (double& x : v) x /= sum;
  } else if (norm == Norm::L2) {
    double sum = 0.0;
    for (double x : v) {
      if (float32) {
        const float f = static_cast<float>(x);
        sum += static_cast<double>(f * f);
      } else {
        sum += x * x;
      }
    }
    if (sum == 0.0) return;
    sum = std::sqrt(sum);
    for (double& x : v) x /= sum;
  }
  if (float32) roundValues(row);
}

// MurmurHash3_x86_32 (Austin Appleby's, as sklearn.utils.murmurhash3_32),
// as a signed 32-bit number.
int32_t murmurhash3(const std::string& key, uint32_t seed) {
  const auto* data = reinterpret_cast<const unsigned char*>(key.data());
  const size_t len = key.size();
  const uint32_t c1 = 0xcc9e2d51, c2 = 0x1b873593;
  const auto rotl = [](uint32_t x, int r) { return (x << r) | (x >> (32 - r)); };
  uint32_t h = seed;
  const size_t blocks = len / 4;
  for (size_t i = 0; i < blocks; ++i) {
    uint32_t k = static_cast<uint32_t>(data[4 * i]) | static_cast<uint32_t>(data[4 * i + 1]) << 8 |
                 static_cast<uint32_t>(data[4 * i + 2]) << 16 | static_cast<uint32_t>(data[4 * i + 3]) << 24;
    k *= c1;
    k = rotl(k, 15);
    k *= c2;
    h ^= k;
    h = rotl(h, 13);
    h = h * 5 + 0xe6546b64;
  }
  const unsigned char* tail = data + blocks * 4;
  uint32_t k = 0;
  switch (len & 3) {
    case 3:
      k ^= static_cast<uint32_t>(tail[2]) << 16;
      [[fallthrough]];
    case 2:
      k ^= static_cast<uint32_t>(tail[1]) << 8;
      [[fallthrough]];
    case 1:
      k ^= tail[0];
      k *= c1;
      k = rotl(k, 15);
      k *= c2;
      h ^= k;
  }
  h ^= static_cast<uint32_t>(len);
  h ^= h >> 16;
  h *= 0x85ebca6b;
  h ^= h >> 13;
  h *= 0xc2b2ae35;
  h ^= h >> 16;
  int32_t s;
  std::memcpy(&s, &h, sizeof s);
  return s;
}

// The most columns a HashingVectorizer may have: sklearn's default, 2^20.
// No array in the file backs n_features; a model after the step does (a
// coefficient per column), and Model.cpp caps what a call returns.
constexpr int64_t kMaxHashFeatures = int64_t{1} << 20;

// HashingVectorizer: the analyzer's fields, "n_features", "alternate_sign",
// "binary" and "norm". As sklearn's _hashing_fast.transform: each term's
// murmurhash3 (of its UTF-8, seed 0) picks the column |h| % n_features (for
// h = -2^31, (2^31 - 1 - (n_features - 1)) % n_features) and adds 1, or -1
// for h < 0 with alternate_sign. Then sum_duplicates (a sum of 0 stays
// stored, and `binary` sets it to 1, as sklearn's data.fill(1) does), then
// the norm. Exact but for l2.
class HashingVectorizer : public Transformer {
 public:
  explicit HashingVectorizer(const StepInput& in) : Transformer(in), analyzer_(in, in.strings) {
    nFeatures_ = static_cast<size_t>(
        wholeNumber(number(in.json, "n_features", in.path), in.path + "n_features", 1, kMaxHashFeatures));
    alternateSign_ = boolean(in.json, "alternate_sign", in.path);
    binary_ = boolean(in.json, "binary", in.path);
    norm_ = readNorm(in.json, in.path);
    outputNames_ = ColumnNames::numbered("hash", nFeatures_);
    outputKinds_.assign(nFeatures_, ColumnKind::Number);
    float32_ = float32Output(in.json);
  }

  bool acceptsMissing() const override { return false; }
  bool acceptsText() const override { return true; }
  bool sparseOutput() const override { return true; }
  bool exact() const override { return norm_ != Norm::L2; }

  void transform(const double* in, double* out) const override {
    SparseRow row;
    transformToSparse(in, row);
    row.toDense(out);
  }

  void transformToSparse(const double* in, SparseRow& out) const override {
    out.reset(nFeatures_);
    const int64_t n = static_cast<int64_t>(nFeatures_);
    analyzer_.terms(in[0], [&](const std::string& term) {
      const int32_t h = murmurhash3(term, 0);
      const int64_t index = h == INT32_MIN ? (INT64_C(2147483647) - (n - 1)) % n : std::abs(int64_t{h}) % n;
      out.index.push_back(static_cast<size_t>(index));
      out.value.push_back(alternateSign_ && h < 0 ? -1.0 : 1.0);
    });
    sumDuplicates(out, float32_);
    if (binary_) std::fill(out.value.begin(), out.value.end(), 1.0);
    normalize(out, norm_, float32_);
  }

 private:
  bool float32_ = false;
  Analyzer analyzer_;
  size_t nFeatures_ = 0;
  bool alternateSign_ = true;
  bool binary_ = false;
  Norm norm_ = Norm::L2;
};

// FeatureHasher (0.20): "n_features", "alternate_sign" and "input_type"
// ("dict", "pair" or "string"). Reads one hashed column: each row's features
// as JSON (hashedJson() in Model.h), parsed here. As _hashing_fast.transform:
// a feature with a string value v is the name "f=v" with value 1, a
// "string" input's names each have value 1, a value of 0 is skipped, and
// murmurhash3 of the name's UTF-8 picks the column |h| % n_features, the
// sign (with alternate_sign) negative when h is; then the duplicates are
// summed, in column order (sum_duplicates). NaN (null) and infinities pass
// through, as scikit-learn's transform gives them. Bit-identical.
class FeatureHasher : public Transformer {
 public:
  enum class Input { Dict, Pair, String };

  explicit FeatureHasher(const StepInput& in) : Transformer(in), strings_(in.strings) {
    if (in.width() != 1 || in.kinds[0] != ColumnKind::Hashed) {
      fail(in.label + " reads one hashed column, but it receives " +
           (in.width() == 1 ? "'" + in.names[0] + "', which isn't hashed features"
                            : std::to_string(in.width()) + " columns"));
    }
    label_ = in.label;
    column_ = in.names[0];
    nFeatures_ = static_cast<size_t>(
        wholeNumber(number(in.json, "n_features", in.path), in.path + "n_features", 1, kMaxHashFeatures));
    alternateSign_ = boolean(in.json, "alternate_sign", in.path);
    const std::string& type = string(in.json, "input_type", in.path);
    if (type == "dict") {
      input_ = Input::Dict;
    } else if (type == "pair") {
      input_ = Input::Pair;
    } else if (type == "string") {
      input_ = Input::String;
    } else {
      fail("'" + in.path + "input_type' must be 'dict', 'pair' or 'string' (got '" + type + "')");
    }
    outputNames_ = ColumnNames::numbered("hash", nFeatures_);
    outputKinds_.assign(nFeatures_, ColumnKind::Number);
    float32_ = float32Output(in.json);
  }

  bool acceptsMissing() const override { return false; }
  bool acceptsText() const override { return true; }
  bool sparseOutput() const override { return true; }

  void transform(const double* in, double* out) const override {
    SparseRow row;
    transformToSparse(in, row);
    row.toDense(out);
  }

  void transformToSparse(const double* in, SparseRow& out) const override {
    out.reset(nFeatures_);
    const std::string* json = textOf(strings_, in[0]);
    if (!json) throw ValueError("'" + column_ + "' holds no features " + label_);
    Value v;
    try {
      v = parseJson(json->data(), json->size());
    } catch (const std::exception& e) {
      throw ValueError("'" + column_ + "' doesn't hold features " + label_ + ": " + e.what());
    }
    const int64_t n = static_cast<int64_t>(nFeatures_);
    std::string name;
    const auto add = [&](const std::string& key, const Value& value) {
      double x = 0;
      name = key;
      if (value.isString()) {
        name += '=';
        name += value.string();
        x = 1;
      } else if (value.isNull()) {
        x = std::nan("");
      } else if (value.isNumber()) {
        x = value.number();
      } else {
        throw ValueError("'" + column_ + "' has a feature ('" + key + "') whose value isn't a number or a string " +
                         label_);
      }
      if (x == 0) return;
      const int32_t h = murmurhash3(name, 0);
      const int64_t index = h == INT32_MIN ? (INT64_C(2147483647) - (n - 1)) % n : std::abs(int64_t{h}) % n;
      if (alternateSign_) x *= h >= 0 ? 1 : -1;
      out.index.push_back(static_cast<size_t>(index));
      out.value.push_back(x);
    };
    const Value one(1.0);
    switch (input_) {
      case Input::Dict:
        if (!v.isObject()) throw ValueError("'" + column_ + "' must hold a dict of features " + label_);
        for (const auto& kv : v.members()) add(kv.first, kv.second);
        break;
      case Input::Pair:
        if (v.type() != Value::Type::Array && !(v.isArray() && v.size() == 0)) {
          throw ValueError("'" + column_ + "' must hold a list of [name, value] pairs " + label_);
        }
        for (size_t k = 0; k < v.size(); ++k) {
          const Value& pair = v.at(k);
          if (pair.type() != Value::Type::Array || pair.size() != 2 || !pair.at(0).isString()) {
            throw ValueError("'" + column_ + "' must hold a list of [name, value] pairs " + label_);
          }
          add(pair.at(0).string(), pair.at(1));
        }
        break;
      case Input::String:
        if (v.type() != Value::Type::Array && !(v.isArray() && v.size() == 0)) {
          throw ValueError("'" + column_ + "' must hold a list of names " + label_);
        }
        for (size_t k = 0; k < v.size(); ++k) {
          if (!v.at(k).isString()) throw ValueError("'" + column_ + "' must hold a list of names " + label_);
          add(v.at(k).string(), one);
        }
        break;
    }
    sumDuplicates(out, float32_);
  }

 private:
  bool float32_ = false;
  const StringTable& strings_;
  std::string label_;
  std::string column_;
  size_t nFeatures_ = 0;
  bool alternateSign_ = true;
  Input input_ = Input::Dict;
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
    float32_ = float32Output(json);
    const Value& idf = member(json, "idf", path);
    if (!idf.isNull()) {
      idf_ = numbersOf(idf, path + "idf", width, "the vocabulary has terms:");
      for (double v : idf_) {
        if (!std::isfinite(v)) fail("'" + path + "idf' must hold finite numbers");
      }
    }
    norm_ = readNorm(json, path);
    sublinear_ = boolean(json, "sublinear_tf", path);
  }

  bool exact() const { return norm_ != Norm::L2 && !sublinear_; }

  void apply(SparseRow& row) const {
    std::vector<double>& v = row.value;
    if (sublinear_) {
      for (double& x : v) {
        if (float32_) {
          // numpy's float32 log (within its last bit of the rounded double
          // one), then += 1 in float32.
          x = static_cast<double>(static_cast<float>(std::log(x)) + 1.0f);
        } else {
          x = std::log(x);
          x += 1.0;
        }
      }
    }
    if (!idf_.empty()) {
      for (size_t k = 0; k < v.size(); ++k) {
        v[k] *= idf_[row.index[k]];
        if (float32_) v[k] = toFloat32(v[k]);
      }
    }
    normalize(row, norm_, float32_);
  }

 private:
  bool float32_ = false;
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

std::unique_ptr<Transformer> makeHashingVectorizer(const StepInput& in) {
  return std::make_unique<HashingVectorizer>(in);
}

std::unique_ptr<Transformer> makeFeatureHasher(const StepInput& in) {
  return std::make_unique<FeatureHasher>(in);
}

// sklearn.utils.murmurhash3_32(key, seed), for the tests.
int32_t murmurhash3_32(const std::string& key, uint32_t seed) {
  return murmurhash3(key, seed);
}

std::unique_ptr<Transformer> makeTfidfVectorizer(const StepInput& in) {
  return std::make_unique<TfidfVectorizer>(in);
}

std::unique_ptr<Transformer> makeTfidfTransformer(const StepInput& in) {
  return std::make_unique<TfidfTransformer>(in);
}

}  // namespace learnkit

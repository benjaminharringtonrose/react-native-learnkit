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

  void transform(const double* in, double* out) const override {
    std::fill(out, out + outputWidth(), 0.0);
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
    const auto count = [&](const std::string& term) {
      auto it = index_.find(term);
      if (it != index_.end()) out[it->second] += 1.0;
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
    if (binary_) {
      for (size_t j = 0; j < outputWidth(); ++j) {
        if (out[j] != 0) out[j] = 1.0;
      }
    }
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

}  // namespace

std::unique_ptr<Transformer> makeCountVectorizer(const StepInput& in) {
  return std::make_unique<CountVectorizer>(in);
}

}  // namespace learnkit

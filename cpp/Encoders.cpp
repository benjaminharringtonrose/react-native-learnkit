// Category encoders (OneHotEncoder, OrdinalEncoder) and ColumnTransformer.
//
// An encoder's categories are strings (on a string column, matched by their
// ids in the model's StringTable) or numbers (on a number column, matched
// exactly). null in a category list is the missing-value category: NaN
// matches it. The exporter records what sklearn's transform gives for each
// category and for an unknown value, so drop, infrequent categories and
// handle_unknown come down to a lookup.
//
// Core file: C++17.
#include <algorithm>
#include <cmath>
#include <cstdio>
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

using namespace params;

// "%.17g" without trailing noise for whole numbers.
std::string formatNumber(double v) {
  if (std::isnan(v)) return "nan";
  return formatDouble(v);
}

// One column's categories: value -> index in the category list.
class CategoryIndex {
 public:
  // Reads `v`, the column's category list. Strings need a string column,
  // numbers a number column.
  CategoryIndex(const Value& v, const std::string& name, ColumnKind kind, const std::string& column,
                StringTable& strings) {
    if (!v.isArray() || v.size() == 0) fail("'" + name + "' must be a non-empty array of categories");
    size_ = v.size();
    for (size_t k = 0; k < size_; ++k) {
      const std::string item = name + "[" + std::to_string(k) + "]";
      double key = 0;
      std::string text;
      if (v.type() == Value::Type::NumberArray) {
        key = v.numberAt(k);
        text = formatNumber(key);
        checkKind(ColumnKind::Number, kind, item, column);
      } else if (v.at(k).isNull()) {
        if (nan_ >= 0) fail("'" + item + "' repeats the missing-value category (null)");
        nan_ = static_cast<int>(k);
        texts_.push_back("nan");
        values_.push_back(std::nan(""));
        continue;
      } else if (v.at(k).isString()) {
        checkKind(ColumnKind::String, kind, item, column);
        text = v.at(k).string();
        key = strings.intern(text);
      } else if (v.at(k).isNumber()) {
        checkKind(ColumnKind::Number, kind, item, column);
        key = v.at(k).number();
        text = formatNumber(key);
      } else {
        fail("'" + item + "' must be a string, a number or null");
      }
      texts_.push_back(text);
      values_.push_back(key);
      entries_.emplace_back(key, static_cast<int>(k));
    }
    std::sort(entries_.begin(), entries_.end());
    for (size_t k = 1; k < entries_.size(); ++k) {
      if (entries_[k].first == entries_[k - 1].first) {
        fail("'" + name + "' lists category '" + texts_[static_cast<size_t>(entries_[k].second)] + "' twice");
      }
    }
  }

  size_t size() const { return size_; }
  const std::string& text(size_t k) const { return texts_[k]; }
  // Category k as a column holds it: a string's id, a number, or NaN.
  double value(size_t k) const { return values_[k]; }

  // The index of value `v`, or -1 for a value not in the list.
  int find(double v) const {
    if (std::isnan(v)) return nan_;
    auto it = std::lower_bound(entries_.begin(), entries_.end(), std::make_pair(v, -1));
    return it != entries_.end() && it->first == v ? it->second : -1;
  }

 private:
  static void checkKind(ColumnKind want, ColumnKind kind, const std::string& item, const std::string& column) {
    if (want == kind) return;
    fail("'" + item + "' is a " + (want == ColumnKind::String ? "string" : "number") + " but column '" + column +
         "' holds " + (kind == ColumnKind::String ? "category strings" : "numbers"));
  }

  size_t size_ = 0;
  std::vector<std::pair<double, int>> entries_;  // sorted by key
  std::vector<std::string> texts_;               // per category, for names
  std::vector<double> values_;                   // per category
  int nan_ = -1;                                 // index of the null category
};

// Reads "categories": one list per input column.
std::vector<CategoryIndex> readCategories(const StepInput& in) {
  const Value& v = array(in.json, "categories", in.path);
  if (v.size() != in.width()) {
    fail("'" + in.path + "categories' has " + std::to_string(v.size()) +
         " lists but the step receives columns: " + std::to_string(in.width()));
  }
  std::vector<CategoryIndex> out;
  for (size_t j = 0; j < in.width(); ++j) {
    out.emplace_back(v.at(j), in.path + "categories[" + std::to_string(j) + "]", in.kinds[j], in.names[j], in.strings);
  }
  return out;
}

// Per column, per category: a whole number in [lo, hi], or null (-1).
std::vector<std::vector<int>> readPerCategory(const StepInput& in, const char* key,
                                              const std::vector<CategoryIndex>& cats, const std::vector<int>& hi) {
  const Value& v = array(in.json, key, in.path);
  if (v.size() != cats.size()) fail("'" + in.path + key + "' must have one list per column");
  std::vector<std::vector<int>> out(cats.size());
  for (size_t j = 0; j < cats.size(); ++j) {
    const std::string name = in.path + key + "[" + std::to_string(j) + "]";
    const Value& list = v.at(j);
    if (!list.isArray() || list.size() != cats[j].size()) {
      fail("'" + name + "' must have one entry per category (" + std::to_string(cats[j].size()) + ")");
    }
    for (size_t k = 0; k < list.size(); ++k) {
      double d = 0;
      if (list.type() == Value::Type::NumberArray) {
        d = list.numberAt(k);
      } else if (!readNumber(list.at(k), &d)) {
        fail("'" + name + "[" + std::to_string(k) + "]' must be a number or null");
      }
      out[j].push_back(
          std::isnan(d) ? -1 : static_cast<int>(wholeNumber(d, name + "[" + std::to_string(k) + "]", 0, hi[j])));
    }
  }
  return out;
}

// The error for a category the encoder didn't see in fitting.
[[noreturn]] void unknownCategory(const StepBase& step, size_t j, double v) {
  const std::string& column = step.inputNames()[j];
  std::string what = std::isnan(v) ? "is missing (null or NaN), which" : "has a category";
  if (!std::isnan(v) && step.inputKinds()[j] == ColumnKind::Number) what += " (" + formatNumber(v) + ")";
  if (!std::isnan(v)) what += " that";
  throw ValueError("'" + column + "' " + what + " " + step.label() +
                   " didn't see in fitting, and its handle_unknown is 'error'");
}

// ---------------------------------------------------------------------------
// OneHotEncoder
// ---------------------------------------------------------------------------

// Column j gets a block of widths[j] output columns. Category k sets column
// columns[j][k] of the block to 1 (null: the block stays 0, for a dropped
// category); an unknown value sets column unknown[j] (null: all 0), or is an
// error when unknown_error is true (handle_unknown="error").
class OneHotEncoder : public Transformer {
 public:
  explicit OneHotEncoder(const StepInput& in) : Transformer(in), cats_(readCategories(in)) {
    const size_t n = in.width();
    const std::vector<int64_t> widths = integers(in.json, "widths", in.path, n, 0, 1 << 20);
    std::vector<int> hi(n);
    for (size_t j = 0; j < n; ++j) {
      widths_.push_back(static_cast<size_t>(widths[j]));
      hi[j] = static_cast<int>(widths[j]) - 1;
    }
    columns_ = readPerCategory(in, "columns", cats_, hi);
    unknownError_ = boolean(in.json, "unknown_error", in.path);
    const Value& unknown = member(in.json, "unknown", in.path);
    const std::vector<double> u = numbersOf(unknown, in.path + "unknown", n, "the step receives columns:");
    for (size_t j = 0; j < n; ++j) {
      unknown_.push_back(std::isnan(u[j]) ? -1
                                          : static_cast<int>(wholeNumber(
                                                u[j], in.path + "unknown[" + std::to_string(j) + "]", 0, hi[j])));
    }
    for (size_t j = 0; j < n; ++j) {
      // Each output column is set by a category (several, for an infrequent
      // group) or by unknown values, as in scikit-learn. So a block is never
      // wider than what the file's category lists use, and a few bytes can't
      // claim a million columns.
      std::vector<int> firstCategory(widths_[j], -1);
      for (size_t k = 0; k < cats_[j].size(); ++k) {
        const int c = columns_[j][k];
        if (c >= 0 && firstCategory[static_cast<size_t>(c)] < 0)
          firstCategory[static_cast<size_t>(c)] = static_cast<int>(k);
      }
      for (size_t c = 0; c < widths_[j]; ++c) {
        if (firstCategory[c] < 0 && unknown_[j] != static_cast<int>(c)) {
          fail("'" + in.path + "widths[" + std::to_string(j) + "]' is " + std::to_string(widths_[j]) + " but column " +
               std::to_string(c) + " of the block is set by no category and not by unknown values");
        }
        // Named after the first category that sets it.
        outputNames_.push_back(firstCategory[c] < 0
                                   ? in.names[j] + "_infrequent_sklearn"
                                   : in.names[j] + "_" + cats_[j].text(static_cast<size_t>(firstCategory[c])));
        outputKinds_.push_back(ColumnKind::Number);
      }
    }
  }

  bool acceptsStrings() const override { return true; }

  void transform(const double* in, double* out) const override {
    for (size_t j = 0; j < widths_.size(); ++j) {
      std::fill(out, out + widths_[j], 0.0);
      const int k = cats_[j].find(in[j]);
      int c = -1;
      if (k >= 0) {
        c = columns_[j][static_cast<size_t>(k)];
      } else if (unknownError_) {
        unknownCategory(*this, j, in[j]);
      } else {
        c = unknown_[j];
      }
      if (c >= 0) out[c] = 1.0;
      out += widths_[j];
    }
  }

  // scikit-learn's: per block, the category of its first largest column;
  // a block summing to 0 gives the dropped category, or missing (None) with
  // handle_unknown="ignore", or is an error. Not with infrequent categories
  // (a column several categories set), where scikit-learn gives
  // "infrequent_sklearn".
  bool hasInverse() const override {
    for (size_t j = 0; j < widths_.size(); ++j) {
      if (unknown_[j] >= 0) return false;
      std::vector<int> seen(widths_[j], 0);
      for (int c : columns_[j]) {
        if (c >= 0 && seen[static_cast<size_t>(c)]++) return false;
      }
    }
    return true;
  }
  void inverseTransform(const double* in, double* out) const override {
    for (size_t j = 0; j < widths_.size(); ++j) {
      const size_t w = widths_[j];
      int dropped = -1;
      std::vector<int> categoryOf(w, -1);
      for (size_t k = 0; k < cats_[j].size(); ++k) {
        const int c = columns_[j][k];
        if (c < 0) {
          dropped = static_cast<int>(k);
        } else {
          categoryOf[static_cast<size_t>(c)] = static_cast<int>(k);
        }
      }
      double sum = 0;
      for (size_t c = 0; c < w; ++c) sum += in[c];
      if (w == 0 || sum == 0) {
        if (dropped >= 0) {
          out[j] = cats_[j].value(static_cast<size_t>(dropped));
        } else if (!unknownError_) {
          out[j] = std::nan("");
        } else {
          throw ValueError("'" + inputNames()[j] + "' can't be inverted: its one-hot block of " + label() +
                           " is all zeros, and its handle_unknown is 'error'");
        }
      } else {
        size_t best = 0;
        for (size_t c = 0; c < w; ++c) {
          if (std::isnan(in[c])) {  // numpy's argmax stops at the first NaN
            best = c;
            break;
          }
          if (in[c] > in[best]) best = c;
        }
        out[j] = cats_[j].value(static_cast<size_t>(categoryOf[best]));
      }
      in += w;
    }
  }

 private:
  std::vector<CategoryIndex> cats_;
  std::vector<size_t> widths_;
  std::vector<std::vector<int>> columns_;
  std::vector<int> unknown_;
  bool unknownError_ = true;
};

// ---------------------------------------------------------------------------
// OrdinalEncoder
// ---------------------------------------------------------------------------

// Category k of column j becomes codes[j][k] (null: NaN, sklearn's
// encoded_missing_value for the missing category). An unknown value becomes
// unknown_value (null: NaN), or is an error when unknown_error is true.
class OrdinalEncoder : public Transformer {
 public:
  explicit OrdinalEncoder(const StepInput& in) : Transformer(in), cats_(readCategories(in)) {
    const Value& v = array(in.json, "codes", in.path);
    if (v.size() != cats_.size()) fail("'" + in.path + "codes' must have one list per column");
    for (size_t j = 0; j < cats_.size(); ++j) {
      const Value& list = v.at(j);
      if (!list.isArray() || list.size() != cats_[j].size()) {
        fail("'" + in.path + "codes[" + std::to_string(j) + "]' must have one entry per category (" +
             std::to_string(cats_[j].size()) + ")");
      }
      codes_.push_back(numberArray(list, in.path + "codes[" + std::to_string(j) + "]"));
    }
    unknownError_ = boolean(in.json, "unknown_error", in.path);
    unknownValue_ = number(in.json, "unknown_value", in.path);
    outputNames_ = in.names;
    outputKinds_.assign(in.width(), ColumnKind::Number);
  }

  bool acceptsStrings() const override { return true; }

  void transform(const double* in, double* out) const override {
    for (size_t j = 0; j < codes_.size(); ++j) {
      const int k = cats_[j].find(in[j]);
      if (k >= 0) {
        out[j] = codes_[j][static_cast<size_t>(k)];
      } else if (unknownError_) {
        unknownCategory(*this, j, in[j]);
      } else {
        out[j] = unknownValue_;
      }
    }
  }

  // scikit-learn's: the missing category's code (encoded_missing_value)
  // gives it back; unknown_value gives missing (None); any other code k,
  // truncated to an integer, gives category k. Not with infrequent
  // categories (codes that aren't the category's index). A code outside the
  // categories is an error (numpy would wrap a negative one).
  bool hasInverse() const override {
    for (size_t j = 0; j < codes_.size(); ++j) {
      const int missing = cats_[j].find(std::nan(""));
      for (size_t k = 0; k < codes_[j].size(); ++k) {
        if (static_cast<int>(k) != missing && codes_[j][k] != static_cast<double>(k)) return false;
      }
    }
    return true;
  }
  InverseInput inverseInput() const override { return InverseInput::AllowNaN; }
  void inverseTransform(const double* in, double* out) const override {
    for (size_t j = 0; j < codes_.size(); ++j) {
      const double code = in[j];
      const int missing = cats_[j].find(std::nan(""));
      if (missing >= 0) {
        const double m = codes_[j][static_cast<size_t>(missing)];
        if (code == m || (std::isnan(code) && std::isnan(m))) {
          out[j] = std::nan("");
          continue;
        }
      }
      if (!unknownError_ && (code == unknownValue_ || (std::isnan(code) && std::isnan(unknownValue_)))) {
        out[j] = std::nan("");
        continue;
      }
      const double k = std::trunc(code);
      if (!(k >= 0 && k < static_cast<double>(cats_[j].size()))) {
        throw ValueError("'" + inputNames()[j] + "' has code " + formatNumber(code) + ", which no category of " +
                         label() + " has");
      }
      out[j] = cats_[j].value(static_cast<size_t>(k));
    }
  }

 private:
  std::vector<CategoryIndex> cats_;
  std::vector<std::vector<double>> codes_;
  bool unknownError_ = true;
  double unknownValue_ = 0;
};

// ---------------------------------------------------------------------------
// TargetEncoder
// ---------------------------------------------------------------------------

// "unknown" holds target_mean_: one value, or one per class for a
// multiclass target (K values). Category k of column j becomes the K values
// encodings[j][k]; a value not among the categories (missing included,
// unless NaN is a category) becomes "unknown". Each column gives K output
// columns, side by side, in sklearn's order.
class TargetEncoder : public Transformer {
 public:
  explicit TargetEncoder(const StepInput& in) : Transformer(in), cats_(readCategories(in)) {
    unknown_ = numberArray(member(in.json, "unknown", in.path), in.path + "unknown");
    const size_t k = unknown_.size();
    if (k == 0) fail("'" + in.path + "unknown' must not be empty");
    const Value& v = array(in.json, "encodings", in.path);
    if (v.size() != cats_.size()) fail("'" + in.path + "encodings' must have one list per column");
    for (size_t j = 0; j < cats_.size(); ++j) {
      const std::string name = in.path + "encodings[" + std::to_string(j) + "]";
      const Value& list = v.at(j);
      if (!list.isArray() || list.size() != cats_[j].size() || (list.size() > 0 && list.type() != Value::Type::Array)) {
        fail("'" + name + "' must have one list per category (" + std::to_string(cats_[j].size()) + ")");
      }
      std::vector<double> flat;
      for (size_t c = 0; c < list.size(); ++c) {
        const std::string item = name + "[" + std::to_string(c) + "]";
        const std::vector<double> values = numbersOf(list.at(c), item, k, "'unknown' has");
        if (values.size() != k) fail("'" + item + "' must have " + std::to_string(k) + " values");
        flat.insert(flat.end(), values.begin(), values.end());
      }
      encodings_.push_back(std::move(flat));
      for (size_t c = 0; c < k; ++c) {
        outputNames_.push_back(k == 1 ? in.names[j] : in.names[j] + "_" + std::to_string(c));
        outputKinds_.push_back(ColumnKind::Number);
      }
    }
  }

  bool acceptsStrings() const override { return true; }

  void transform(const double* in, double* out) const override {
    const size_t k = unknown_.size();
    for (size_t j = 0; j < cats_.size(); ++j) {
      const int c = cats_[j].find(in[j]);
      const double* src = c >= 0 ? &encodings_[j][static_cast<size_t>(c) * k] : unknown_.data();
      std::copy(src, src + k, out);
      out += k;
    }
  }

 private:
  std::vector<CategoryIndex> cats_;
  std::vector<std::vector<double>> encodings_;  // per column: categories x K
  std::vector<double> unknown_;
};

// ---------------------------------------------------------------------------
// ColumnTransformer
// ---------------------------------------------------------------------------

// "transformers": in output order, each {name, columns, steps}: the input
// columns it selects, and the transformers it runs on them in order (none:
// passthrough). The outputs are put side by side. Input columns no
// transformer selects are dropped (remainder="drop"). An optional "weight"
// (transformer_weights; schema_version 4) multiplies the branch's output,
// as scikit-learn's `res * weight`.
//
// FeatureUnion is the same with every branch reading every column (no
// "columns").
class ColumnTransformer : public Transformer {
 public:
  ColumnTransformer(const StepInput& in, bool unionOfAll) : Transformer(in) {
    const Value& list = array(in.json, "transformers", in.path);
    if (list.size() == 0) fail("'" + in.path + "transformers' must not be empty");
    for (size_t b = 0; b < list.size(); ++b) {
      const std::string bp = in.path + "transformers[" + std::to_string(b) + "].";
      const Value& json = list.at(b);
      if (!json.isObject()) fail("'" + in.path + "transformers[" + std::to_string(b) + "]' must be an object");
      Branch branch;
      branch.name = string(json, "name", bp);
      std::vector<int64_t> cols;
      if (unionOfAll) {
        for (size_t c = 0; c < in.width(); ++c) cols.push_back(static_cast<int64_t>(c));
      } else {
        cols = integers(json, "columns", bp, 0, 0, static_cast<int64_t>(in.width()) - 1);
        if (cols.empty()) fail("'" + bp + "columns' must not be empty");
      }
      const Value* weight = json.find("weight");
      if (weight && !weight->isNull()) {
        branch.weighted = true;
        branch.weight = number(json, "weight", bp);
        if (!std::isfinite(branch.weight)) fail("'" + bp + "weight' must be a finite number");
      }
      ColumnNames names;
      std::vector<ColumnKind> kinds;
      for (int64_t c : cols) {
        branch.columns.push_back(static_cast<size_t>(c));
        names.push_back(in.names[static_cast<size_t>(c)]);
        kinds.push_back(in.kinds[static_cast<size_t>(c)]);
      }
      const Value& steps = array(json, "steps", bp);
      for (size_t k = 0; k < steps.size(); ++k) {
        const std::string sp = bp + "steps[" + std::to_string(k) + "]";
        const Value& sj = steps.at(k);
        if (!sj.isObject()) fail("'" + sp + "' must be an object");
        const std::string& type = string(sj, "type", sp + ".");
        StepInput inner{
            sj,    sp + ".", in.label + ", '" + branch.name + "' step " + std::to_string(k) + " (" + type + ")",
            names, kinds,    in.strings,
            0,     {}};
        auto t = makeTransformer(type, inner);
        names = t->outputNames();
        kinds = t->outputKinds();
        branch.maxWidth = std::max(branch.maxWidth, t->outputWidth());
        branch.steps.push_back(std::move(t));
      }
      branch.maxWidth = std::max(branch.maxWidth, branch.columns.size());
      branch.width = names.size();
      maxWidth_ = std::max(maxWidth_, branch.maxWidth);
      outputNames_.append(names, branch.name + "__");
      outputKinds_.insert(outputKinds_.end(), kinds.begin(), kinds.end());
      branches_.push_back(std::move(branch));
    }
    if (outputWidth() == 0) fail("'" + in.path + "transformers' output no columns");
  }

  bool acceptsMissing() const override { return true; }
  bool acceptsInfinite() const override { return true; }  // the branches check their own inputs
  bool acceptsStrings() const override { return true; }
  bool acceptsText() const override { return true; }
  bool mayBeUnsettled() const override {
    for (const Branch& branch : branches_) {
      for (const auto& t : branch.steps) {
        if (t->mayBeUnsettled()) return true;
      }
    }
    return false;
  }
  bool unsettled(const double* in) const override {
    std::vector<double> a(maxWidth_), b(maxWidth_);
    for (const Branch& branch : branches_) {
      for (size_t c = 0; c < branch.columns.size(); ++c) a[c] = in[branch.columns[c]];
      const double* cur = a.data();
      for (const auto& t : branch.steps) {
        if (t->unsettled(cur)) return true;
        double* next = cur == a.data() ? b.data() : a.data();
        t->transform(cur, next);
        cur = next;
      }
    }
    return false;
  }
  bool exact() const override {
    for (const Branch& branch : branches_) {
      for (const auto& t : branch.steps) {
        if (!t->exact()) return false;
      }
    }
    return true;
  }

  // The largest magnitude of any branch's last step.
  double magnitude(const double* in) const override {
    std::vector<double> a(maxWidth_), b(maxWidth_);
    double m = 1.0;
    for (const Branch& branch : branches_) {
      for (size_t c = 0; c < branch.columns.size(); ++c) a[c] = in[branch.columns[c]];
      const double* cur = a.data();
      for (size_t k = 0; k < branch.steps.size(); ++k) {
        const auto& t = branch.steps[k];
        if (k + 1 == branch.steps.size()) m = std::max(m, t->magnitude(cur) * std::max(1.0, std::fabs(branch.weight)));
        double* next = cur == a.data() ? b.data() : a.data();
        t->transform(cur, next);
        cur = next;
      }
    }
    return m;
  }

  void transform(const double* in, double* out) const override {
    std::vector<double> a(maxWidth_), b(maxWidth_);
    for (const Branch& branch : branches_) {
      for (size_t c = 0; c < branch.columns.size(); ++c) a[c] = in[branch.columns[c]];
      const double* cur = a.data();
      for (const auto& t : branch.steps) {
        t->check(cur);
        double* next = cur == a.data() ? b.data() : a.data();
        t->transform(cur, next);
        cur = next;
      }
      if (branch.weighted) {
        for (size_t c = 0; c < branch.width; ++c) out[c] = cur[c] * branch.weight;
      } else {
        std::copy(cur, cur + branch.width, out);
      }
      out += branch.width;
    }
  }

 private:
  struct Branch {
    std::string name;
    std::vector<size_t> columns;
    std::vector<std::unique_ptr<Transformer>> steps;
    size_t width = 0;     // output columns
    size_t maxWidth = 0;  // widest row along the way
    bool weighted = false;
    double weight = 1;
  };

  std::vector<Branch> branches_;
  size_t maxWidth_ = 0;
};

// ---------------------------------------------------------------------------
// DictVectorizer
// ---------------------------------------------------------------------------

// Each input column is one of the dicts' keys (the model's optional
// features: an absent key reads as 0, or as an unknown string). Each output
// column is a key's number (feature_names_ "key"), or 1 where a key holds a
// string ("key=value") and 0 elsewhere:
//   "columns": [{"feature": input column, "value": null or the string}]
// A key's NaN (None in Python) stays NaN in its number column and matches no
// string; a string the vectorizer didn't see sets nothing, as in scikit-learn.
class DictVectorizer : public Transformer {
 public:
  explicit DictVectorizer(const StepInput& in) : Transformer(in), strings_(in.strings) {
    const std::string& path = in.path;
    label_ = in.label;
    const std::string& separator = string(in.json, "separator", path);
    const Value& list = array(in.json, "columns", path);
    if (list.size() == 0) fail("'" + path + "columns' must not be empty");
    if (list.size() > kMaxOutputColumns) {
      fail("'" + path + "columns' has more than " + std::to_string(kMaxOutputColumns) + " columns");
    }
    std::vector<std::pair<size_t, double>> seen;
    for (size_t k = 0; k < list.size(); ++k) {
      const std::string item = path + "columns[" + std::to_string(k) + "].";
      if (!list.at(k).isObject()) fail("'" + path + "columns[" + std::to_string(k) + "]' must be an object");
      const Value& c = list.at(k);
      const size_t j = static_cast<size_t>(
          wholeNumber(number(c, "feature", item), item + "feature", 0, static_cast<int64_t>(in.width()) - 1));
      const Value& value = member(c, "value", item);
      Column col{j, std::nan("")};
      if (value.isNull()) {
        if (in.kinds[j] != ColumnKind::Number) {
          fail("'" + item + "value' is null (the key's number) but '" + in.names[j] + "' holds category strings");
        }
        outputNames_.push_back(in.names[j]);
      } else if (value.isString()) {
        if (in.kinds[j] == ColumnKind::Hashed) {
          // A key that holds lists of strings (0.22): a hashed feature, a
          // JSON array, each string counted in its column.
          auto list = std::find_if(lists_.begin(), lists_.end(), [&](const auto& l) { return l.first == j; });
          if (list == lists_.end()) list = lists_.insert(lists_.end(), {j, {}});
          list->second.emplace(value.string(), columns_.size());
          col.list = true;
        } else if (in.kinds[j] != ColumnKind::String) {
          fail("'" + item + "value' is a string but '" + in.names[j] + "' holds numbers");
        }
        col.value = in.strings.intern(value.string());
        outputNames_.push_back(in.names[j] + separator + value.string());
      } else {
        fail("'" + item + "value' must be a string or null");
      }
      seen.emplace_back(j, std::isnan(col.value) ? -2.0 : col.value);
      outputKinds_.push_back(ColumnKind::Number);
      columns_.push_back(col);
    }
    std::sort(seen.begin(), seen.end());
    for (size_t k = 1; k < seen.size(); ++k) {
      if (seen[k] == seen[k - 1]) fail("'" + path + "columns' lists '" + in.names[seen[k].first] + "' twice");
    }
    // "sparse" (from 0.19): scikit-learn gives a sparse matrix (the
    // default), so the steps after it that have sparse arithmetic of their
    // own use it.
    if (const Value* sparse = in.json.find("sparse"); sparse && !sparse->isNull()) {
      if (sparse->type() != Value::Type::Bool) fail("'" + path + "sparse' must be true or false");
      sparse_ = sparse->number() != 0;
    }
    // "fit_dtype": "float32" (0.22): dtype=np.float32, the values stored as float32.
    if (const Value* f = in.json.find("fit_dtype"); f && f->isString() && f->string() == "float32") float32_ = true;
  }

  bool acceptsMissing() const override { return true; }
  bool acceptsInfinite() const override { return true; }
  bool acceptsStrings() const override { return true; }
  bool acceptsText() const override { return !lists_.empty(); }  // hashed columns: lists

  void transform(const double* in, double* out) const override {
    for (size_t k = 0; k < columns_.size(); ++k) out[k] = valueOf(columns_[k], in);
    countLists(in, out);
    if (float32_) {
      for (size_t k = 0; k < columns_.size(); ++k) out[k] = static_cast<double>(static_cast<float>(out[k]));
    }
  }

  // The columns that aren't 0 (a NaN is stored).
  bool sparseOutput() const override { return sparse_; }
  void transformToSparse(const double* in, SparseRow& out) const override {
    if (!lists_.empty()) {
      std::vector<double> dense(columns_.size());
      transform(in, dense.data());
      out.reset(columns_.size());
      for (size_t k = 0; k < dense.size(); ++k) {
        if (dense[k] != 0) {
          out.index.push_back(k);
          out.value.push_back(dense[k]);
        }
      }
      return;
    }
    out.reset(columns_.size());
    for (size_t k = 0; k < columns_.size(); ++k) {
      const double v = valueOf(columns_[k], in);
      if (v != 0) {
        out.index.push_back(k);
        out.value.push_back(float32_ ? static_cast<double>(static_cast<float>(v)) : v);
      }
    }
  }

 private:
  bool float32_ = false;
  struct Column {
    size_t feature;
    double value;  // the string's id, or NaN for the key's number
    bool list = false;  // a list key's string: countLists() fills it
  };
  static double valueOf(const Column& c, const double* in) {
    if (c.list) return 0;
    return std::isnan(c.value) ? in[c.feature] : (in[c.feature] == c.value ? 1.0 : 0.0);
  }

  // Each list key's strings, as _add_iterable_element counts them: 1 per
  // string the vocabulary has (a repeated one adds up), others ignored. A
  // missing or absent list adds nothing.
  void countLists(const double* in, double* out) const {
    for (const auto& [j, columns] : lists_) {
      const double id = in[j];
      if (std::isnan(id) || id == kUnknownString) continue;
      const std::string* json = textOf(strings_, id);
      if (!json) continue;
      Value v;
      try {
        v = parseJson(json->data(), json->size());
      } catch (const std::exception& e) {
        throw ValueError("'" + inputNames()[j] + "' doesn't hold a list " + label_ + ": " + e.what());
      }
      if (!v.isArray()) throw ValueError("'" + inputNames()[j] + "' must be a list of strings " + label_);
      for (size_t i = 0; i < v.size(); ++i) {
        if (!v.at(i).isString()) {
          throw ValueError("'" + inputNames()[j] + "' must be a list of strings " + label_ + " (item " +
                           std::to_string(i) + " isn't one)");
        }
        const auto hit = columns.find(v.at(i).string());
        if (hit != columns.end()) out[hit->second] += 1;
      }
    }
  }

  std::vector<Column> columns_;
  // The list keys: feature, and its strings' columns.
  std::vector<std::pair<size_t, std::unordered_map<std::string, size_t>>> lists_;
  const StringTable& strings_;
  std::string label_;
  bool sparse_ = false;
};

}  // namespace

std::unique_ptr<Transformer> makeDictVectorizer(const StepInput& in) {
  return std::make_unique<DictVectorizer>(in);
}

std::unique_ptr<Transformer> makeOneHotEncoder(const StepInput& in) {
  return std::make_unique<OneHotEncoder>(in);
}

std::unique_ptr<Transformer> makeOrdinalEncoder(const StepInput& in) {
  return std::make_unique<OrdinalEncoder>(in);
}

std::unique_ptr<Transformer> makeTargetEncoder(const StepInput& in) {
  return std::make_unique<TargetEncoder>(in);
}

std::unique_ptr<Transformer> makeColumnTransformer(const StepInput& in) {
  return std::make_unique<ColumnTransformer>(in, false);
}

std::unique_ptr<Transformer> makeFeatureUnion(const StepInput& in) {
  return std::make_unique<ColumnTransformer>(in, true);
}

}  // namespace learnkit

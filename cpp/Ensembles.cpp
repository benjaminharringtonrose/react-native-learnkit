// Steps that hold whole pipelines: VotingClassifier, VotingRegressor,
// StackingClassifier, StackingRegressor.
//
// Each member is a pipeline of its own ({"name", "steps"}), read by
// readNestedPipeline() (Model.cpp) with the same checks as the top-level
// pipeline, and run by PipelineEstimator. A classifier member was fitted on
// the encoded labels (0 to n_classes - 1), so its class indices are the
// ensemble's.
//
// Core file: C++17.
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstring>
#include <string>
#include <vector>

#include "Model.h"
#include "Params.h"
#include "Steps.h"

// Same operations in the same order as scikit-learn, never fused.
#if defined(__clang__)
#pragma clang fp contract(off)
#endif

namespace learnkit {

namespace {

using namespace params;

// scipy's interp1d (linear) at v, with x increasing and v in its range
// (one point: its y everywhere, as IsotonicRegression's f_).
double interpolate(const std::vector<double>& x, const std::vector<double>& y, double v) {
  const size_t n = x.size();
  if (n == 1) return y[0];
  size_t i = static_cast<size_t>(std::lower_bound(x.begin(), x.end(), v) - x.begin());
  i = std::min(std::max<size_t>(i, 1), n - 1);
  const double xlo = x[i - 1], xhi = x[i];
  return ((v - xlo) / (xhi - xlo)) * y[i] + ((xhi - v) / (xhi - xlo)) * y[i - 1];
}

// The two rows a nested pipeline writes between its steps, zeroed: on the
// stack when they are small. An ensemble runs one per member per row, and
// allocating them was most of a small member's time.
struct Rows {
  static constexpr size_t kInline = 64;
  double inlined[2 * kInline];
  std::vector<double> heap;
  double* a;
  double* b;
  explicit Rows(size_t width) {
    if (width <= kInline) {
      std::memset(inlined, 0, 2 * width * sizeof(double));
      a = inlined;
    } else {
      heap.resize(2 * width);
      a = heap.data();
    }
    b = a + width;
  }
  Rows(const Rows&) = delete;
  Rows& operator=(const Rows&) = delete;
};

class PipelineEstimator : public Estimator {
 public:
  PipelineEstimator(const StepInput& in, std::vector<std::unique_ptr<Transformer>> transformers,
                    std::unique_ptr<Estimator> estimator)
      : Estimator(in), transformers_(std::move(transformers)), estimator_(std::move(estimator)) {
    width_ = std::max(inputWidth(), estimator_->inputWidth());
    for (const auto& t : transformers_) width_ = std::max(width_, t->outputWidth());
  }

  // Each step checks its own input.
  bool acceptsMissing() const override { return true; }
  bool acceptsInfinite() const override { return true; }
  bool acceptsStrings() const override { return true; }
  bool acceptsText() const override { return true; }

  bool isClassifier() const override { return estimator_->isClassifier(); }
  bool supports(Method m) const override { return estimator_->supports(m); }
  size_t width(Method m) const override { return estimator_->width(m); }

  void compute(Method m, const double* x, double* out) const override {
    Rows rows(width_);
    estimator_->compute(m, forward(x, rows, true), out);
  }
  double magnitude(const double* x) const override {
    Rows rows(width_);
    return estimator_->magnitude(forward(x, rows, false));
  }
  double transformMagnitude(const double* x) const override {
    Rows rows(width_);
    return estimator_->transformMagnitude(forward(x, rows, false));
  }
  bool predictScores(const double* x, std::vector<double>& out) const override {
    Rows rows(width_);
    return estimator_->predictScores(forward(x, rows, false), out);
  }
  std::vector<std::string> transformNames() const override { return estimator_->transformNames(); }
  bool unsettled(const double* x) const override {
    Rows rows(width_);
    return estimator_->unsettled(forward(x, rows, false));
  }

 private:
  // The row the estimator sees, as Inference.cpp's forwardRow() makes it.
  const double* forward(const double* x, Rows& rows, bool check) const {
    const double* cur = x;
    auto next = [&] { return cur == rows.a ? rows.b : rows.a; };
    for (const auto& t : transformers_) {
      if (check) t->check(cur);
      double* out = next();
      t->transform(cur, out);
      cur = out;
    }
    if (check) estimator_->check(cur);
    if (estimator_->float32Input()) {
      double* out = next();
      for (size_t j = 0; j < estimator_->inputWidth(); ++j) out[j] = toFloat32(cur[j]);
      cur = out;
    }
    return cur;
  }

  std::vector<std::unique_ptr<Transformer>> transformers_;
  std::unique_ptr<Estimator> estimator_;
  size_t width_ = 0;
};

struct Member {
  std::string name;
  std::unique_ptr<Estimator> pipeline;
};

// "estimators": [{"name", "steps"}], each a pipeline for `task`.
std::vector<Member> readMembers(const StepInput& in, Task task, const std::string& owner) {
  const Value& list = array(in.json, "estimators", in.path);
  if (list.size() == 0) fail("'" + in.path + "estimators' must not be empty");
  std::vector<Member> members;
  for (size_t i = 0; i < list.size(); ++i) {
    const std::string path = in.path + "estimators[" + std::to_string(i) + "].";
    if (!list.at(i).isObject()) fail("'" + in.path + "estimators[" + std::to_string(i) + "]' must be an object");
    Member m;
    m.name = string(list.at(i), "name", path);
    m.pipeline = readNestedPipeline(list.at(i), path, in.label + ", estimator '" + m.name + "'", in, task, owner);
    members.push_back(std::move(m));
  }
  return members;
}

// "weights": null, or one finite number per member.
std::vector<double> readWeights(const StepInput& in, size_t n) {
  const Value& v = member(in.json, "weights", in.path);
  if (v.isNull()) return {};
  std::vector<double> w = numbersOf(v, in.path + "weights", n, "'estimators' has");
  for (size_t i = 0; i < w.size(); ++i) {
    if (!std::isfinite(w[i])) fail("'" + in.path + "weights[" + std::to_string(i) + "]' must be a finite number");
  }
  return w;
}

// Whether any member leaves row x unsettled (selfTest() skips it).
bool anyUnsettled(const std::vector<Member>& members, const double* x) {
  for (const auto& member : members) {
    if (member.pipeline->unsettled(x)) return true;
  }
  return false;
}

double largestMagnitude(const std::vector<Member>& members, const double* x) {
  double m = 1.0;
  for (const auto& member : members) m = std::fmax(m, member.pipeline->magnitude(x));
  return m;
}

size_t argmax(const std::vector<double>& v) {
  size_t best = 0;
  for (size_t k = 1; k < v.size(); ++k) {
    if (v[k] > v[best]) best = k;
  }
  return best;
}

// np.average over the members of `values` (one row of `width` per member,
// member-major), with or without weights: the sum in member order, then a
// division by the count or by the sum of the weights.
void average(const std::vector<double>& values, size_t width, const std::vector<double>& weights, double* out) {
  const size_t n = values.size() / width;
  for (size_t k = 0; k < width; ++k) {
    double sum = 0;
    for (size_t i = 0; i < n; ++i) sum += weights.empty() ? values[i * width + k] : values[i * width + k] * weights[i];
    out[k] = sum;
  }
  double scale = static_cast<double>(n);
  if (!weights.empty()) {
    scale = 0;
    for (double w : weights) scale += w;
  }
  for (size_t k = 0; k < width; ++k) out[k] /= scale;
}

// "voting": "soft" (predict is the argmax of the averaged probabilities) or
// "hard" (the class with the most votes, weighted, the first on a tie).
class VotingClassifier : public Estimator {
 public:
  explicit VotingClassifier(const StepInput& in) : Estimator(in), classes_(in.numClasses) {
    const std::string& voting = string(in.json, "voting", in.path);
    if (voting != "soft" && voting != "hard") fail("'" + in.path + "voting' must be \"soft\" or \"hard\"");
    soft_ = voting == "soft";
    members_ = readMembers(in, Task::Classification, "VotingClassifier");
    weights_ = readWeights(in, members_.size());
    for (const auto& m : members_) {
      if (soft_ && !m.pipeline->supports(Method::PredictProba)) {
        fail(in.label + ", estimator '" + m.name + "' has no predict_proba, which soft voting needs");
      }
    }
  }

  bool acceptsMissing() const override { return true; }
  bool acceptsInfinite() const override { return true; }
  bool acceptsStrings() const override { return true; }
  bool acceptsText() const override { return true; }
  bool isClassifier() const override { return true; }
  bool supports(Method m) const override {
    return m == Method::Predict || m == Method::Transform || (soft_ && m == Method::PredictProba);
  }
  size_t width(Method m) const override {
    if (m == Method::Transform) return soft_ ? members_.size() * classes_ : members_.size();
    return m == Method::Predict ? 1 : classes_;
  }

  void compute(Method m, const double* x, double* out) const override {
    if (m == Method::Transform) {
      // Each member's probabilities (soft) or class (hard), side by side.
      for (size_t i = 0; i < members_.size(); ++i) {
        members_[i].pipeline->compute(soft_ ? Method::PredictProba : Method::Predict, x, out);
        out += soft_ ? classes_ : 1;
      }
      return;
    }
    std::vector<double> scores;
    predictScores(x, scores);
    if (m == Method::PredictProba) {
      std::copy(scores.begin(), scores.end(), out);
    } else {
      out[0] = static_cast<double>(argmax(scores));
    }
  }

  double magnitude(const double* x) const override { return largestMagnitude(members_, x); }
  bool unsettled(const double* x) const override { return anyUnsettled(members_, x); }

  std::vector<std::string> transformNames() const override {
    std::vector<std::string> names;
    for (const auto& m : members_) {
      if (!soft_) names.push_back("votingclassifier_" + m.name);
      for (size_t k = 0; soft_ && k < classes_; ++k) names.push_back("votingclassifier_" + m.name + std::to_string(k));
    }
    return names;
  }

  // Soft: the averaged probabilities. Hard: the (weighted) votes per class.
  bool predictScores(const double* x, std::vector<double>& out) const override {
    out.assign(classes_, 0.0);
    if (soft_) {
      std::vector<double> probas(members_.size() * classes_);
      for (size_t i = 0; i < members_.size(); ++i) {
        members_[i].pipeline->compute(Method::PredictProba, x, &probas[i * classes_]);
      }
      average(probas, classes_, weights_, out.data());
    } else {
      for (size_t i = 0; i < members_.size(); ++i) {
        double label = 0;
        members_[i].pipeline->compute(Method::Predict, x, &label);
        out[static_cast<size_t>(label)] += weights_.empty() ? 1.0 : weights_[i];
      }
    }
    return true;
  }

 private:
  size_t classes_;
  bool soft_ = true;
  std::vector<Member> members_;
  std::vector<double> weights_;
};

// predict: the (weighted) average of the members' predictions.
class VotingRegressor : public Estimator {
 public:
  explicit VotingRegressor(const StepInput& in) : Estimator(in) {
    members_ = readMembers(in, Task::Regression, "VotingRegressor");
    weights_ = readWeights(in, members_.size());
  }

  bool acceptsMissing() const override { return true; }
  bool acceptsInfinite() const override { return true; }
  bool acceptsStrings() const override { return true; }
  bool acceptsText() const override { return true; }
  bool isClassifier() const override { return false; }
  bool supports(Method m) const override { return m == Method::Predict || m == Method::Transform; }
  size_t width(Method m) const override { return m == Method::Transform ? members_.size() : 1; }

  // transform: each member's prediction.
  void compute(Method m, const double* x, double* out) const override {
    std::vector<double> predictions(members_.size());
    for (size_t i = 0; i < members_.size(); ++i) members_[i].pipeline->compute(Method::Predict, x, &predictions[i]);
    if (m == Method::Transform) {
      std::copy(predictions.begin(), predictions.end(), out);
    } else {
      average(predictions, 1, weights_, out);
    }
  }

  double magnitude(const double* x) const override { return largestMagnitude(members_, x); }
  bool unsettled(const double* x) const override { return anyUnsettled(members_, x); }

  std::vector<std::string> transformNames() const override {
    std::vector<std::string> names;
    for (const auto& m : members_) names.push_back("votingregressor_" + m.name);
    return names;
  }

 private:
  std::vector<Member> members_;
  std::vector<double> weights_;
};

// The final estimator reads the members' outputs ("stack_methods", one per
// member), a classifier's two probabilities cut to the second, then the
// step's own input when "passthrough" is true.
class Stacking : public Estimator {
 public:
  Stacking(const StepInput& in, bool classifier) : Estimator(in), classifier_(classifier) {
    const Task task = classifier ? Task::Classification : Task::Regression;
    const std::string owner = classifier ? "StackingClassifier" : "StackingRegressor";
    members_ = readMembers(in, task, owner);
    const Value& methods = array(in.json, "stack_methods", in.path);
    if (methods.size() != members_.size()) {
      fail("'" + in.path + "stack_methods' must have one entry per estimator (" + std::to_string(members_.size()) +
           ")");
    }
    StepInput meta = in;
    meta.names.clear();
    meta.kinds.clear();
    for (size_t i = 0; i < members_.size(); ++i) {
      const std::string where = in.path + "stack_methods[" + std::to_string(i) + "]";
      if (!methods.at(i).isString()) fail("'" + where + "' must be a string");
      const std::string& name = methods.at(i).string();
      Output o;
      if (!methodFromName(name, &o.method) ||
          (o.method != Method::Predict && o.method != Method::PredictProba && o.method != Method::DecisionFunction)) {
        fail("'" + where + "' must be predict_proba, decision_function or predict");
      }
      const Estimator& p = *members_[i].pipeline;
      if (!p.supports(o.method)) fail(in.label + ", estimator '" + members_[i].name + "' has no " + name);
      o.width = p.width(o.method);
      // Two probabilities sum to 1: sklearn keeps the second.
      if (o.method == Method::PredictProba && in.numClasses == 2) o.skip = 1;
      // sklearn's get_feature_names_out: the lowercased class, the member,
      // and a column number when the member gives more than one.
      const std::string prefix = (classifier ? "stackingclassifier_" : "stackingregressor_") + members_[i].name;
      for (size_t k = o.skip; k < o.width; ++k) {
        meta.names.push_back(o.width - o.skip == 1 ? prefix : prefix + std::to_string(k - o.skip));
        meta.kinds.push_back(ColumnKind::Number);
      }
      outputs_.push_back(o);
    }
    passthrough_ = boolean(in.json, "passthrough", in.path);
    if (passthrough_) {
      for (size_t j = 0; j < inputWidth(); ++j) {
        if (inputKinds()[j] != ColumnKind::Number) {
          fail(in.label + " passes its input through to the final estimator, but its column '" + inputNames()[j] +
               "' holds " + (inputKinds()[j] == ColumnKind::Text ? "text" : "category strings"));
        }
        meta.kinds.push_back(ColumnKind::Number);
      }
      meta.names.append(inputNames());
    }
    metaNames_ = meta.names;
    const Value& final = member(in.json, "final_estimator", in.path);
    if (!final.isObject()) fail("'" + in.path + "final_estimator' must be an object");
    final_ = readNestedPipeline(final, in.path + "final_estimator.", in.label + ", final estimator", meta, task, owner);
  }

  bool acceptsMissing() const override { return true; }
  bool acceptsInfinite() const override { return true; }
  bool acceptsStrings() const override { return !passthrough_; }
  bool acceptsText() const override { return !passthrough_; }
  bool isClassifier() const override { return classifier_; }
  bool supports(Method m) const override {
    if (m == Method::Transform) return true;
    if (!classifier_) return m == Method::Predict;
    return (m == Method::Predict || m == Method::PredictProba || m == Method::DecisionFunction) && final_->supports(m);
  }
  size_t width(Method m) const override { return m == Method::Transform ? metaNames_.size() : final_->width(m); }

  // transform: the row the final estimator reads.
  void compute(Method m, const double* x, double* out) const override {
    std::vector<double> row = metaRow(x);
    if (m == Method::Transform) {
      std::copy(row.begin(), row.end(), out);
    } else {
      final_->compute(m, row.data(), out);
    }
  }

  std::vector<std::string> transformNames() const override { return metaNames_.toVector(); }

  double magnitude(const double* x) const override {
    std::vector<double> row = metaRow(x);
    return std::fmax(final_->magnitude(row.data()), largestMagnitude(members_, x));
  }
  bool unsettled(const double* x) const override {
    return anyUnsettled(members_, x) || final_->unsettled(metaRow(x).data());
  }

  bool predictScores(const double* x, std::vector<double>& out) const override {
    std::vector<double> row = metaRow(x);
    return final_->predictScores(row.data(), out);
  }

 private:
  struct Output {
    Method method = Method::Predict;
    size_t width = 0;
    size_t skip = 0;
  };

  std::vector<double> metaRow(const double* x) const {
    std::vector<double> row;
    row.reserve(metaNames_.size());
    std::vector<double> out;
    for (size_t i = 0; i < members_.size(); ++i) {
      const Output& o = outputs_[i];
      out.resize(o.width);
      members_[i].pipeline->compute(o.method, x, out.data());
      row.insert(row.end(), out.begin() + static_cast<std::ptrdiff_t>(o.skip), out.end());
    }
    if (passthrough_) row.insert(row.end(), x, x + inputWidth());
    return row;
  }

  bool classifier_;
  std::vector<Member> members_;
  std::vector<Output> outputs_;
  bool passthrough_ = false;
  ColumnNames metaNames_;
  std::unique_ptr<Estimator> final_;
};

// One binary classifier per class ("estimators", named by class), each
// scoring its class with "response" (decision_function, or the second
// probability of predict_proba). predict: the class with the largest score,
// the first on a tie (the last with "ties": "last", scikit-learn before
// 1.8); with two classes there is one member, and class 1 wins when its
// score is above 0 (decision_function) or 0.5.
class OneVsRest : public Estimator {
 public:
  explicit OneVsRest(const StepInput& in) : Estimator(in), classes_(in.numClasses) {
    const std::string& response = string(in.json, "response", in.path);
    if (response != "decision_function" && response != "predict_proba") {
      fail("'" + in.path + "response' must be \"decision_function\" or \"predict_proba\"");
    }
    decision_ = response == "decision_function";
    if (const Value* ties = in.json.find("ties")) {
      if (!ties->isString() || (ties->string() != "first" && ties->string() != "last")) {
        fail("'" + in.path + "ties' must be \"first\" or \"last\"");
      }
      lastTie_ = ties->string() == "last";
    }
    if (const Value* zero = in.json.find("zero_sum")) {
      if (!zero->isString() || (zero->string() != "zero" && zero->string() != "nan")) {
        fail("'" + in.path + "zero_sum' must be \"zero\" or \"nan\"");
      }
      zeroSumNaN_ = zero->string() == "nan";
    }
    // Multilabel (output.classes per output, each [0, 1]): a member per
    // label, each label 1 where its member's score passes the threshold.
    multilabel_ = !in.outputClasses.empty();
    if (multilabel_) {
      for (size_t k = 0; k < in.outputClasses.size(); ++k) {
        if (in.outputClasses[k] != 2) {
          fail(in.label + " is multilabel, so 'output.classes[" + std::to_string(k) + "]' must have two classes");
        }
      }
      classes_ = in.outputClasses.size();
    }
    StepInput binary = in;
    binary.numClasses = 2;
    binary.outputClasses.clear();
    members_ = readMembers(binary, Task::Classification, "OneVsRestClassifier");
    const size_t expected = classes_ == 2 && !multilabel_ ? 1 : classes_;
    if (members_.size() != expected) {
      fail("'" + in.path + "estimators' must have " + std::to_string(expected) + " entries (one per class" +
           (classes_ == 2 ? ", one for two classes)" : ")"));
    }
    for (const auto& m : members_) {
      if (!m.pipeline->supports(decision_ ? Method::DecisionFunction : Method::PredictProba)) {
        fail(in.label + ", estimator '" + m.name + "' has no " + response);
      }
      proba_ = proba_ && m.pipeline->supports(Method::PredictProba);
      decisionFunction_ = decisionFunction_ && m.pipeline->supports(Method::DecisionFunction);
    }
  }

  bool acceptsMissing() const override { return true; }
  bool acceptsInfinite() const override { return true; }
  bool acceptsStrings() const override { return true; }
  bool acceptsText() const override { return true; }
  bool isClassifier() const override { return true; }
  bool supports(Method m) const override {
    return m == Method::Predict || (m == Method::PredictProba && proba_) ||
           (m == Method::DecisionFunction && decisionFunction_);
  }
  size_t width(Method m) const override {
    if (m == Method::Predict) return multilabel_ ? classes_ : 1;
    if (m == Method::DecisionFunction) return members_.size();
    return classes_;
  }

  void compute(Method m, const double* x, double* out) const override {
    if (m == Method::DecisionFunction) {
      for (size_t i = 0; i < members_.size(); ++i) members_[i].pipeline->compute(m, x, &out[i]);
      return;
    }
    if (multilabel_) {
      // Each member's own answer: predict_proba its second probability, not
      // divided by the row's sum; predict 1 above the threshold.
      if (m == Method::PredictProba) {
        std::vector<double> p(2);
        for (size_t i = 0; i < members_.size(); ++i) {
          members_[i].pipeline->compute(Method::PredictProba, x, p.data());
          out[i] = p[1];
        }
        return;
      }
      const std::vector<double> scores = scoresOf(x);
      for (size_t i = 0; i < scores.size(); ++i) out[i] = scores[i] > (decision_ ? 0.0 : 0.5) ? 1 : 0;
      return;
    }
    if (m == Method::PredictProba) {
      // Each member's second probability; two classes: [1 - p, p]. Rows
      // that don't sum to 0 are divided by their sum; one that does stays,
      // or with "zero_sum": "nan" (scikit-learn before 1.7) is 0 / 0.
      std::vector<double> p(2);
      for (size_t i = 0; i < members_.size(); ++i) {
        members_[i].pipeline->compute(Method::PredictProba, x, p.data());
        out[i] = p[1];
      }
      if (members_.size() == 1) {
        out[1] = out[0];
        out[0] = 1 - out[1];
      }
      double sum = 0;
      for (size_t k = 0; k < classes_; ++k) sum += out[k];
      if (sum != 0 || zeroSumNaN_) {
        for (size_t k = 0; k < classes_; ++k) out[k] /= sum;
      }
      return;
    }
    std::vector<double> scores = scoresOf(x);
    if (members_.size() == 1) {
      out[0] = scores[0] > (decision_ ? 0.0 : 0.5) ? 1 : 0;
    } else if (lastTie_) {
      // scikit-learn before 1.8: a running maximum, and the last member
      // whose score equals it.
      size_t best = 0;
      for (size_t i = 1; i < scores.size(); ++i) {
        if (scores[i] >= scores[best]) best = i;
      }
      out[0] = static_cast<double>(best);
    } else {
      out[0] = static_cast<double>(argmax(scores));
    }
  }

  double magnitude(const double* x) const override { return largestMagnitude(members_, x); }
  bool unsettled(const double* x) const override { return anyUnsettled(members_, x); }

  bool predictScores(const double* x, std::vector<double>& out) const override {
    if (multilabel_) return false;
    out = scoresOf(x);
    if (out.size() == 1 && !decision_) out[0] -= 0.5;
    return true;
  }

 private:
  std::vector<double> scoresOf(const double* x) const {
    std::vector<double> scores(members_.size());
    std::vector<double> p(2);
    for (size_t i = 0; i < members_.size(); ++i) {
      if (decision_) {
        members_[i].pipeline->compute(Method::DecisionFunction, x, &scores[i]);
      } else {
        members_[i].pipeline->compute(Method::PredictProba, x, p.data());
        scores[i] = p[1];
      }
    }
    return scores;
  }

  size_t classes_;
  bool decision_ = true;
  bool proba_ = true;
  bool decisionFunction_ = true;
  bool lastTie_ = false;     // "ties": "last"
  bool zeroSumNaN_ = false;  // "zero_sum": "nan"
  bool multilabel_ = false;  // output.classes per label
  std::vector<Member> members_;
};

// OutputCodeClassifier: a binary estimator per code-book column, each
// scored as multiclass._predict_binary scores it ("response":
// decision_function, or predict_proba's second column); predict is the class
// whose code-book row ("code_book", one per class) is nearest in Euclidean
// distance, the first on a tie (pairwise_distances_argmin).
class OutputCode : public Estimator {
 public:
  explicit OutputCode(const StepInput& in) : Estimator(in), classes_(in.numClasses) {
    const std::string& response = string(in.json, "response", in.path);
    if (response != "decision_function" && response != "predict_proba") {
      fail("'" + in.path + "response' must be \"decision_function\" or \"predict_proba\"");
    }
    decision_ = response == "decision_function";
    StepInput binary = in;
    binary.numClasses = 2;
    members_ = readMembers(binary, Task::Classification, "OutputCodeClassifier");
    for (const auto& m : members_) {
      if (!m.pipeline->supports(decision_ ? Method::DecisionFunction : Method::PredictProba)) {
        fail(in.label + ", estimator '" + m.name + "' has no " + response);
      }
    }
    const Value& book = array(in.json, "code_book", in.path);
    if (book.size() != classes_) {
      fail("'" + in.path + "code_book' must have one row per class (" + std::to_string(classes_) + ")");
    }
    for (size_t c = 0; c < classes_; ++c) {
      const std::string key = in.path + "code_book[" + std::to_string(c) + "]";
      const std::vector<double> row = numbersOf(book.at(c), key, members_.size(), "'estimators' has");
      for (size_t j = 0; j < row.size(); ++j) {
        if (!std::isfinite(row[j])) fail("'" + key + "[" + std::to_string(j) + "]' must be a finite number");
      }
      book_.insert(book_.end(), row.begin(), row.end());
    }
  }

  bool acceptsMissing() const override { return true; }
  bool acceptsInfinite() const override { return true; }
  bool acceptsStrings() const override { return true; }
  bool acceptsText() const override { return true; }
  bool isClassifier() const override { return true; }
  bool supports(Method m) const override { return m == Method::Predict; }
  size_t width(Method) const override { return 1; }

  void compute(Method, const double* x, double* out) const override {
    out[0] = static_cast<double>(nearest(scores(x)).first);
  }

  double magnitude(const double* x) const override {
    // Distances are sums of squares of the scores and code values.
    double m = largestMagnitude(members_, x);
    for (double s : scores(x)) m = std::fmax(m, s * s);
    for (double c : book_) m = std::fmax(m, c * c);
    return m;
  }
  // A row whose two nearest rows are within rounding of each other: scikit-learn
  // finds the nearest by ||y||^2 - 2 y.c + ||c||^2, whose rounding decides it.
  bool unsettled(const double* x) const override {
    if (anyUnsettled(members_, x)) return true;
    const std::vector<double> y = scores(x);
    return nearest(y).second <= 1e-9 * magnitude(x) * static_cast<double>(members_.size());
  }

 private:
  std::vector<double> scores(const double* x) const {
    std::vector<double> s(members_.size()), p(2);
    for (size_t i = 0; i < members_.size(); ++i) {
      if (decision_) {
        members_[i].pipeline->compute(Method::DecisionFunction, x, &s[i]);
      } else {
        members_[i].pipeline->compute(Method::PredictProba, x, p.data());
        s[i] = p[1];
      }
    }
    return s;
  }

  // The nearest class, and its lead over the next (squared distances).
  std::pair<size_t, double> nearest(const std::vector<double>& y) const {
    const size_t n = members_.size();
    size_t best = 0;
    double d1 = INFINITY, d2 = INFINITY;
    for (size_t c = 0; c < classes_; ++c) {
      double d = 0;
      for (size_t j = 0; j < n; ++j) {
        const double diff = y[j] - book_[c * n + j];
        d += diff * diff;
      }
      if (d < d1) {
        d2 = d1;
        d1 = d;
        best = c;
      } else if (d < d2) {
        d2 = d;
      }
    }
    return {best, d2 - d1};
  }

  size_t classes_;
  bool decision_ = true;
  std::vector<Member> members_;
  std::vector<double> book_;  // classes x estimators
};

// CalibratedClassifierCV with method "sigmoid", "isotonic" or "temperature":
// the mean over "calibrated" (one per fold) of each fold's calibrated
// probabilities. A temperature fold has no calibrators but "beta" and, for
// predict_proba, "proba_logits": how probabilities become logits ("log":
// log(p + 1e-12), scikit-learn 1.8 and 1.9; "multinomial": p clipped to
// [eps, 1 - eps], then log(p / geometric mean), 1.10); its probabilities are
// softmax(beta * logits), a binary decision d giving the logits [-d, d].
class Calibrated : public Estimator {
 public:
  explicit Calibrated(const StepInput& in) : Estimator(in), classes_(in.numClasses) {
    const std::string& method = string(in.json, "method", in.path);
    if (method != "sigmoid" && method != "isotonic" && method != "temperature") {
      fail("'" + in.path + "method' must be \"sigmoid\", \"isotonic\" or \"temperature\"");
    }
    sigmoid_ = method == "sigmoid";
    temperature_ = method == "temperature";
    const Value& list = array(in.json, "calibrated", in.path);
    if (list.size() == 0) fail("'" + in.path + "calibrated' must not be empty");
    for (size_t f = 0; f < list.size(); ++f) {
      const std::string path = in.path + "calibrated[" + std::to_string(f) + "].";
      const Value& json = list.at(f);
      Fold fold;
      const std::string& response = string(json, "response", path);
      if (response != "decision_function" && response != "predict_proba") {
        fail("'" + path + "response' must be \"decision_function\" or \"predict_proba\"");
      }
      fold.decision = response == "decision_function";
      fold.logit = boolean(json, "logit", path);
      // The member's classes, as indices into the model's.
      const Value& cv = member(json, "classes", path);
      const std::vector<int64_t> cls =
          integers(json, "classes", path, cv.isArray() ? cv.size() : 0, 0, static_cast<int64_t>(classes_) - 1);
      if (cls.size() < 2) fail("'" + path + "classes' must list at least two classes");
      for (int64_t c : cls) fold.classes.push_back(static_cast<size_t>(c));
      StepInput inner = in;
      inner.numClasses = cls.size();
      fold.pipeline = readNestedPipeline(json, path, in.label + ", calibrated classifier " + std::to_string(f), inner,
                                         Task::Classification, "CalibratedClassifierCV");
      fold.columns = cls.size() == 2 ? 1 : cls.size();
      if (!fold.pipeline->supports(fold.decision ? Method::DecisionFunction : Method::PredictProba)) {
        fail(in.label + ", calibrated classifier " + std::to_string(f) + " has no " + response);
      }
      if (temperature_) {
        if (cls.size() != classes_) fail("'" + path + "classes' must list every class for temperature scaling");
        fold.beta = number(json, "beta", path);
        if (!std::isfinite(fold.beta)) fail("'" + path + "beta' must be a finite number");
        fold.slope = std::fmax(1.0, std::fabs(fold.beta));
        if (!fold.decision) {
          const std::string& logits = string(json, "proba_logits", path);
          if (logits != "log" && logits != "multinomial") {
            fail("'" + path + "proba_logits' must be \"log\" or \"multinomial\"");
          }
          fold.multinomial = logits == "multinomial";
          fold.logit = true;  // for the tolerance: logs of probabilities
        }
      } else {
        readCalibrators(json, path, fold);
      }
      folds_.push_back(std::move(fold));
    }
  }

  bool acceptsMissing() const override { return true; }
  bool acceptsInfinite() const override { return true; }
  bool acceptsStrings() const override { return true; }
  bool acceptsText() const override { return true; }
  bool isClassifier() const override { return true; }
  bool supports(Method m) const override { return m == Method::Predict || m == Method::PredictProba; }
  size_t width(Method m) const override { return m == Method::Predict ? 1 : classes_; }

  void compute(Method m, const double* x, double* out) const override {
    std::vector<double> mean;
    predictScores(x, mean);
    if (m == Method::PredictProba) {
      std::copy(mean.begin(), mean.end(), out);
    } else {
      out[0] = static_cast<double>(argmax(mean));
    }
  }

  bool unsettled(const double* x) const override {
    for (const auto& fold : folds_) {
      if (fold.pipeline->unsettled(x)) return true;
    }
    return false;
  }

  // The member's scale, times the steepest calibrator, times the logit's
  // slope 1 / (p (1 - p)) where the probabilities go through a logit: near 0
  // or 1 it turns a last-bit difference in p into a large one.
  double magnitude(const double* x) const override {
    double m = 1.0;
    for (const auto& fold : folds_) {
      double f = fold.pipeline->magnitude(x) * fold.slope;
      if (fold.logit) {
        std::vector<double> p(fold.pipeline->width(Method::PredictProba));
        fold.pipeline->compute(Method::PredictProba, x, p.data());
        double steepest = 1.0;
        for (double v : p) {
          v = std::min(std::max(v, DBL_EPSILON), 1 - DBL_EPSILON);
          steepest = std::fmax(steepest, 1 / (v * (1 - v)));
        }
        f *= steepest;
      }
      m = std::fmax(m, f);
    }
    return m;
  }

  // The mean calibrated probabilities.
  bool predictScores(const double* x, std::vector<double>& out) const override {
    out.assign(classes_, 0.0);
    std::vector<double> proba(classes_);
    for (const auto& fold : folds_) {
      calibrate(fold, x, proba.data());
      for (size_t k = 0; k < classes_; ++k) out[k] += proba[k];
    }
    for (size_t k = 0; k < classes_; ++k) out[k] /= static_cast<double>(folds_.size());
    return true;
  }

 private:
  struct Calibrator {
    double a = 0, b = 0;       // sigmoid: expit(-(a * v + b))
    std::vector<double> x, y;  // isotonic: thresholds, interpolated
    double low = 0, high = 0;  // isotonic: the input is clipped to these
  };
  struct Fold {
    std::unique_ptr<Estimator> pipeline;
    bool decision = true;
    bool logit = false;
    std::vector<size_t> classes;
    size_t columns = 0;
    std::vector<Calibrator> calibrators;
    double slope = 1.0;        // the steepest calibrator, for the tolerance
    double beta = 1.0;         // temperature
    bool multinomial = false;  // temperature, predict_proba: scikit-learn 1.10's logits
  };

  void readCalibrators(const Value& json, const std::string& path, Fold& fold) {
    const Value& list = array(json, "calibrators", path);
    if (list.size() != fold.columns) {
      fail("'" + path + "calibrators' must have " + std::to_string(fold.columns) + " entries (one per score)");
    }
    for (size_t c = 0; c < list.size(); ++c) {
      const std::string cp = path + "calibrators[" + std::to_string(c) + "].";
      const Value& cj = list.at(c);
      Calibrator cal;
      if (sigmoid_) {
        cal.a = number(cj, "a", cp);
        cal.b = number(cj, "b", cp);
        if (!std::isfinite(cal.a) || !std::isfinite(cal.b)) fail("'" + cp + "a' and 'b' must be finite numbers");
        fold.slope = std::fmax(fold.slope, std::fabs(cal.a));
      } else {
        cal.x = numbers(cj, "x", cp, 0);
        cal.y = numbers(cj, "y", cp, cal.x.size());
        cal.low = number(cj, "low", cp);
        cal.high = number(cj, "high", cp);
        if (cal.x.empty()) fail("'" + cp + "x' must not be empty");
        for (size_t i = 0; i < cal.x.size(); ++i) {
          if (!std::isfinite(cal.x[i]) || !std::isfinite(cal.y[i])) {
            fail("'" + cp + "x' and 'y' must hold finite numbers");
          }
          if (i > 0 && !(cal.x[i] > cal.x[i - 1])) fail("'" + cp + "x' must be increasing");
          if (i > 0) {
            fold.slope = std::fmax(fold.slope, std::fabs(cal.y[i] - cal.y[i - 1]) / (cal.x[i] - cal.x[i - 1]));
          }
        }
      }
      fold.calibrators.push_back(std::move(cal));
    }
  }

  double apply(const Calibrator& c, double v) const {
    if (sigmoid_) return expitOf(-(c.a * v + c.b));
    // IsotonicRegression(out_of_bounds="clip"): np.clip, then scipy's
    // interp1d (linear).
    if (v < c.low) v = c.low;
    if (v > c.high) v = c.high;
    return interpolate(c.x, c.y, v);
  }

  static double expitOf(double v) { return 1.0 / (1.0 + std::exp(-v)); }

  // _TemperatureScaling.predict on the fold's scores: logits, then
  // sklearn.utils.extmath.softmax(beta * logits).
  void temperatureScale(const Fold& fold, std::vector<double>& scores, double* proba) const {
    const size_t n = classes_;
    std::vector<double> z(n);
    if (fold.decision) {
      if (n == 2) {
        z[0] = -scores[0];
        z[1] = scores[0];
      } else {
        z = scores;
      }
    } else if (fold.multinomial) {
      std::vector<double> p(n);
      if (n == 2) {
        const double q = std::min(std::max(scores[1], DBL_EPSILON), 1 - DBL_EPSILON);
        p[0] = 1.0 - q;
        p[1] = q;
      } else {
        for (size_t k = 0; k < n; ++k) p[k] = std::min(std::max(scores[k], DBL_EPSILON), 1 - DBL_EPSILON);
      }
      // scipy.stats.gmean: exp(mean(log(p))).
      std::vector<double> logs(n);
      for (size_t k = 0; k < n; ++k) logs[k] = std::log(p[k]);
      const double gm = std::exp(numpySum(logs.data(), n) / static_cast<double>(n));
      for (size_t k = 0; k < n; ++k) z[k] = std::log(p[k] / gm);
    } else {
      if (n == 2) {
        scores[0] = 1 - scores[1];
      }
      for (size_t k = 0; k < n; ++k) z[k] = std::log(scores[k] + 1e-12);
    }
    for (size_t k = 0; k < n; ++k) z[k] = fold.beta * z[k];
    double max = z[0];
    for (size_t k = 1; k < n; ++k) max = std::fmax(max, z[k]);
    for (size_t k = 0; k < n; ++k) z[k] = std::exp(z[k] - max);
    const double sum = numpySum(z.data(), n);
    for (size_t k = 0; k < n; ++k) {
      proba[k] = z[k] / sum;
      if (proba[k] > 1.0 && proba[k] <= 1.0 + 1e-5) proba[k] = 1.0;
    }
  }

  void calibrate(const Fold& fold, const double* x, double* proba) const {
    std::vector<double> scores(fold.decision ? fold.pipeline->width(Method::DecisionFunction)
                                             : fold.pipeline->width(Method::PredictProba));
    fold.pipeline->compute(fold.decision ? Method::DecisionFunction : Method::PredictProba, x, scores.data());
    if (temperature_) {
      temperatureScale(fold, scores, proba);
      return;
    }
    // A binary member's probabilities: the second only.
    if (!fold.decision && fold.columns == 1) scores.erase(scores.begin());
    std::fill(proba, proba + classes_, 0.0);
    for (size_t c = 0; c < fold.columns; ++c) {
      double v = scores[c];
      if (fold.logit) {
        // scikit-learn 1.10: probabilities clipped to [eps, 1 - eps], then
        // scipy.special.logit.
        v = std::min(std::max(v, DBL_EPSILON), 1 - DBL_EPSILON);
        v = std::log(v / (1 - v));
      }
      const size_t k = classes_ == 2 ? fold.classes[c] + 1 : fold.classes[c];
      if (k < classes_) proba[k] = apply(fold.calibrators[c], v);
    }
    if (classes_ == 2) {
      proba[0] = 1.0 - proba[1];
    } else {
      const double denominator = numpySum(proba, classes_);
      for (size_t k = 0; k < classes_; ++k) {
        proba[k] = denominator != 0 ? proba[k] / denominator : 1.0 / static_cast<double>(classes_);
      }
    }
    for (size_t k = 0; k < classes_; ++k) {
      if (proba[k] > 1.0 && proba[k] <= 1.0 + 1e-5) proba[k] = 1.0;
    }
  }

  size_t classes_;
  bool sigmoid_ = true;
  bool temperature_ = false;
  std::vector<Fold> folds_;
};

// IsotonicRegression: predict and transform are the same, on one column.
// out_of_bounds "clip" clips v to [X_min_, X_max_] first; "nan" gives NaN
// outside the thresholds; "raise" refuses such a v, as interp1d does.
class IsotonicRegression : public Estimator {
 public:
  explicit IsotonicRegression(const StepInput& in) : Estimator(in) {
    if (in.width() != 1) fail(in.label + " takes one column (got " + std::to_string(in.width()) + ")");
    const Value& xv = member(in.json, "x", in.path);
    const size_t n = xv.isArray() || xv.type() == Value::Type::NumberArray ? xv.size() : 0;
    if (n == 0) fail("'" + in.path + "x' must be a non-empty list of numbers");
    x_ = numbersOf(xv, in.path + "x", n, "'x' has");
    y_ = numbersOf(member(in.json, "y", in.path), in.path + "y", n, "'x' has");
    for (size_t i = 0; i < n; ++i) {
      if (!std::isfinite(x_[i]) || !std::isfinite(y_[i])) fail("'" + in.path + "x' and 'y' must hold finite numbers");
      if (i > 0 && !(x_[i] > x_[i - 1])) fail("'" + in.path + "x' must be increasing");
      scale_ = std::fmax(scale_, std::fabs(y_[i]));
    }
    const std::string& bounds = string(in.json, "out_of_bounds", in.path);
    if (bounds == "clip") {
      bounds_ = Bounds::Clip;
      low_ = number(in.json, "low", in.path);
      high_ = number(in.json, "high", in.path);
      if (!(std::isfinite(low_) && std::isfinite(high_) && low_ <= high_)) {
        fail("'" + in.path + "low' and 'high' must be finite numbers, low <= high");
      }
    } else if (bounds == "nan") {
      bounds_ = Bounds::Nan;
    } else if (bounds == "raise") {
      bounds_ = Bounds::Raise;
    } else {
      fail("'" + in.path + "out_of_bounds' must be \"clip\", \"nan\" or \"raise\"");
    }
  }

  bool isClassifier() const override { return false; }
  bool supports(Method m) const override { return m == Method::Predict || m == Method::Transform; }
  size_t width(Method) const override { return 1; }

  void compute(Method, const double* x, double* out) const override {
    double v = x[0];
    if (x_.size() > 1 || bounds_ == Bounds::Clip) {
      if (bounds_ == Bounds::Clip) {
        v = std::fmin(std::fmax(v, low_), high_);
      } else if (v < x_.front() || v > x_.back()) {
        if (bounds_ == Bounds::Raise) {
          throw ValueError("'" + inputNames()[0] + "' is " + formatDouble(v) + ", outside the range " + label() +
                           " was fitted on (" + formatDouble(x_.front()) + " to " + formatDouble(x_.back()) + ")");
        }
        out[0] = std::nan("");
        return;
      }
    }
    out[0] = interpolate(x_, y_, v);
  }

  double magnitude(const double*) const override { return std::fmax(1.0, scale_); }

 private:
  enum class Bounds { Clip, Nan, Raise };
  std::vector<double> x_, y_;
  Bounds bounds_ = Bounds::Clip;
  double low_ = 0, high_ = 0, scale_ = 0;
};

// sklearn.utils.extmath.softmax for one row: minus the largest, exp, then
// divided by the sum (numpy's order).
void softmaxRow(double* v, size_t n) {
  double max = v[0];
  for (size_t k = 1; k < n; ++k) max = std::fmax(max, v[k]);
  for (size_t k = 0; k < n; ++k) v[k] = std::exp(v[k] - max);
  const double sum = numpySum(v, n);
  for (size_t k = 0; k < n; ++k) v[k] /= sum;
}

// "weights": one finite number per member.
std::vector<double> memberWeights(const StepInput& in, size_t n) {
  std::vector<double> w = numbersOf(member(in.json, "weights", in.path), in.path + "weights", n, "'estimators' has");
  for (size_t i = 0; i < w.size(); ++i) {
    if (!std::isfinite(w[i])) fail("'" + in.path + "weights[" + std::to_string(i) + "]' must be a finite number");
  }
  return w;
}

// AdaBoostClassifier (SAMME): each member's predicted class scores its weight,
// every other class -weight / (n_classes - 1); the decision is their sum
// divided by "norm" (estimator_weights_.sum(), numpy's sum of every weight).
// Two classes: the second class's score minus the first's. The staged
// methods divide each stage's sum by the running sum of the weights, as
// staged_decision_function does, so the last stage can differ from
// decision_function in the last bits, as in scikit-learn.
class AdaBoostClassifier : public Estimator {
 public:
  explicit AdaBoostClassifier(const StepInput& in) : Estimator(in), n_(in.numClasses) {
    if (n_ < 2) fail(in.label + " needs at least two classes");
    members_ = readMembers(in, Task::Classification, "AdaBoostClassifier");
    weights_ = memberWeights(in, members_.size());
    norm_ = number(in.json, "norm", in.path);
    if (!std::isfinite(norm_) || norm_ == 0) fail("'" + in.path + "norm' must be a finite number other than 0");
    for (double w : weights_) scale_ += std::fabs(w);
    scale_ = std::fmax(1.0, scale_ / std::fabs(norm_));
  }

  bool acceptsMissing() const override { return true; }
  bool acceptsInfinite() const override { return true; }
  bool acceptsStrings() const override { return true; }
  bool acceptsText() const override { return true; }
  bool isClassifier() const override { return true; }
  bool supports(Method m) const override {
    return m == Method::Predict || m == Method::PredictProba || m == Method::DecisionFunction ||
           m == Method::StagedPredict || m == Method::StagedPredictProba || m == Method::StagedDecisionFunction;
  }
  size_t width(Method m) const override {
    if (isStaged(m)) return members_.size() * width(stagedBase(m));
    if (m == Method::PredictProba) return n_;
    if (m == Method::DecisionFunction) return n_ == 2 ? 1 : n_;
    return 1;
  }

  void compute(Method m, const double* x, double* out) const override {
    std::vector<size_t> votes(members_.size());
    for (size_t i = 0; i < members_.size(); ++i) {
      double p = 0;
      members_[i].pipeline->compute(Method::Predict, x, &p);
      votes[i] = static_cast<size_t>(p);
    }
    std::vector<double> pred(n_, 0.0);
    const double other = -1.0 / static_cast<double>(n_ - 1);
    if (isStaged(m)) {
      const Method base = stagedBase(m);
      const size_t w = width(base);
      double norm = 0.0;
      for (size_t i = 0; i < members_.size(); ++i) {
        norm += weights_[i];
        add(votes[i], weights_[i], other, pred, i == 0);
        std::vector<double> stage(n_);
        for (size_t k = 0; k < n_; ++k) stage[k] = (n_ == 2 && k == 0 ? -1 * pred[k] : pred[k]) / norm;
        finish(base, stage, out + i * w, true);
      }
      return;
    }
    for (size_t i = 0; i < members_.size(); ++i) add(votes[i], weights_[i], other, pred, false);
    for (size_t k = 0; k < n_; ++k) pred[k] /= norm_;
    if (n_ == 2) pred[0] *= -1;
    finish(m, pred, out, true);
  }

  double magnitude(const double*) const override { return scale_; }
  bool unsettled(const double* x) const override { return anyUnsettled(members_, x); }
  bool predictScores(const double* x, std::vector<double>& out) const override {
    out.resize(width(Method::DecisionFunction));
    compute(Method::DecisionFunction, x, out.data());
    return true;
  }

 private:
  // One member's scores added to the running sum. The ensemble's sum()
  // starts from 0; the staged sum from the first member's scores.
  void add(size_t vote, double w, double other, std::vector<double>& pred, bool first) const {
    for (size_t k = 0; k < n_; ++k) {
      const double v = k == vote ? w : other * w;
      pred[k] = first ? v : pred[k] + v;
    }
  }

  // From the decision's terms (the first negated for two classes, already
  // divided by the norm): decision_function, predict or predict_proba.
  void finish(Method m, std::vector<double>& terms, double* out, bool) const {
    std::vector<double> d(n_ == 2 ? 1 : n_);
    if (n_ == 2) {
      d[0] = terms[0] + terms[1];
    } else {
      d = terms;
    }
    if (m == Method::DecisionFunction) {
      std::copy(d.begin(), d.end(), out);
    } else if (m == Method::Predict) {
      out[0] = static_cast<double>(n_ == 2 ? (d[0] > 0 ? 1 : 0) : argmax(d));
    } else {  // _compute_proba_from_decision
      if (n_ == 2) {
        out[0] = -d[0] / 2;
        out[1] = d[0] / 2;
      } else {
        for (size_t k = 0; k < n_; ++k) out[k] = d[k] / static_cast<double>(n_ - 1);
      }
      softmaxRow(out, n_);
    }
  }

  size_t n_;
  std::vector<Member> members_;
  std::vector<double> weights_;
  double norm_ = 1;
  double scale_ = 1;
};

// AdaBoostRegressor: the weighted median of the members' predictions, as
// _get_median_predict: predictions sorted (ties in member order), the
// weights summed in that order, and the first prediction whose running sum
// reaches half the total. staged_predict: the same over the first i members.
class AdaBoostRegressor : public Estimator {
 public:
  explicit AdaBoostRegressor(const StepInput& in) : Estimator(in) {
    members_ = readMembers(in, Task::Regression, "AdaBoostRegressor");
    weights_ = memberWeights(in, members_.size());
  }

  bool acceptsMissing() const override { return true; }
  bool acceptsInfinite() const override { return true; }
  bool acceptsStrings() const override { return true; }
  bool acceptsText() const override { return true; }
  bool isClassifier() const override { return false; }
  bool supports(Method m) const override { return m == Method::Predict || m == Method::StagedPredict; }
  size_t width(Method m) const override { return m == Method::StagedPredict ? members_.size() : 1; }

  void compute(Method m, const double* x, double* out) const override {
    std::vector<double> p(members_.size());
    for (size_t i = 0; i < members_.size(); ++i) members_[i].pipeline->compute(Method::Predict, x, &p[i]);
    if (m == Method::StagedPredict) {
      for (size_t i = 0; i < members_.size(); ++i) out[i] = median(p, i + 1);
    } else {
      out[0] = median(p, members_.size());
    }
  }

  double magnitude(const double* x) const override { return largestMagnitude(members_, x); }
  bool unsettled(const double* x) const override { return anyUnsettled(members_, x); }

 private:
  double median(const std::vector<double>& p, size_t limit) const {
    std::vector<size_t> order(limit);
    for (size_t i = 0; i < limit; ++i) order[i] = i;
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return p[a] < p[b]; });
    std::vector<double> cdf(limit);
    double sum = 0;
    for (size_t i = 0; i < limit; ++i) {
      sum += weights_[order[i]];
      cdf[i] = sum;
    }
    const double half = 0.5 * cdf[limit - 1];
    for (size_t i = 0; i < limit; ++i) {
      if (cdf[i] >= half) return p[order[i]];
    }
    return p[order[0]];  // argmax of an all-false row
  }

  std::vector<Member> members_;
  std::vector<double> weights_;
};

// numpy's logaddexp.
double logAddExp(double x, double y) {
  if (x == y) return x + 0.693147180559945309417232121458176568;  // NPY_LOGE2
  const double tmp = x - y;
  if (tmp > 0) return x + std::log1p(std::exp(-tmp));
  if (tmp <= 0) return y + std::log1p(std::exp(tmp));
  return tmp;  // NaN
}

// BaggingClassifier, BaggingRegressor: each member reads its "features" (the
// columns of estimators_features_, in that order) and, for a classifier,
// knows "classes" (its classes as indices into the model's: a bootstrap can
// miss some). predict_proba: the members' probabilities (or one vote for the
// predicted class, for a member without predict_proba) summed per class,
// divided by the number of members; predict: its largest. decision_function
// and a regressor's predict: the members' sum divided by their number.
// predict_log_proba with "log_proba": "members" combines the members' log
// probabilities with logaddexp, then subtracts log(n); with "proba", it is
// the log of predict_proba.
class Bagging : public Estimator {
 public:
  Bagging(const StepInput& in, bool classifier) : Estimator(in), classifier_(classifier), n_(in.numClasses) {
    // A regressor of several "targets" (0.22): each member predicts them all,
    // and predict averages each.
    if (const Value* t = in.json.find("targets"); !classifier_ && t && !t->isNull()) {
      targets_ = static_cast<size_t>(wholeNumber(number(in.json, "targets", in.path), in.path + "targets", 1,
                                                 int64_t{1} << 20));
    }
    const Value& list = array(in.json, "estimators", in.path);
    if (list.size() == 0) fail("'" + in.path + "estimators' must not be empty");
    for (size_t i = 0; i < list.size(); ++i) {
      const std::string path = in.path + "estimators[" + std::to_string(i) + "].";
      const Value& json = list.at(i);
      if (!json.isObject()) fail("'" + in.path + "estimators[" + std::to_string(i) + "]' must be an object");
      BagMember m;
      const Value& fv = member(json, "features", path);
      const std::vector<int64_t> features =
          integers(json, "features", path, fv.isArray() ? fv.size() : 0, 0, static_cast<int64_t>(inputWidth()) - 1);
      if (features.empty()) fail("'" + path + "features' must not be empty");
      StepInput sub = in;
      sub.names.clear();
      sub.kinds.clear();
      for (int64_t f : features) {
        m.features.push_back(static_cast<size_t>(f));
        sub.names.push_back(in.names[static_cast<size_t>(f)]);
        sub.kinds.push_back(in.kinds[static_cast<size_t>(f)]);
      }
      if (classifier_) {
        const Value& cv = member(json, "classes", path);
        const std::vector<int64_t> cls =
            integers(json, "classes", path, cv.isArray() ? cv.size() : 0, 0, static_cast<int64_t>(n_) - 1);
        if (cls.empty()) fail("'" + path + "classes' must not be empty");
        for (size_t k = 0; k < cls.size(); ++k) {
          if (k > 0 && cls[k] <= cls[k - 1]) fail("'" + path + "classes' must be increasing");
          m.classes.push_back(static_cast<size_t>(cls[k]));
        }
        sub.numClasses = cls.size();
      }
      const std::string name = string(json, "name", path);
      m.pipeline = readNestedPipeline(json, path, in.label + ", estimator '" + name + "'", sub,
                                      classifier_ ? Task::Classification : Task::Regression,
                                      classifier_ ? "BaggingClassifier" : "BaggingRegressor", targets_);
      if (classifier_) {
        m.proba = m.pipeline->supports(Method::PredictProba);
        const Value& steps = array(json, "steps", path);
        const Value& last = steps.at(steps.size() - 1);
        const Value* type = last.isObject() ? last.find("type") : nullptr;
        if (type && type->isString()) m.logProba = logProbaFor(type->string());
      }
      members_.push_back(std::move(m));
    }
    if (classifier_) {
      const std::string& lp = string(in.json, "log_proba", in.path);
      if (lp != "members" && lp != "proba") fail("'" + in.path + "log_proba' must be \"members\" or \"proba\"");
      memberLogs_ = lp == "members";
      decision_ = true;
      for (const auto& m : members_) {
        if (memberLogs_ &&
            !(m.proba && (m.logProba == Model::LogProba::LogOfProba ||
                          (m.logProba == Model::LogProba::Own && m.pipeline->supports(Method::PredictLogProba))))) {
          fail(in.label + ": 'log_proba' is \"members\" but a member has no predict_log_proba");
        }
        if (!m.pipeline->supports(Method::DecisionFunction) || m.classes.size() != n_) decision_ = false;
      }
    }
  }

  bool acceptsMissing() const override { return true; }
  bool acceptsInfinite() const override { return true; }
  bool acceptsStrings() const override { return true; }
  bool acceptsText() const override { return true; }
  bool isClassifier() const override { return classifier_; }
  bool supports(Method m) const override {
    if (!classifier_) return m == Method::Predict;
    if (m == Method::DecisionFunction) return decision_;
    return m == Method::Predict || m == Method::PredictProba || m == Method::PredictLogProba;
  }
  size_t width(Method m) const override {
    if (m == Method::PredictProba || m == Method::PredictLogProba) return n_;
    if (m == Method::DecisionFunction) return n_ == 2 ? 1 : n_;
    return classifier_ ? 1 : targets_;
  }

  void compute(Method m, const double* x, double* out) const override {
    const double count = static_cast<double>(members_.size());
    std::vector<double> row;
    if (!classifier_ || m == Method::DecisionFunction) {
      const Method each = classifier_ ? Method::DecisionFunction : Method::Predict;
      const size_t w = width(m);
      std::vector<double> sum(w, 0.0), v(w);
      for (const auto& mem : members_) {
        mem.pipeline->compute(each, subRow(mem, x, row), v.data());
        for (size_t k = 0; k < w; ++k) sum[k] += v[k];
      }
      for (size_t k = 0; k < w; ++k) out[k] = sum[k] / count;
      return;
    }
    if (m == Method::PredictLogProba && memberLogs_) {
      std::vector<double> lp(n_, -INFINITY);
      for (const auto& mem : members_) {
        std::vector<double> v(mem.classes.size());
        const double* r = subRow(mem, x, row);
        if (mem.logProba == Model::LogProba::Own) {
          mem.pipeline->compute(Method::PredictLogProba, r, v.data());
        } else {
          mem.pipeline->compute(Method::PredictProba, r, v.data());
          for (double& e : v) e = std::log(e);
        }
        std::vector<double> next = lp;
        for (size_t j = 0; j < mem.classes.size(); ++j) next[mem.classes[j]] = logAddExp(lp[mem.classes[j]], v[j]);
        if (mem.classes.size() != n_) {
          std::vector<bool> seen(n_, false);
          for (size_t c : mem.classes) seen[c] = true;
          for (size_t k = 0; k < n_; ++k) {
            if (!seen[k]) next[k] = logAddExp(lp[k], -INFINITY);
          }
        }
        lp = next;
      }
      const double logN = std::log(count);
      for (size_t k = 0; k < n_; ++k) out[k] = lp[k] - logN;
      return;
    }
    std::vector<double> proba(n_, 0.0);
    probaSum(x, proba);
    for (size_t k = 0; k < n_; ++k) proba[k] /= count;
    if (m == Method::PredictProba) {
      std::copy(proba.begin(), proba.end(), out);
    } else if (m == Method::PredictLogProba) {
      for (size_t k = 0; k < n_; ++k) out[k] = std::log(proba[k]);
    } else {
      out[0] = static_cast<double>(argmax(proba));
    }
  }

  double magnitude(const double* x) const override {
    std::vector<double> row;
    double best = 1.0;
    for (const auto& mem : members_) best = std::fmax(best, mem.pipeline->magnitude(subRow(mem, x, row)));
    return best;
  }
  bool unsettled(const double* x) const override {
    std::vector<double> row;
    for (const auto& mem : members_) {
      if (mem.pipeline->unsettled(subRow(mem, x, row))) return true;
    }
    return false;
  }
  bool predictScores(const double* x, std::vector<double>& out) const override {
    if (!classifier_) return false;
    out.assign(n_, 0.0);
    compute(Method::PredictProba, x, out.data());
    return true;
  }

 private:
  struct BagMember {
    std::unique_ptr<Estimator> pipeline;
    std::vector<size_t> features;
    std::vector<size_t> classes;
    bool proba = false;
    Model::LogProba logProba = Model::LogProba::None;
  };

  static const double* subRow(const BagMember& m, const double* x, std::vector<double>& row) {
    row.resize(m.features.size());
    for (size_t j = 0; j < m.features.size(); ++j) row[j] = x[m.features[j]];
    return row.data();
  }

  // _parallel_predict_proba: probabilities, or a vote.
  void probaSum(const double* x, std::vector<double>& proba) const {
    std::vector<double> row;
    for (const auto& mem : members_) {
      const double* r = subRow(mem, x, row);
      if (mem.proba) {
        std::vector<double> p(mem.classes.size());
        mem.pipeline->compute(Method::PredictProba, r, p.data());
        for (size_t j = 0; j < p.size(); ++j) proba[mem.classes[j]] += p[j];
      } else {
        double c = 0;
        mem.pipeline->compute(Method::Predict, r, &c);
        proba[mem.classes[static_cast<size_t>(c)]] += 1;
      }
    }
  }

  bool classifier_;
  size_t n_;
  size_t targets_ = 1;  // a regressor's (0.22)
  std::vector<BagMember> members_;
  bool memberLogs_ = false;
  bool decision_ = false;
};

// FixedThresholdClassifier, TunedThresholdClassifierCV: a binary classifier
// ("estimator", fitted on the model's labels) whose predict compares the
// positive class's score with "threshold". The score is the positive
// class's probability ("response": "predict_proba") or the decision,
// negated when the positive class is the first ("decision_function");
// "pos_label" is the positive class's index. predict gives it when the score
// is at least the threshold, else the other class. The other methods are the
// estimator's.
class ThresholdClassifier : public Estimator {
 public:
  explicit ThresholdClassifier(const StepInput& in) : Estimator(in) {
    if (in.numClasses != 2) fail(in.label + " needs two classes");
    const Value& est = member(in.json, "estimator", in.path);
    if (!est.isObject()) fail("'" + in.path + "estimator' must be an object");
    estimator_ =
        readNestedPipeline(est, in.path + "estimator.", in.label + ", estimator", in, Task::Classification, in.label);
    const std::string& response = string(in.json, "response", in.path);
    if (response != "decision_function" && response != "predict_proba") {
      fail("'" + in.path + "response' must be \"decision_function\" or \"predict_proba\"");
    }
    decision_ = response == "decision_function";
    if (!estimator_->supports(decision_ ? Method::DecisionFunction : Method::PredictProba)) {
      fail(in.label + ": its estimator has no " + response);
    }
    threshold_ = number(in.json, "threshold", in.path);
    if (!std::isfinite(threshold_)) fail("'" + in.path + "threshold' must be a finite number");
    pos_ = static_cast<size_t>(wholeNumber(number(in.json, "pos_label", in.path), in.path + "pos_label", 0, 1));
    // predict_log_proba is the estimator's: its own, or the log of its
    // probabilities, as its final step has it.
    const Value& steps = array(est, "steps", in.path + "estimator.");
    const Value& last = steps.at(steps.size() - 1);
    const Value* type = last.isObject() ? last.find("type") : nullptr;
    if (type && type->isString()) logProba_ = logProbaFor(type->string());
  }

  bool acceptsMissing() const override { return true; }
  bool acceptsInfinite() const override { return true; }
  bool acceptsStrings() const override { return true; }
  bool acceptsText() const override { return true; }
  bool isClassifier() const override { return true; }
  bool supports(Method m) const override {
    if (m == Method::Predict) return true;
    if (m == Method::PredictProba || m == Method::DecisionFunction) return estimator_->supports(m);
    if (m == Method::PredictLogProba) {
      if (logProba_ == Model::LogProba::Own) return estimator_->supports(m);
      return logProba_ == Model::LogProba::LogOfProba && estimator_->supports(Method::PredictProba);
    }
    return false;
  }
  size_t width(Method m) const override {
    if (m == Method::PredictLogProba) return 2;
    return m == Method::Predict ? 1 : estimator_->width(m);
  }

  void compute(Method m, const double* x, double* out) const override {
    if (m == Method::Predict) {
      out[0] = static_cast<double>(score(x) >= threshold_ ? pos_ : 1 - pos_);
    } else if (m == Method::PredictLogProba && logProba_ == Model::LogProba::LogOfProba) {
      estimator_->compute(Method::PredictProba, x, out);
      for (size_t k = 0; k < 2; ++k) out[k] = std::log(out[k]);
    } else {
      estimator_->compute(m, x, out);
    }
  }

  double magnitude(const double* x) const override { return std::fmax(1.0, estimator_->magnitude(x)); }
  bool unsettled(const double* x) const override { return estimator_->unsettled(x); }

  // One score compared with 0: above it, class 1.
  bool predictScores(const double* x, std::vector<double>& out) const override {
    const double d = score(x) - threshold_;
    out.assign(1, pos_ == 1 ? d : -d);
    return true;
  }

 private:
  // scikit-learn's _get_response_values for a binary classifier.
  double score(const double* x) const {
    if (decision_) {
      double d = 0;
      estimator_->compute(Method::DecisionFunction, x, &d);
      return pos_ == 0 ? -1 * d : d;
    }
    double p[2];
    estimator_->compute(Method::PredictProba, x, p);
    return p[pos_];
  }

  std::unique_ptr<Estimator> estimator_;
  bool decision_ = false;
  double threshold_ = 0;
  size_t pos_ = 1;
  Model::LogProba logProba_ = Model::LogProba::None;
};

// TransformedTargetRegressor: the regressor's prediction, then "inverse",
// operations in order: the inverse of the target's transformation (a numpy
// function, or a fitted scaler's inverse_transform). With several "targets"
// (0.22), the regressor predicts one per target and a scaler's operation
// has a value per target. Or (0.22) "transformer": transformer steps on the
// targets (any with an inverse_transform here), whose inverses run last step
// first on the regressor's prediction, which has the last step's width.
class TransformedTarget : public Estimator {
 public:
  explicit TransformedTarget(const StepInput& in) : Estimator(in) {
    if (const Value* t = in.json.find("targets"); t && !t->isNull()) {
      targets_ = static_cast<size_t>(wholeNumber(number(in.json, "targets", in.path), in.path + "targets", 1,
                                                 int64_t{1} << 20));
    }
    size_t predicted = targets_;
    if (const Value* tj = in.json.find("transformer"); tj && !tj->isNull()) {
      if (tj->type() != Value::Type::Array || tj->size() == 0) {
        fail("'" + in.path + "transformer' must be a non-empty array of steps");
      }
      ColumnNames names = ColumnNames::numbered("target ", targets_);
      std::vector<ColumnKind> kinds(targets_, ColumnKind::Number);
      for (size_t k = 0; k < tj->size(); ++k) {
        const std::string sp = in.path + "transformer[" + std::to_string(k) + "]";
        const Value& sj = tj->at(k);
        if (!sj.isObject()) fail("'" + sp + "' must be an object");
        const std::string& type = string(sj, "type", sp + ".");
        const std::string label = in.label + ", the target's step " + std::to_string(k) + " (" + type + ")";
        StepInput inner{sj, sp + ".", label, names, kinds, in.strings, 0, {}};
        auto t = makeTransformer(type, inner);
        if (!t->hasInverse()) fail(label + " has no inverse_transform in this version of react-native-learnkit");
        for (ColumnKind kind : t->outputKinds()) {
          if (kind != ColumnKind::Number) fail(label + " must give numbers");
        }
        names = t->outputNames();
        kinds = t->outputKinds();
        steps_.push_back(std::move(t));
      }
      predicted = names.size();
    }
    predicted_ = predicted;
    const Value& reg = member(in.json, "regressor", in.path);
    if (!reg.isObject()) fail("'" + in.path + "regressor' must be an object");
    regressor_ = readNestedPipeline(reg, in.path + "regressor.", in.label + ", regressor", in, Task::Regression,
                                    "TransformedTargetRegressor", predicted);
    if (!steps_.empty() && !in.json.find("inverse")) return;
    const Value& ops = array(in.json, "inverse", in.path);
    for (size_t i = 0; i < ops.size(); ++i) {
      const std::string path = in.path + "inverse[" + std::to_string(i) + "].";
      const std::string& name = string(ops.at(i), "op", path);
      Op op;
      if (name == "add" || name == "subtract" || name == "multiply" || name == "divide") {
        // A number, or (several targets) one per target.
        const Value& v = member(ops.at(i), "value", path);
        op.values = v.isArray() ? numbers(ops.at(i), "value", path, targets_)
                                : std::vector<double>(targets_, number(ops.at(i), "value", path));
        for (double value : op.values) {
          if (!std::isfinite(value)) fail("'" + path + "value' must be finite");
          if (name == "divide" && value == 0) fail("'" + path + "value' must not be 0");
        }
      } else if (name != "exp" && name != "expm1" && name != "exp2" && name != "square" && name != "sqrt" &&
                 name != "log" && name != "log1p") {
        fail("'" + path + "op' must be add, subtract, multiply, divide, exp, expm1, exp2, square, sqrt, log or log1p");
      }
      op.name = name;
      ops_.push_back(op);
    }
  }

  bool acceptsMissing() const override { return true; }
  bool acceptsInfinite() const override { return true; }
  bool acceptsStrings() const override { return true; }
  bool acceptsText() const override { return true; }
  bool isClassifier() const override { return false; }
  bool supports(Method m) const override { return m == Method::Predict; }
  size_t width(Method) const override { return targets_; }

  void compute(Method, const double* x, double* out) const override {
    if (steps_.empty()) {
      regressor_->compute(Method::Predict, x, out);
    } else {
      std::vector<double> y(predicted_);
      regressor_->compute(Method::Predict, x, y.data());
      inverse(y);
      std::copy(y.begin(), y.end(), out);
    }
    for (size_t t = 0; t < targets_; ++t) {
      for (const Op& op : ops_) out[t] = apply(op, out[t], t);
    }
  }

  bool unsettled(const double* x) const override { return regressor_->unsettled(x); }

  // The regressor's scale, carried through each operation by its slope (the
  // largest over the targets).
  double magnitude(const double* x) const override {
    if (!steps_.empty()) return stepsMagnitude(x);
    std::vector<double> ys(targets_);
    regressor_->compute(Method::Predict, x, ys.data());
    const double base = regressor_->magnitude(x);
    double most = 1;
    for (size_t t = 0; t < targets_; ++t) most = std::fmax(most, magnitudeOf(ys[t], base, t));
    return most;
  }

 private:
  struct Op {
    std::string name;
    std::vector<double> values;  // one per target, for the arithmetic ops
  };

  // The steps' inverse_transform, last step first; y ends with targets_ values.
  void inverse(std::vector<double>& y) const {
    for (size_t k = steps_.size(); k-- > 0;) {
      const Transformer& step = *steps_[k];
      std::vector<double> prev(step.inputWidth());
      step.checkInverse(y.data());
      step.inverseTransform(y.data(), prev.data());
      y.swap(prev);
    }
  }

  // The regressor's scale, carried through the steps' inverses by their
  // steepest slope (a difference quotient per predicted column), and at
  // least each step's own inverseMagnitude().
  double stepsMagnitude(const double* x) const {
    std::vector<double> y(predicted_);
    regressor_->compute(Method::Predict, x, y.data());
    const double base = regressor_->magnitude(x);
    std::vector<double> at = y;
    double most = 1;
    try {
      inverse(at);
      for (size_t j = 0; j < predicted_; ++j) {
        std::vector<double> moved = y;
        const double h = 1e-6 * std::fmax(std::fabs(y[j]), 1.0);
        moved[j] += h;
        inverse(moved);
        for (size_t t = 0; t < targets_; ++t) {
          const double slope = std::fabs(moved[t] - at[t]) / h;
          if (std::isfinite(slope)) most = std::fmax(most, base * slope);
        }
      }
      std::vector<double> in = y;
      for (size_t k = steps_.size(); k-- > 0;) {
        most = std::fmax(most, steps_[k]->inverseMagnitude(in.data()));
        std::vector<double> prev(steps_[k]->inputWidth());
        steps_[k]->inverseTransform(in.data(), prev.data());
        in.swap(prev);
      }
    } catch (const std::exception&) {
      // compute() reports the row's error.
    }
    return most;
  }

  double magnitudeOf(double y, double scale, size_t t) const {
    for (const Op& op : ops_) {
      const double next = apply(op, y, t);
      double slope = 1;
      if (op.name == "multiply") slope = std::fabs(op.values[t]);
      if (op.name == "divide") slope = 1 / std::fabs(op.values[t]);
      if (op.name == "exp" || op.name == "expm1") slope = std::fabs(op.name == "exp" ? next : next + 1);
      if (op.name == "exp2") slope = std::fabs(next) * M_LN2;
      if (op.name == "square") slope = 2 * std::fabs(y);
      if (op.name == "sqrt" || op.name == "log" || op.name == "log1p") {
        const double d = op.name == "sqrt" ? 2 * next : (op.name == "log" ? y : 1 + y);
        slope = d != 0 && std::isfinite(d) ? 1 / std::fabs(d) : 1;
      }
      if (std::isfinite(slope)) scale *= std::fmax(slope, 1e-300);
      y = next;
    }
    return std::fmax(scale, 1.0);
  }

  std::vector<std::unique_ptr<Transformer>> steps_;  // "transformer"
  size_t predicted_ = 1;                              // the regressor's outputs

  static double apply(const Op& op, double y, size_t t) {
    if (op.name == "add") return y + op.values[t];
    if (op.name == "subtract") return y - op.values[t];
    if (op.name == "multiply") return y * op.values[t];
    if (op.name == "divide") return y / op.values[t];
    if (op.name == "exp") return std::exp(y);
    if (op.name == "expm1") return std::expm1(y);
    if (op.name == "exp2") return std::exp2(y);
    if (op.name == "square") return y * y;
    if (op.name == "sqrt") return std::sqrt(y);
    if (op.name == "log") return std::log(y);
    return std::log1p(y);
  }

  size_t targets_ = 1;
  std::unique_ptr<Estimator> regressor_;
  std::vector<Op> ops_;
};

// OneVsOneClassifier: one binary member per pair of classes (i, j), i < j,
// in that order, fitted on 0 (class i) and 1 (class j). The decision is
// sklearn's _ovr_decision_function: each member's predict votes for i or j,
// its score (decision_function, or the second probability) is subtracted
// from i's sum and added to j's, in pair order, and the decision is
// votes + sum / (3 * (|sum| + 1)). Two classes: class 1's column only.
class OneVsOne : public Estimator {
 public:
  explicit OneVsOne(const StepInput& in) : Estimator(in), classes_(in.numClasses) {
    const std::string& response = string(in.json, "response", in.path);
    if (response != "decision_function" && response != "predict_proba") {
      fail("'" + in.path + "response' must be \"decision_function\" or \"predict_proba\"");
    }
    decision_ = response == "decision_function";
    StepInput binary = in;
    binary.numClasses = 2;
    members_ = readMembers(binary, Task::Classification, "OneVsOneClassifier");
    const size_t expected = classes_ * (classes_ - 1) / 2;
    if (members_.size() != expected) {
      fail("'" + in.path + "estimators' must have " + std::to_string(expected) + " entries (one per pair of classes)");
    }
    for (const auto& m : members_) {
      if (!m.pipeline->supports(decision_ ? Method::DecisionFunction : Method::PredictProba)) {
        fail(in.label + ", estimator '" + m.name + "' has no " + response);
      }
    }
  }

  bool acceptsMissing() const override { return true; }
  bool acceptsInfinite() const override { return true; }
  bool acceptsStrings() const override { return true; }
  bool acceptsText() const override { return true; }
  bool isClassifier() const override { return true; }
  bool supports(Method m) const override { return m == Method::Predict || m == Method::DecisionFunction; }
  size_t width(Method m) const override { return m == Method::DecisionFunction && classes_ > 2 ? classes_ : 1; }

  void compute(Method m, const double* x, double* out) const override {
    std::vector<double> y = decisionOf(x);
    if (m == Method::DecisionFunction) {
      if (classes_ == 2) {
        out[0] = y[1];
      } else {
        for (size_t k = 0; k < classes_; ++k) out[k] = y[k];
      }
      return;
    }
    if (classes_ == 2) {
      out[0] = y[1] > (decision_ ? 0.0 : 0.5) ? 1 : 0;
    } else {
      out[0] = static_cast<double>(argmax(y));
    }
  }

  // A vote is exact; the scores' error reaches each class's sum once per
  // member, and the squashing has slope at most 1/3.
  double magnitude(const double* x) const override {
    return largestMagnitude(members_, x) * static_cast<double>(classes_);
  }
  bool unsettled(const double* x) const override { return anyUnsettled(members_, x); }

  bool predictScores(const double* x, std::vector<double>& out) const override {
    std::vector<double> y = decisionOf(x);
    if (classes_ == 2) {
      out.assign(1, y[1] - (decision_ ? 0.0 : 0.5));
    } else {
      out = std::move(y);
    }
    return true;
  }

 private:
  std::vector<double> decisionOf(const double* x) const {
    std::vector<double> votes(classes_, 0.0);
    std::vector<double> sums(classes_, 0.0);
    std::vector<double> p(2);
    size_t k = 0;
    for (size_t i = 0; i < classes_; ++i) {
      for (size_t j = i + 1; j < classes_; ++j, ++k) {
        const Estimator& member = *members_[k].pipeline;
        double label = 0;
        member.compute(Method::Predict, x, &label);
        double score = 0;
        if (decision_) {
          member.compute(Method::DecisionFunction, x, &score);
        } else {
          member.compute(Method::PredictProba, x, p.data());
          score = p[1];
        }
        sums[i] -= score;
        sums[j] += score;
        if (label == 0) votes[i] += 1;
        if (label == 1) votes[j] += 1;
      }
    }
    for (size_t c = 0; c < classes_; ++c) votes[c] = votes[c] + sums[c] / (3 * (std::fabs(sums[c]) + 1));
    return votes;
  }

  size_t classes_;
  bool decision_ = true;
  std::vector<Member> members_;
};

// MultiOutputRegressor: one single-target regressor per target, in order.
// The exporter also writes a model that predicts several targets on its own
// (a linear model, a tree or forest) this way, one copy per target.
class MultiOutputRegressor : public Estimator {
 public:
  explicit MultiOutputRegressor(const StepInput& in) : Estimator(in) {
    members_ = readMembers(in, Task::Regression, "MultiOutputRegressor");
    for (const auto& m : members_) {
      if (m.pipeline->width(Method::Predict) != 1) {
        fail(in.label + ", estimator '" + m.name + "' must predict one value per row");
      }
    }
  }

  bool acceptsMissing() const override { return true; }
  bool acceptsInfinite() const override { return true; }
  bool acceptsStrings() const override { return true; }
  bool acceptsText() const override { return true; }
  bool isClassifier() const override { return false; }
  bool supports(Method m) const override { return m == Method::Predict; }
  size_t width(Method) const override { return members_.size(); }

  void compute(Method, const double* x, double* out) const override {
    for (size_t i = 0; i < members_.size(); ++i) members_[i].pipeline->compute(Method::Predict, x, &out[i]);
  }

  double magnitude(const double* x) const override { return largestMagnitude(members_, x); }
  bool unsettled(const double* x) const override { return anyUnsettled(members_, x); }

 private:
  std::vector<Member> members_;
};

// MultiOutputClassifier: one classifier per output, in order, each fitted on
// its output's labels (in.outputClasses). predict: each one's class index;
// predict_proba: each one's probabilities, one output after another. The
// exporter also writes a tree, forest or k-neighbours classifier fitted on
// several class columns this way, one copy per output.
class MultiOutputClassifier : public Estimator {
 public:
  explicit MultiOutputClassifier(const StepInput& in) : Estimator(in) {
    if (in.outputClasses.empty()) fail(in.label + " needs 'output.classes' to list classes per output");
    const Value& list = array(in.json, "estimators", in.path);
    if (list.size() != in.outputClasses.size()) {
      fail("'" + in.path + "estimators' must have one estimator per output (" +
           std::to_string(in.outputClasses.size()) + ")");
    }
    // "native" (0.20): a tree, forest or neighbours classifier fitted on
    // several class columns, which scikit-learn scores with accuracy_score.
    const Value* native = in.json.find("native");
    native_ = native && !native->isNull() && boolean(in.json, "native", in.path);
    proba_ = true;
    for (size_t i = 0; i < list.size(); ++i) {
      const std::string path = in.path + "estimators[" + std::to_string(i) + "].";
      if (!list.at(i).isObject()) fail("'" + in.path + "estimators[" + std::to_string(i) + "]' must be an object");
      StepInput sub = in;
      sub.numClasses = in.outputClasses[i];
      sub.outputClasses.clear();
      Member m;
      m.name = string(list.at(i), "name", path);
      m.pipeline = readNestedPipeline(list.at(i), path, in.label + ", estimator '" + m.name + "'", sub,
                                      Task::Classification, "MultiOutputClassifier");
      proba_ = proba_ && m.pipeline->supports(Method::PredictProba);
      members_.push_back(std::move(m));
      classes_.push_back(in.outputClasses[i]);
    }
  }

  bool acceptsMissing() const override { return true; }
  bool acceptsInfinite() const override { return true; }
  bool acceptsStrings() const override { return true; }
  bool acceptsText() const override { return true; }
  bool isClassifier() const override { return true; }
  bool supports(Method m) const override { return m == Method::Predict || (m == Method::PredictProba && proba_); }
  bool scoresEveryLabel() const override { return !native_; }
  size_t width(Method m) const override {
    if (m == Method::Predict) return members_.size();
    size_t w = 0;
    for (size_t c : classes_) w += c;
    return w;
  }

  void compute(Method m, const double* x, double* out) const override {
    for (size_t i = 0; i < members_.size(); ++i) {
      members_[i].pipeline->compute(m, x, out);
      out += m == Method::Predict ? 1 : classes_[i];
    }
  }

  double magnitude(const double* x) const override { return largestMagnitude(members_, x); }
  bool unsettled(const double* x) const override { return anyUnsettled(members_, x); }

 private:
  std::vector<Member> members_;
  std::vector<size_t> classes_;
  bool native_ = false;
  bool proba_ = false;
};

// ClassifierChain and RegressorChain: one estimator per output, in the
// chain's order ("order": the output each one predicts). Each reads the row
// followed by the earlier ones' values ("chain_method": predict, the
// positive class's probability or log probability, or the decision value),
// as sklearn's _BaseChain._get_predictions hstacks them. Outputs come back
// in their own order. A classifier's predict gives each output's class
// index; predict_proba and decision_function one value per output (each
// member binary), as sklearn's do.
class ChainEstimator : public Estimator {
 public:
  ChainEstimator(const StepInput& in, bool classifier) : Estimator(in), classifier_(classifier) {
    const char* owner = classifier ? "ClassifierChain" : "RegressorChain";
    const Value& list = array(in.json, "estimators", in.path);
    const size_t n = list.size();
    if (n == 0) fail("'" + in.path + "estimators' must not be empty");
    if (classifier && in.outputClasses.size() != n) {
      fail("'" + in.path + "estimators' must have one estimator per output (" +
           std::to_string(in.outputClasses.size()) + ")");
    }
    const std::vector<int64_t> order = integers(in.json, "order", in.path, n, 0, static_cast<int64_t>(n) - 1);
    std::vector<bool> seen(n, false);
    for (size_t i = 0; i < n; ++i) {
      if (seen[order[i]]) fail("'" + in.path + "order' must list each output once");
      seen[order[i]] = true;
      order_.push_back(static_cast<size_t>(order[i]));
    }
    feed_ = Method::Predict;
    if (classifier) {
      const std::string m = string(in.json, "chain_method", in.path);
      if (m == "predict_proba") {
        feed_ = Method::PredictProba;
      } else if (m == "predict_log_proba") {
        feed_ = Method::PredictLogProba;
      } else if (m == "decision_function") {
        feed_ = Method::DecisionFunction;
      } else if (m != "predict") {
        fail("'" + in.path + "chain_method' must be predict, predict_proba, predict_log_proba or decision_function");
      }
    }
    proba_ = decision_ = classifier;
    if (classifier) {
      // "values": each output's classes as numbers, in output order: with
      // chain_method predict, the label a member predicts is what it feeds on.
      const Value& values = array(in.json, "values", in.path);
      if (values.size() != n) fail("'" + in.path + "values' must have one list per output (" + std::to_string(n) + ")");
      for (size_t k = 0; k < n; ++k) {
        const std::string key = "values[" + std::to_string(k) + "]";
        labels_.push_back(numbersOf(values.at(k), in.path + key, in.outputClasses[k], "'output.classes' has"));
      }
    }
    StepInput sub = in;
    sub.outputClasses.clear();
    for (size_t i = 0; i < n; ++i) {
      const std::string path = in.path + "estimators[" + std::to_string(i) + "].";
      if (!list.at(i).isObject()) fail("'" + in.path + "estimators[" + std::to_string(i) + "]' must be an object");
      sub.numClasses = classifier ? in.outputClasses[order_[i]] : 0;
      Member m;
      m.name = string(list.at(i), "name", path);
      const std::string label = in.label + ", estimator '" + m.name + "'";
      m.pipeline =
          readNestedPipeline(list.at(i), path, label, sub, classifier ? Task::Classification : Task::Regression, owner);
      const Estimator& p = *m.pipeline;
      if (!classifier && p.width(Method::Predict) != 1) fail(label + " must predict one value per row");
      // predict_log_proba as the member's class computes it: its own, or
      // np.log(predict_proba) (logProbaFor).
      Model::LogProba logKind = Model::LogProba::None;
      {
        const Value& steps = array(list.at(i), "steps", path);
        const Value& last = steps.at(steps.size() - 1);
        const Value* type = last.isObject() ? last.find("type") : nullptr;
        if (type && type->isString()) logKind = logProbaFor(type->string());
      }
      const bool derivedLog = feed_ == Method::PredictLogProba && logKind == Model::LogProba::LogOfProba &&
                              p.supports(Method::PredictProba);
      logOfProba_.push_back(derivedLog);
      if (classifier) {
        const bool binary = sub.numClasses == 2;
        if (feed_ != Method::Predict && (!binary || !(p.supports(feed_) || derivedLog))) {
          fail(label + " must be a binary classifier with " + std::string(methodName(feed_)) +
               " (the chain's chain_method)");
        }
        proba_ = proba_ && binary && p.supports(Method::PredictProba);
        decision_ = decision_ && binary && p.supports(Method::DecisionFunction);
      }
      members_.push_back(std::move(m));
      // The next one reads this one's value too.
      sub.names.push_back((classifier ? "classifierchain_" : "regressorchain_") + std::to_string(i));
      sub.kinds.push_back(ColumnKind::Number);
    }
    inputs_ = in.names.size();
  }

  bool acceptsMissing() const override { return false; }
  bool acceptsInfinite() const override { return false; }
  bool isClassifier() const override { return classifier_; }
  bool supports(Method m) const override {
    return m == Method::Predict || (m == Method::PredictProba && proba_) ||
           (m == Method::DecisionFunction && decision_);
  }
  size_t width(Method) const override { return members_.size(); }

  void compute(Method m, const double* x, double* out) const override {
    std::vector<double> row(x, x + inputs_);
    std::vector<double> buf(2);
    for (size_t i = 0; i < members_.size(); ++i) {
      const Estimator& p = *members_[i].pipeline;
      double& o = out[order_[i]];
      if (m == Method::Predict) {
        p.compute(Method::Predict, row.data(), &o);
      } else if (m == Method::PredictProba) {
        p.compute(Method::PredictProba, row.data(), buf.data());
        o = buf[1];
      } else {
        p.compute(Method::DecisionFunction, row.data(), &o);
      }
      if (i + 1 < members_.size()) row.push_back(fed(i, row.data()));
    }
  }

  double magnitude(const double* x) const override {
    double mag = 1.0;
    forEachInput(x, [&](size_t i, const double* row) { mag = std::fmax(mag, members_[i].pipeline->magnitude(row)); });
    return mag;
  }
  bool unsettled(const double* x) const override {
    bool any = false;
    forEachInput(x, [&](size_t i, const double* row) { any = any || members_[i].pipeline->unsettled(row); });
    return any;
  }

 private:
  // The value member i passes on, for the row it read.
  double fed(size_t i, const double* row) const {
    const Estimator& p = *members_[i].pipeline;
    double buf[2];
    if (feed_ == Method::Predict) {
      p.compute(Method::Predict, row, buf);
      return classifier_ ? labels_[order_[i]][static_cast<size_t>(buf[0])] : buf[0];
    }
    if (feed_ == Method::DecisionFunction) {
      p.compute(Method::DecisionFunction, row, buf);
      return buf[0];
    }
    if (logOfProba_[i]) {
      p.compute(Method::PredictProba, row, buf);
      return std::log(buf[1]);
    }
    p.compute(feed_, row, buf);  // a probability or log probability per class
    return buf[1];
  }

  template <typename F>
  void forEachInput(const double* x, F f) const {
    std::vector<double> row(x, x + inputs_);
    for (size_t i = 0; i < members_.size(); ++i) {
      f(i, row.data());
      if (i + 1 < members_.size()) row.push_back(fed(i, row.data()));
    }
  }

  bool classifier_;
  std::vector<Member> members_;
  std::vector<size_t> order_;
  Method feed_ = Method::Predict;
  std::vector<bool> logOfProba_;  // per member: predict_log_proba as np.log(predict_proba)
  bool proba_ = false;
  bool decision_ = false;
  size_t inputs_ = 0;
  // A classifier's classes per output, as numbers ("values").
  std::vector<std::vector<double>> labels_;
};

}  // namespace

std::unique_ptr<Estimator> makeMultiOutputClassifier(const StepInput& in) {
  return std::make_unique<MultiOutputClassifier>(in);
}

std::unique_ptr<Estimator> makeOutputCodeClassifier(const StepInput& in) {
  return std::make_unique<OutputCode>(in);
}

std::unique_ptr<Estimator> makeClassifierChain(const StepInput& in) {
  return std::make_unique<ChainEstimator>(in, true);
}

std::unique_ptr<Estimator> makeRegressorChain(const StepInput& in) {
  return std::make_unique<ChainEstimator>(in, false);
}

std::unique_ptr<Estimator> makeOneVsOneClassifier(const StepInput& in) {
  return std::make_unique<OneVsOne>(in);
}

std::unique_ptr<Estimator> makeMultiOutputRegressor(const StepInput& in) {
  return std::make_unique<MultiOutputRegressor>(in);
}

std::unique_ptr<Estimator> makeTransformedTargetRegressor(const StepInput& in) {
  return std::make_unique<TransformedTarget>(in);
}

std::unique_ptr<Estimator> makeOneVsRestClassifier(const StepInput& in) {
  return std::make_unique<OneVsRest>(in);
}

std::unique_ptr<Estimator> makeCalibratedClassifierCV(const StepInput& in) {
  return std::make_unique<Calibrated>(in);
}

std::unique_ptr<Estimator> makeIsotonicRegression(const StepInput& in) {
  return std::make_unique<IsotonicRegression>(in);
}

std::unique_ptr<Estimator> makeAdaBoostClassifier(const StepInput& in) {
  return std::make_unique<AdaBoostClassifier>(in);
}

std::unique_ptr<Estimator> makeAdaBoostRegressor(const StepInput& in) {
  return std::make_unique<AdaBoostRegressor>(in);
}

std::unique_ptr<Estimator> makeBaggingClassifier(const StepInput& in) {
  return std::make_unique<Bagging>(in, true);
}

std::unique_ptr<Estimator> makeBaggingRegressor(const StepInput& in) {
  return std::make_unique<Bagging>(in, false);
}

std::unique_ptr<Estimator> makeThresholdClassifier(const StepInput& in) {
  return std::make_unique<ThresholdClassifier>(in);
}

std::unique_ptr<Estimator> makePipelineEstimator(const StepInput& in,
                                                 std::vector<std::unique_ptr<Transformer>> transformers,
                                                 std::unique_ptr<Estimator> estimator) {
  return std::make_unique<PipelineEstimator>(in, std::move(transformers), std::move(estimator));
}

std::unique_ptr<Estimator> makeVotingClassifier(const StepInput& in) {
  return std::make_unique<VotingClassifier>(in);
}

std::unique_ptr<Estimator> makeVotingRegressor(const StepInput& in) {
  return std::make_unique<VotingRegressor>(in);
}

std::unique_ptr<Estimator> makeStackingClassifier(const StepInput& in) {
  return std::make_unique<Stacking>(in, true);
}

std::unique_ptr<Estimator> makeStackingRegressor(const StepInput& in) {
  return std::make_unique<Stacking>(in, false);
}

}  // namespace learnkit

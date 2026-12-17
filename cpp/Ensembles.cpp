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
#include <cmath>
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

  bool isClassifier() const override { return estimator_->isClassifier(); }
  bool supports(Method m) const override { return estimator_->supports(m); }
  size_t width(Method m) const override { return estimator_->width(m); }

  void compute(Method m, const double* x, double* out) const override {
    std::vector<double> a(width_), b(width_);
    estimator_->compute(m, forward(x, a, b, true), out);
  }
  double magnitude(const double* x) const override {
    std::vector<double> a(width_), b(width_);
    return estimator_->magnitude(forward(x, a, b, false));
  }
  double transformMagnitude(const double* x) const override {
    std::vector<double> a(width_), b(width_);
    return estimator_->transformMagnitude(forward(x, a, b, false));
  }
  bool predictScores(const double* x, std::vector<double>& out) const override {
    std::vector<double> a(width_), b(width_);
    return estimator_->predictScores(forward(x, a, b, false), out);
  }
  std::vector<std::string> transformNames() const override { return estimator_->transformNames(); }

 private:
  // The row the estimator sees, as Inference.cpp's forwardRow() makes it.
  const double* forward(const double* x, std::vector<double>& a, std::vector<double>& b, bool check) const {
    const double* cur = x;
    auto next = [&] { return cur == a.data() ? b.data() : a.data(); };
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
        if (inputKinds()[j] == ColumnKind::String) {
          fail(in.label + " passes its input through to the final estimator, but its column '" + inputNames()[j] +
               "' holds category strings");
        }
        meta.names.push_back(inputNames()[j]);
        meta.kinds.push_back(ColumnKind::Number);
      }
    }
    metaNames_ = meta.names;
    const Value& final = member(in.json, "final_estimator", in.path);
    if (!final.isObject()) fail("'" + in.path + "final_estimator' must be an object");
    final_ = readNestedPipeline(final, in.path + "final_estimator.", in.label + ", final estimator", meta, task, owner);
  }

  bool acceptsMissing() const override { return true; }
  bool acceptsInfinite() const override { return true; }
  bool acceptsStrings() const override { return !passthrough_; }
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

  std::vector<std::string> transformNames() const override { return metaNames_; }

  double magnitude(const double* x) const override {
    std::vector<double> row = metaRow(x);
    return std::fmax(final_->magnitude(row.data()), largestMagnitude(members_, x));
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
  std::vector<std::string> metaNames_;
  std::unique_ptr<Estimator> final_;
};

}  // namespace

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

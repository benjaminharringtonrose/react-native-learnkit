// Naive Bayes: GaussianNB, and MultinomialNB, BernoulliNB and ComplementNB,
// whose joint log likelihoods are linear in x.
//
// predict picks the class with the largest joint log likelihood (jll);
// predict_log_proba is jll - logsumexp(jll), and predict_proba its exp, as
// sklearn computes them.
//
// Core file: C++17.
#include <cmath>
#include <memory>
#include <string>
#include <vector>

#include "JsonValue.h"
#include "Params.h"
#include "Steps.h"

#if defined(__clang__)
#pragma clang fp contract(off)
#endif

namespace learnkit {

namespace {

using namespace params;

class NaiveBayes : public Estimator {
 public:
  explicit NaiveBayes(const StepInput& in) : Estimator(in), numClasses_(in.numClasses) {}

  bool isClassifier() const override { return true; }
  bool supports(Method m) const override {
    return m == Method::Predict || m == Method::PredictProba || m == Method::PredictLogProba ||
           m == Method::PredictJointLogProba;
  }
  size_t width(Method m) const override { return m == Method::Predict ? 1 : numClasses_; }

  void compute(Method m, const double* x, double* out) const override {
    std::vector<double> jll(numClasses_);
    jointLogLikelihood(x, jll.data());
    if (m == Method::PredictJointLogProba) {
      std::copy(jll.begin(), jll.end(), out);
      return;
    }
    if (m == Method::Predict) {
      size_t best = 0;
      for (size_t k = 1; k < numClasses_; ++k) {
        if (jll[k] > jll[best]) best = k;
      }
      out[0] = static_cast<double>(best);
      return;
    }
    // scipy.special.logsumexp, then exp(jll - lse).
    double max = jll[0];
    for (size_t k = 1; k < numClasses_; ++k) {
      if (jll[k] > max) max = jll[k];
    }
    double sum = 0;
    for (size_t k = 0; k < numClasses_; ++k) sum += std::exp(jll[k] - max);
    const double lse = std::log(sum) + max;
    if (m == Method::PredictLogProba) {
      for (size_t k = 0; k < numClasses_; ++k) out[k] = jll[k] - lse;
      return;
    }
    for (size_t k = 0; k < numClasses_; ++k) out[k] = std::exp(jll[k] - lse);
  }

  bool predictScores(const double* x, std::vector<double>& out) const override {
    out.resize(numClasses_);
    jointLogLikelihood(x, out.data());
    return true;
  }

 protected:
  virtual void jointLogLikelihood(const double* x, double* jll) const = 0;

  size_t numClasses_;
};

// jll_k = log(class_prior_k) + (norm_k - 0.5 * sum_j (x_j - theta_kj)^2 / var_kj),
// with norm_k = -0.5 * sum_j log(2 pi var_kj) computed by the exporter, and the
// sum taken as numpy takes it, so jll is bit-identical to sklearn's.
class GaussianNB : public NaiveBayes {
 public:
  explicit GaussianNB(const StepInput& in) : NaiveBayes(in) {
    const size_t k = numClasses_;
    const size_t w = in.width();
    logPrior_ = numbersOf(member(in.json, "class_log_prior", in.path), in.path + "class_log_prior", k,
                          "the model has classes:");
    norm_ = numbersOf(member(in.json, "norm", in.path), in.path + "norm", k, "the model has classes:");
    theta_ = matrix(in.json, "theta", in.path, k, w);
    var_ = matrix(in.json, "var", in.path, k, w);
  }

  double magnitude(const double* x) const override {
    const size_t w = inputWidth();
    double best = 0;
    for (size_t k = 0; k < numClasses_; ++k) {
      double s = std::fabs(logPrior_[k]) + std::fabs(norm_[k]);
      for (size_t j = 0; j < w; ++j) {
        const double d = x[j] - theta_[k * w + j];
        s += 0.5 * (d * d) / var_[k * w + j];
      }
      if (s > best) best = s;
    }
    return best;
  }

 protected:
  void jointLogLikelihood(const double* x, double* jll) const override {
    const size_t w = inputWidth();
    std::vector<double> t(w);
    for (size_t k = 0; k < numClasses_; ++k) {
      for (size_t j = 0; j < w; ++j) {
        double d = x[j] - theta_[k * w + j];
        d = d * d;
        t[j] = d / var_[k * w + j];
      }
      double n = norm_[k];
      n -= 0.5 * numpySum(t.data(), w);
      jll[k] = logPrior_[k] + n;
    }
  }

 private:
  std::vector<double> logPrior_, norm_, theta_, var_;
};

// jll_k = sum_j x_j * coef_kj + intercept_k (MultinomialNB: feature_log_prob_
// and class_log_prior_; BernoulliNB: feature_log_prob_ - neg_prob and
// class_log_prior_ + neg_prob.sum(); ComplementNB: feature_log_prob_ and 0).
// BernoulliNB first maps x to 1 where x > binarize, else 0.
class DiscreteNB : public NaiveBayes {
 public:
  explicit DiscreteNB(const StepInput& in) : NaiveBayes(in) {
    coef_ = matrix(in.json, "coef", in.path, numClasses_, in.width());
    intercept_ =
        numbersOf(member(in.json, "intercept", in.path), in.path + "intercept", numClasses_, "the model has classes:");
    const Value& b = member(in.json, "binarize", in.path);
    if (!b.isNull()) {
      binarize_ = true;
      threshold_ = number(in.json, "binarize", in.path);
    }
  }

  // A sparse row sums its stored columns in order, as scipy's CSR product
  // does; the dense sum's other terms are zeros. Not with a binarize
  // threshold below 0, where a zero becomes 1 (sklearn refuses sparse input
  // then).
  bool sparseInput() const override { return !binarize_ || threshold_ >= 0; }
  void computeSparse(Method m, const SparseRow& x, double* out) const override {
    const SparseRow* previous = sparseRow_;
    sparseRow_ = &x;
    try {
      compute(m, nullptr, out);  // jointLogLikelihood() reads sparseRow_
    } catch (...) {
      sparseRow_ = previous;
      throw;
    }
    sparseRow_ = previous;
  }

  double magnitude(const double* x) const override {
    const size_t w = inputWidth();
    double best = 0;
    for (size_t k = 0; k < numClasses_; ++k) {
      double s = std::fabs(intercept_[k]);
      for (size_t j = 0; j < w; ++j) s += std::fabs(input(x[j]) * coef_[k * w + j]);
      if (s > best) best = s;
    }
    return best;
  }

 protected:
  void jointLogLikelihood(const double* x, double* jll) const override {
    const size_t w = inputWidth();
    for (size_t k = 0; k < numClasses_; ++k) {
      double s = 0;
      if (sparseRow_) {
        const SparseRow& r = *sparseRow_;
        for (size_t i = 0; i < r.index.size(); ++i) s += input(r.value[i]) * coef_[k * w + r.index[i]];
      } else {
        for (size_t j = 0; j < w; ++j) s += input(x[j]) * coef_[k * w + j];
      }
      jll[k] = s + intercept_[k];
    }
  }

  static thread_local const SparseRow* sparseRow_;

 private:
  double input(double v) const {
    if (!binarize_) return v;
    return v > threshold_ ? 1.0 : 0.0;
  }

  std::vector<double> coef_, intercept_;
  bool binarize_ = false;
  double threshold_ = 0;
};

thread_local const SparseRow* DiscreteNB::sparseRow_ = nullptr;

// CategoricalNB: x_j is truncated to a whole number (sklearn's int cast),
// which must be at least 0 and below the feature's number of categories;
// jll_k = sum_j feature_log_prob[j][k][x_j], from feature 0 on, plus
// class_log_prior_k.
class CategoricalNB : public NaiveBayes {
 public:
  explicit CategoricalNB(const StepInput& in) : NaiveBayes(in) {
    const size_t w = in.width();
    logPrior_ = numbersOf(member(in.json, "class_log_prior", in.path), in.path + "class_log_prior", numClasses_,
                          "the model has classes:");
    const Value& list = array(in.json, "feature_log_prob", in.path);
    if (list.size() != w) {
      fail("'" + in.path + "feature_log_prob' must have " + std::to_string(w) + " entries, one per input column");
    }
    for (size_t j = 0; j < w; ++j) {
      const std::string path = in.path + "feature_log_prob[" + std::to_string(j) + "]";
      const Value& rows = list.at(j);
      if (!rows.isArray() || rows.size() != numClasses_ || !rows.at(0).isArray() || rows.at(0).size() == 0) {
        fail("'" + path + "' must be a list of " + std::to_string(numClasses_) + " non-empty lists, one per class");
      }
      const size_t n = rows.at(0).size();
      Feature f;
      f.categories = n;
      for (size_t k = 0; k < numClasses_; ++k) {
        const std::vector<double> row =
            numbersOf(rows.at(k), path + "[" + std::to_string(k) + "]", n, "the feature has categories:");
        f.logProb.insert(f.logProb.end(), row.begin(), row.end());
      }
      features_.push_back(std::move(f));
    }
  }

  double magnitude(const double* x) const override {
    double best = 0;
    for (size_t k = 0; k < numClasses_; ++k) {
      double s = std::fabs(logPrior_[k]);
      for (size_t j = 0; j < features_.size(); ++j) {
        s += std::fabs(features_[j].logProb[k * features_[j].categories + category(x, j)]);
      }
      best = std::fmax(best, s);
    }
    return best;
  }

 protected:
  void jointLogLikelihood(const double* x, double* jll) const override {
    std::vector<size_t> c(features_.size());
    for (size_t j = 0; j < features_.size(); ++j) c[j] = category(x, j);
    for (size_t k = 0; k < numClasses_; ++k) {
      double s = 0;
      for (size_t j = 0; j < features_.size(); ++j) s += features_[j].logProb[k * features_[j].categories + c[j]];
      jll[k] = s + logPrior_[k];
    }
  }

 private:
  struct Feature {
    size_t categories = 0;
    std::vector<double> logProb;  // class by category
  };

  size_t category(const double* x, size_t j) const {
    const double t = std::trunc(x[j]);
    if (!(t >= 0 && t < static_cast<double>(features_[j].categories))) {
      throw ValueError("'" + inputNames()[j] + "' has category " + formatDouble(x[j]) + ", which " + label() +
                       " doesn't know: it takes whole numbers from 0 to " +
                       std::to_string(features_[j].categories - 1));
    }
    return static_cast<size_t>(t);
  }

  std::vector<double> logPrior_;
  std::vector<Feature> features_;
};

}  // namespace

std::unique_ptr<Estimator> makeGaussianNB(const StepInput& in) {
  return std::make_unique<GaussianNB>(in);
}

std::unique_ptr<Estimator> makeCategoricalNB(const StepInput& in) {
  return std::make_unique<CategoricalNB>(in);
}

std::unique_ptr<Estimator> makeDiscreteNB(const StepInput& in) {
  return std::make_unique<DiscreteNB>(in);
}

}  // namespace learnkit

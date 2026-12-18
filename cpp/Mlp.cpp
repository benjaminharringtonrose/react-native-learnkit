// Multi-layer perceptrons: MLPClassifier, MLPRegressor, as scikit-learn's
// _forward_pass_fast computes them: per layer, activation @ coef + intercept,
// then the hidden activation (identity, logistic, tanh, relu) on every
// layer but the last, and the output activation on the last (identity,
// logistic, softmax).
//
// scikit-learn multiplies through BLAS, whose summation order depends on the
// library and CPU, so outputs match within the tolerance; the sums here run
// over the inputs in order.
//
// Core file: C++17.
#include <algorithm>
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

enum class Activation { Identity, Logistic, Tanh, Relu, Softmax };

Activation activationOf(const std::string& name, const std::string& field, bool output) {
  if (name == "identity") return Activation::Identity;
  if (name == "logistic") return Activation::Logistic;
  if (!output && name == "tanh") return Activation::Tanh;
  if (!output && name == "relu") return Activation::Relu;
  if (output && name == "softmax") return Activation::Softmax;
  fail("'" + field + "' must be " +
       (output ? std::string("'identity', 'logistic' or 'softmax'") : "'identity', 'logistic', 'tanh' or 'relu'") +
       " (got '" + name + "')");
}

struct Layer {
  size_t in = 0, out = 0;
  std::vector<double> coef;  // in x out, row-major (coefs_[i])
  std::vector<double> intercept;
};

class Mlp : public Estimator {
 public:
  Mlp(const StepInput& in, bool classifier) : Estimator(in), classifier_(classifier) {
    const Value& layers = member(in.json, "layers", in.path);
    if (!layers.isArray() || layers.size() == 0) fail("'" + in.path + "layers' must be a non-empty array");
    size_t width = in.width();
    for (size_t i = 0; i < layers.size(); ++i) {
      const std::string path = in.path + "layers[" + std::to_string(i) + "].";
      const Value& l = layers.at(i);
      const Value& b = member(l, "intercept", path);
      if (!b.isArray() || b.size() == 0) fail("'" + path + "intercept' must be a non-empty array");
      Layer layer;
      layer.in = width;
      layer.out = b.size();
      layer.intercept = numbersOf(b, path + "intercept", layer.out, "the layer has units:");
      layer.coef = matrix(l, "coef", path, layer.in, layer.out);
      for (double v : layer.coef) {
        if (!std::isfinite(v)) fail("'" + path + "coef' must hold finite numbers");
      }
      for (double v : layer.intercept) {
        if (!std::isfinite(v)) fail("'" + path + "intercept' must hold finite numbers");
      }
      width = layer.out;
      layers_.push_back(std::move(layer));
    }
    hidden_ = activationOf(string(in.json, "activation", in.path), in.path + "activation", false);
    output_ = activationOf(string(in.json, "out_activation", in.path), in.path + "out_activation", true);
    outputs_ = width;
    if (classifier_ && !in.outputClasses.empty()) {
      // Multilabel: a logistic unit per label, each label 1 above 0.5.
      multilabel_ = true;
      numClasses_ = outputs_;
      if (in.outputClasses.size() != outputs_ || output_ != Activation::Logistic) {
        fail("'" + in.path + "layers' end in " + std::to_string(outputs_) + " units with out_activation '" +
             string(in.json, "out_activation", in.path) +
             "', but a multilabel model needs a logistic unit per label (" + std::to_string(in.outputClasses.size()) +
             ")");
      }
      for (size_t k = 0; k < in.outputClasses.size(); ++k) {
        if (in.outputClasses[k] != 2) {
          fail(in.label + " is multilabel, so 'output.classes[" + std::to_string(k) + "]' must have two classes");
        }
      }
    } else if (classifier_) {
      numClasses_ = in.numClasses;
      const bool binary = numClasses_ == 2 && outputs_ == 1 && output_ == Activation::Logistic;
      const bool multi = numClasses_ > 2 && outputs_ == numClasses_ && output_ == Activation::Softmax;
      if (!binary && !multi) {
        fail("'" + in.path + "layers' end in " + std::to_string(outputs_) + " units with out_activation '" +
             string(in.json, "out_activation", in.path) + "', but the model has " + std::to_string(numClasses_) +
             " classes (two classes need 1 logistic unit; more, one softmax unit per class)");
      }
    } else if (output_ != Activation::Identity) {
      fail("'" + in.path + "out_activation' must be 'identity' for a regressor");
    }
  }

  bool isClassifier() const override { return classifier_; }
  bool supports(Method m) const override { return m == Method::Predict || (classifier_ && m == Method::PredictProba); }
  size_t width(Method m) const override {
    if (!classifier_) return outputs_;
    if (multilabel_) return outputs_;
    return m == Method::PredictProba ? numClasses_ : 1;
  }

  void compute(Method m, const double* x, double* out) const override {
    std::vector<double> z;
    forward(x, z, nullptr);
    if (!classifier_) {
      std::copy(z.begin(), z.end(), out);
      return;
    }
    if (multilabel_) {
      // predict_proba: each label's unit; predict: LabelBinarizer's 0.5 cut.
      for (size_t k = 0; k < outputs_; ++k) {
        const double p = logistic(z[k]);
        out[k] = m == Method::Predict ? (p > 0.5 ? 1 : 0) : p;
      }
      return;
    }
    if (outputs_ == 1) {
      // LabelBinarizer.inverse_transform: class 1 above 0.5.
      const double p = logistic(z[0]);
      if (m == Method::Predict) {
        out[0] = p > 0.5 ? 1 : 0;
      } else {
        out[0] = 1 - p;
        out[1] = p;
      }
      return;
    }
    if (m == Method::Predict) {
      // argmax of the softmax, the first on a tie, taken on the softmax as
      // scikit-learn takes it.
      std::vector<double> p(numClasses_);
      softmax(z.data(), p.data());
      out[0] = static_cast<double>(std::max_element(p.begin(), p.end()) - p.begin());
      return;
    }
    softmax(z.data(), out);
  }

  double magnitude(const double* x) const override {
    std::vector<double> z;
    double scale = 0;
    forward(x, z, &scale);
    return scale;
  }

  // The last layer's sums before the output activation: one, compared
  // with 0, for two classes; else one per class.
  bool predictScores(const double* x, std::vector<double>& out) const override {
    if (!classifier_) return false;
    forward(x, out, nullptr);
    return true;
  }

 private:
  static double logistic(double v) { return 1 / (1 + std::exp(-v)); }

  // scikit-learn's inplace_softmax: exp(z - max), divided by the sum.
  void softmax(const double* z, double* p) const {
    double max = z[0];
    for (size_t c = 1; c < numClasses_; ++c) max = std::max(max, z[c]);
    for (size_t c = 0; c < numClasses_; ++c) p[c] = std::exp(z[c] - max);
    const double sum = numpySum(p, numClasses_);
    for (size_t c = 0; c < numClasses_; ++c) p[c] /= sum;
  }

  // The last layer's sums (before the output activation; for a regressor,
  // the output). With `scale`, the size of the error they may carry: each
  // unit's own terms, sum |a * w| + |b|, plus the errors of its inputs
  // carried through |w| (activations change errors by at most their slope,
  // 1 or less).
  void forward(const double* x, std::vector<double>& z, double* scale) const {
    std::vector<double> a(x, x + inputWidth()), e(scale ? inputWidth() : 0, 0.0), ne;
    for (size_t i = 0; i < layers_.size(); ++i) {
      const Layer& l = layers_[i];
      z.assign(l.out, 0.0);
      for (size_t k = 0; k < l.in; ++k) {
        const double ak = a[k];
        const double* w = &l.coef[k * l.out];
        for (size_t j = 0; j < l.out; ++j) z[j] += ak * w[j];
      }
      for (size_t j = 0; j < l.out; ++j) z[j] += l.intercept[j];
      if (scale) {
        ne.assign(l.out, 0.0);
        for (size_t k = 0; k < l.in; ++k) {
          const double* w = &l.coef[k * l.out];
          for (size_t j = 0; j < l.out; ++j) ne[j] += std::fabs(w[j]) * (std::fabs(a[k]) + e[k]);
        }
        for (size_t j = 0; j < l.out; ++j) ne[j] += std::fabs(l.intercept[j]);
        e.swap(ne);
      }
      if (i + 1 == layers_.size()) break;
      for (double& v : z) {
        switch (hidden_) {
          case Activation::Logistic:
            v = logistic(v);
            break;
          case Activation::Tanh:
            v = std::tanh(v);
            break;
          case Activation::Relu:
            v = std::max(v, 0.0);
            break;
          default:
            break;
        }
      }
      a.swap(z);
    }
    if (scale) *scale = e.empty() ? 0 : *std::max_element(e.begin(), e.end());
  }

  bool classifier_;
  std::vector<Layer> layers_;
  Activation hidden_ = Activation::Relu, output_ = Activation::Identity;
  size_t outputs_ = 1, numClasses_ = 0;
  bool multilabel_ = false;  // output.classes per label
};

}  // namespace

std::unique_ptr<Estimator> makeMlpClassifier(const StepInput& in) {
  return std::make_unique<Mlp>(in, true);
}
std::unique_ptr<Estimator> makeMlpRegressor(const StepInput& in) {
  return std::make_unique<Mlp>(in, false);
}

}  // namespace learnkit

// Steps that hold whole pipelines: multi-output classifiers and chains.

#include "TestSupport.h"

namespace lktest {

// v0.14's steps: the fields each constructor checks, and the values each
// refuses at run time.
void testMultiOutputClassifier() {
  std::printf("multi-output classifiers\n");
  const std::string v3 = "\"format\": \"learnkit\", \"schema_version\": 3";
  const std::string features = "[{\"name\": \"x0\", \"type\": \"number\"}]";
  auto lr = [](const char* coef) {
    return std::string("{\"type\": \"LogisticRegression\", \"coef\": [[") + coef +
           "]], \"intercept\": [0], \"proba\": \"logistic\"}";
  };
  const std::string lr3 =
      "{\"type\": \"LogisticRegression\", \"coef\": [[1], [0], [-1]], \"intercept\": [0, 0, 0], \"proba\": "
      "\"softmax\"}";
  const std::string steps = "[{\"type\": \"MultiOutputClassifier\", \"estimators\": [{\"name\": \"0\", \"steps\": [" +
                            lr("1") + "]}, {\"name\": \"1\", \"steps\": [" + lr3 + "]}]}]";
  const std::string output =
      "{\"task\": \"classification\", \"classes\": [[\"no\", \"yes\"], [1, 2, 3]], \"methods\": [\"predict\", "
      "\"predict_proba\"]}";
  {
    auto m = load(doc(v3, features, steps, output));
    check(m->outputClasses.size() == 2 && m->classes.empty() && m->targets == 2, "per-output classes");
    const auto p = runRows(*m, Method::Predict, {2.0});
    check(p.size() == 2 && p[0] == 1 && p[1] == 0, "predict: a class index per output");
    const auto q = runRows(*m, Method::PredictProba, {2.0});
    check(q.size() == 5 && std::fabs(q[0] + q[1] - 1) < 1e-15 && std::fabs(q[2] + q[3] + q[4] - 1) < 1e-15,
          "predict_proba: each output's probabilities side by side");
  }
  throwsWith([&] { load(doc(kHeader, features, steps, output)); }, "needs schema_version 3",
             "per-output classes in an older file");
  throwsWith(
      [&] {
        load(doc(v3, features, steps,
                 "{\"task\": \"classification\", \"classes\": [[\"no\", \"yes\"], []], \"methods\": [\"predict\"]}"));
      },
      "'output.classes[1]' must list the output's classes", "an output without classes");
  throwsWith(
      [&] {
        load(doc(
            v3, features, steps,
            "{\"task\": \"classification\", \"classes\": [[\"no\", \"yes\"], [1, 2]], \"methods\": [\"predict\"]}"));
      },
      "'steps[0].estimators[1].steps[0].coef' must be an array of 1 rows for 2 classes",
      "a member with another number of classes");
  throwsWith(
      [&] {
        load(doc(v3, features, steps,
                 "{\"task\": \"classification\", \"classes\": [[0, 1], [1, 2, 3], [0, 1]], \"methods\": "
                 "[\"predict\"]}"));
      },
      "'steps[0].estimators' must have one estimator per output (3)", "estimators per output");
  throwsWith(
      [&] {
        load(doc(v3, features, steps,
                 "{\"task\": \"classification\", \"classes\": [\"no\", \"yes\"], \"methods\": [\"predict\"]}"));
      },
      "needs 'output.classes' to list classes per output", "MultiOutputClassifier with one list of classes");
  throwsWith(
      [&] {
        load(doc(v3, features, "[" + lr("1") + "]",
                 "{\"task\": \"classification\", \"classes\": [[0, 1], [0, 1]], \"methods\": [\"predict\"]}"));
      },
      "which only a final MultiOutputClassifier, ClassifierChain", "a single-output model");
  // The sample: a label per output, each one of that output's classes.
  auto sample = [](const char* predict) {
    return std::string(", \"sample\": {\"inputs\": [{\"x0\": 2}], \"outputs\": {\"predict\": [") + predict + "]}}";
  };
  check(selfTest(*load(doc(v3, features, steps, output, sample("[\"yes\", 1]")))).passed,
        "selfTest of labels per output");
  throwsWith([&] { load(doc(v3, features, steps, output, sample("[\"yes\", \"no\"]"))); },
             "'sample.outputs.predict[0][1]' is not one of 'output.classes[1]'", "a sample label from another output");
  throwsWith([&] { load(doc(v3, features, steps, output, sample("\"yes\""))); },
             "must hold a label for each of the 2 outputs", "a sample with one label");
}

void testChains() {
  std::printf("chains\n");
  const std::string v3 = "\"format\": \"learnkit\", \"schema_version\": 3";
  const std::string features = "[{\"name\": \"x0\", \"type\": \"number\"}]";
  // Member 0 (output 1) reads x0; member 1 (output 0) reads x0 and member 0's label.
  const std::string m0 =
      "{\"name\": \"0\", \"steps\": [{\"type\": \"LogisticRegression\", \"coef\": [[1]], \"intercept\": [0], "
      "\"proba\": \"logistic\"}]}";
  const std::string m1 =
      "{\"name\": \"1\", \"steps\": [{\"type\": \"LogisticRegression\", \"coef\": [[0, 10]], \"intercept\": [-5], "
      "\"proba\": \"logistic\"}]}";
  auto chain = [&](const std::string& fields) {
    return "[{\"type\": \"ClassifierChain\", \"estimators\": [" + m0 + ", " + m1 + "]" + fields + "}]";
  };
  const std::string output =
      "{\"task\": \"classification\", \"classes\": [[0, 1], [0, 1]], \"methods\": [\"predict\", \"predict_proba\"]}";
  const std::string ok = ", \"order\": [1, 0], \"chain_method\": \"predict\", \"values\": [[0, 1], [0, 1]]";
  {
    auto m = load(doc(v3, features, chain(ok), output));
    const auto p = runRows(*m, Method::Predict, {2.0, -2.0});
    // x0 = 2: output 1 is class 1, which output 0 reads (10 - 5 > 0); x0 = -2: both 0.
    check(p.size() == 4 && p[0] == 1 && p[1] == 1 && p[2] == 0 && p[3] == 0, "chain: each reads the earlier labels");
    check(std::find(m->methods.begin(), m->methods.end(), "predict_log_proba") != m->methods.end(),
          "chain: predict_log_proba");
  }
  throwsWith(
      [&] {
        load(doc(v3, features,
                 chain(", \"order\": [1, 1], \"chain_method\": \"predict\", \"values\": [[0, 1], [0, 1]]"), output));
      },
      "'steps[0].order' must list each output once", "order repeats an output");
  throwsWith(
      [&] {
        load(doc(v3, features,
                 chain(", \"order\": [1, 2], \"chain_method\": \"predict\", \"values\": [[0, 1], [0, 1]]"), output));
      },
      "'steps[0].order[1]' must be a whole number from 0 to 1", "order out of range");
  throwsWith(
      [&] {
        load(doc(v3, features, chain(", \"order\": [1, 0], \"chain_method\": \"score\", \"values\": [[0, 1], [0, 1]]"),
                 output));
      },
      "'steps[0].chain_method' must be predict", "an unknown chain_method");
  throwsWith(
      [&] {
        load(doc(v3, features, chain(", \"order\": [1, 0], \"chain_method\": \"predict\", \"values\": [[0, 1]]"),
                 output));
      },
      "'steps[0].values' must have one list per output (2)", "values per output");
  throwsWith(
      [&] {
        load(doc(v3, features, chain(", \"order\": [1, 0], \"chain_method\": \"predict\", \"values\": [[0, 1], [0]]"),
                 output));
      },
      "steps[0].values[1]", "values per class");
  throwsWith(
      [&] {
        load(doc(v3, features,
                 "[{\"type\": \"ClassifierChain\", \"estimators\": [" + m0 + ", " + m0 +
                     "], \"order\": [0, 1], \"chain_method\": \"predict\", \"values\": [[0, 1], [0, 1]]}]",
                 output));
      },
      "'steps[0].estimators[1].steps[0].coef[0]' has 1 values but the step receives columns: 2",
      "a member that ignores the chain");
  // RegressorChain: a value per target.
  {
    const std::string r =
        "[{\"type\": \"RegressorChain\", \"order\": [0, 1], \"estimators\": [{\"name\": \"0\", \"steps\": [{\"type\": "
        "\"Ridge\", \"coef\": [2], \"intercept\": 1}]}, {\"name\": \"1\", \"steps\": [{\"type\": \"Ridge\", \"coef\": "
        "[0, 3], \"intercept\": 0}]}]}]";
    auto m = load(doc(kHeader, features, r, "{\"task\": \"regression\", \"targets\": 2, \"methods\": [\"predict\"]}"));
    const auto p = runRows(*m, Method::Predict, {1.0});
    check(p.size() == 2 && p[0] == 3 && p[1] == 9, "regressor chain: the second reads the first");
  }
}

}  // namespace lktest

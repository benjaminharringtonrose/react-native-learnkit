// Fuzz target: a model file from anywhere (a download, a damaged cache) must
// either fail to load with an error or load into a model that is safe to run.
// So this loads the bytes and, when they load, runs every method the model
// claims on a few rows, and the self-test when there is a sample.
//
// Built with libFuzzer in CI (-fsanitize=fuzzer), or with standalone_main.cpp,
// which replays files and applies JSON-aware mutations (see that file).
// Run under ASan with allocator limits so that a file driving a huge
// allocation is a failure, not just slow: see test/fuzz/CMakeLists.txt.
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <limits>
#include <string>
#include <vector>

#include "Inference.h"
#include "Inspect.h"
#include "Model.h"

namespace {

using learnkit::Method;

// Rows that reach the edges of every step: zeros (the first fitted category),
// missing everywhere, and extreme or unknown values.
std::vector<double> rowsFor(const learnkit::Model& m, size_t* rows) {
  const size_t n = m.numFeatures();
  *rows = 3;
  std::vector<double> X(3 * n);
  for (size_t j = 0; j < n; ++j) {
    const bool category = m.features[j].type == learnkit::FeatureType::Category;
    X[j] = 0;
    X[n + j] = std::numeric_limits<double>::quiet_NaN();
    X[2 * n + j] = category ? learnkit::kUnknownString : (j % 2 ? 1e300 : -1e300);
  }
  return X;
}

}  // namespace

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
  try {  // the same bytes as a path or URI for loadModelFromFile
    learnkit::modelFilePath(std::string(reinterpret_cast<const char*>(data), size));
  } catch (const std::exception&) {
  }
  // inspectModel never throws, and never calls a file that loads unsupported.
  const learnkit::ModelInfo info = learnkit::inspectModel(reinterpret_cast<const char*>(data), size);
  std::shared_ptr<learnkit::Model> m;
  try {
    m = learnkit::loadModel(reinterpret_cast<const char*>(data), size);
  } catch (const std::exception&) {
    return 0;  // refused, with a message: the expected outcome for most inputs
  }
  if (!info.supported()) {
    std::fprintf(stderr, "inspectModel: %s\n", info.problems[0].c_str());
    std::abort();  // the model loaded, so inspect must not refuse it
  }
  size_t rows = 0;
  const std::vector<double> X = rowsFor(*m, &rows);
  for (Method method :
       {Method::Predict, Method::PredictProba, Method::DecisionFunction, Method::Transform, Method::ScoreSamples,
        Method::Apply, Method::PredictLogProba, Method::DecisionPath, Method::KNeighbors, Method::RadiusNeighbors,
        Method::StagedPredict, Method::StagedPredictProba, Method::StagedDecisionFunction, Method::PredictJointLogProba,
        Method::PredictStd, Method::PredictCov, Method::Mahalanobis}) {
    if (!learnkit::supports(*m, method)) continue;
    if (method == Method::PredictCov) {
      // Every pair of the rows, at once (run() refuses it).
      try {
        learnkit::runPacked(*m, method, X.data(), rows);
      } catch (const std::exception&) {
      }
      continue;
    }
    if (learnkit::isRagged(method)) {
      // Packed rows, one row at a time (an error is for that row).
      for (size_t r = 0; r < rows; ++r) {
        try {
          learnkit::runRagged(*m, method, X.data() + r * m->numFeatures(), 1);
        } catch (const std::exception&) {
        }
      }
    }
    // A buffer of exactly one row, so that a step writing past its width is
    // caught on the first row (in a batch's buffer it lands in the next row).
    std::vector<double> out(learnkit::outputWidth(*m, method));
    for (size_t r = 0; r < rows; ++r) {
      try {
        learnkit::run(*m, method, X.data() + r * m->numFeatures(), 1, out.data());
      } catch (const std::exception&) {
        // A value the model refuses (an infinity, a missing value a step
        // can't take): an error for that row, which is fine.
      }
    }
  }
  // Text and hashed-feature columns hold the call's own strings, which a
  // vectorizer splits into tokens and a hasher parses as JSON: text no file
  // can vouch for. Each row gets a different one: damaged UTF-8, the
  // repeats a token pattern backtracks over, deep or broken JSON, and a
  // piece of the input itself, so the fuzzer can shape it.
  bool hasText = false;
  for (const auto& f : m->features) {
    hasText = hasText || f.type == learnkit::FeatureType::Text || f.type == learnkit::FeatureType::Hashed;
  }
  if (hasText) {
    const std::string tail(reinterpret_cast<const char*>(data) + (size > 96 ? size - 96 : 0), size > 96 ? 96 : size);
    const std::string texts[] = {
        "",
        std::string("caf\xc3\xa9 \xff\xfe \xed\xa0\x80 \xf4\x90\x80\x80 \xc3") + std::string(1, '\0') + "end",
        std::string(3000, 'a') + " " + std::string(3000, '\'') + "b",
        "{\"a\": 1, \"b\": \"x\", \"c\": [\"u\", \"v\"], \"d\": {\"e\": null}, \"a\": 1e999}",
        std::string(300, '[') + std::string(300, '{'),
        "\xe1\xba\x9e\xc4\xb0\xef\xac\x83 I\xcc\x87 \xf0\x9f\x98\x80\xe2\x80\x8d\xf0\x9f\x92\xbb\t\r\n\x0b\x1c",
        tail,
    };
    const size_t count = sizeof texts / sizeof texts[0];
    learnkit::RowStrings strings(m->strings);
    const size_t n = m->numFeatures();
    std::vector<double> T(count * n);
    for (size_t r = 0; r < count; ++r) {
      for (size_t j = 0; j < n; ++j) {
        const learnkit::FeatureType type = m->features[j].type;
        T[r * n + j] =
            type == learnkit::FeatureType::Number ? static_cast<double>(r) : strings.id(texts[(r + j) % count]);
      }
    }
    for (Method method : {Method::Predict, Method::PredictProba, Method::DecisionFunction, Method::Transform,
                          Method::PredictLogProba, Method::ScoreSamples}) {
      if (!learnkit::supports(*m, method) || learnkit::isRagged(method)) continue;
      const size_t width = learnkit::outputWidth(*m, method);
      std::vector<double> out(width);
      for (size_t r = 0; r < count; ++r) {
        try {
          learnkit::run(*m, method, T.data() + r * n, 1, out.data(), &strings);
        } catch (const std::exception&) {
        }
      }
    }
  }
  // inverse_transform reads transform-width rows: values a step may refuse
  // (NaN, infinities, codes and bins out of range, fractions), each row a
  // different mix.
  if (learnkit::supports(*m, Method::InverseTransform)) {
    const double values[] = {0, 1, -1, 0.5, 2, 1e9, -1e300, std::nan(""), HUGE_VAL, -HUGE_VAL, 7, 1e300};
    const size_t n = sizeof values / sizeof values[0];
    const size_t in = learnkit::inputWidth(*m, Method::InverseTransform);
    const size_t width = learnkit::outputWidth(*m, Method::InverseTransform);
    std::vector<double> row(in), out(width);
    for (size_t r = 0; r < 2 * n; ++r) {
      for (size_t j = 0; j < in; ++j) row[j] = r < n ? values[(r + j) % n] : values[(r * 7 + j * 3) % n];
      try {
        learnkit::run(*m, Method::InverseTransform, row.data(), 1, out.data());
      } catch (const std::exception&) {
      }
    }
  }
  // score (0.20): the rows with targets a classifier may or may not know
  // (indices in and out of range), values a GLM's range refuses, and
  // weights, some of them zero.
  if (m->score != learnkit::ScoreKind::None && rows > 0) {
    const double targets[] = {0, 1, -1, 2, 0.5, 1e300, -3};
    std::vector<double> y(rows * m->targets), w(rows);
    for (size_t i = 0; i < y.size(); ++i) y[i] = targets[i % (sizeof targets / sizeof targets[0])];
    for (size_t r = 0; r < rows; ++r) w[r] = static_cast<double>(r % 3);
    for (const double* weights : {static_cast<const double*>(nullptr), static_cast<const double*>(w.data())}) {
      try {
        learnkit::score(*m, X.data(), rows, y.data(), learnkit::scoreTakesWeights(*m) ? weights : nullptr);
      } catch (const std::exception&) {
      }
    }
  }
  if (m->hasSample) {
    try {
      learnkit::selfTest(*m);
    } catch (const std::exception&) {
    }
  }
  return 0;
}

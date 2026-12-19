// learnkit::Model: a parsed and validated .lk.json model file.
//
// The file format is specified in docs/model-format.md. This header is the C++
// side of that spec: loadModel() checks every field it reads and throws
// std::runtime_error with a message that names the offending field.
//
// A loaded model holds its pipeline as runtime steps (Steps.h); Inference.h
// runs them. The step kinds the runtime knows are registered in Model.cpp
// (supportedSteps()).
//
// Core files are C++17 (test/cpp builds them that way); only the JSI layer may
// use C++20.
#pragma once

#include <cstddef>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "Steps.h"

namespace learnkit {

// The schema_version this runtime reads. Bump together with the exporter's
// SCHEMA_VERSION (python/learnkit_export/_format.py) and docs/model-format.md.
constexpr int kSchemaVersion = 5;
// The first schema_version whose files may hold packed arrays (Packed.h).
constexpr int kPackedSchemaVersion = 2;
// The first schema_version whose classifiers may have several outputs
// (output.classes a list per output).
constexpr int kMultiOutputSchemaVersion = 3;
// The first schema_version whose ColumnTransformer branches may carry a
// "weight" (transformer_weights), which older runtimes would ignore.
constexpr int kWeightsSchemaVersion = 4;
// The first schema_version whose steps may use 0.22's options through a field
// older runtimes would ignore: a text vectorizer's "analyzer" other than "word",
// or its "strip_accents"; a CatBoost classifier's "probability_threshold"; a
// step's "fit_dtype" (fitted on float32 data: the sample's tolerance); boolean
// class labels, which older runtimes would read as 0 and 1.
constexpr int kOptionsSchemaVersion = 5;

// The most columns one row of a method's output may have (2^16).
constexpr size_t kMaxOutputColumns = 65536;

// number: a number or null. category: a string or null. text: a string.
// hashed (0.20): what FeatureHasher takes, a dict of names to numbers or
// strings, a list of names, or a list of [name, value] pairs.
enum class FeatureType { Number, Category, Text, Hashed };

struct Feature {
  std::string name;
  FeatureType type = FeatureType::Number;
  // A category feature's known strings ("categories" in the file; may be
  // empty), for apps to offer. Steps don't read them.
  std::vector<std::string> categories;
  // "optional": a row may leave the feature out (a DictVectorizer's keys).
  // A left-out number reads as 0, a left-out category as a string the model
  // doesn't know: absentValue().
  bool optional = false;
};

// A hashed feature's value as the JSON its column's string holds: the app's
// and the sample's values go through it, so both give the same bits. NaN is
// null and infinities are 1e999 and -1e999 (which read back as themselves);
// a finite number is written so that it reads back exactly.
std::string hashedNumber(double v);
std::string hashedString(const std::string& s);
// A sample's value, from the file (`path` names it in errors).
std::string hashedJson(const Value& v, const std::string& path);
// How deep a hashed value's arrays and objects may nest (a list of pairs is
// 2); readers refuse deeper ones before writing them.
constexpr int kMaxHashedDepth = 8;

// The value a row that leaves out optional feature `f` holds there.
inline double absentValue(const Feature& f) {
  return f.type == FeatureType::Number ? 0.0 : kUnknownString;
}

enum class Task { Classification, Regression, AnomalyDetection, Transform, Clustering, Neighbors, Density, Covariance };

// A class label as sklearn stores it in classes_: a string, a number, or
// (0.22, schema_version 5) a boolean, held as 0 or 1 in `number`.
struct Label {
  bool isNumber = false;
  bool isBool = false;
  double number = 0;
  std::string text;
};

// One pipeline step as listed in the file. The runnable form is in
// Model::transformers and Model::estimator.
struct Step {
  std::string type;
};

// The parity sample embedded by the exporter: input rows as a row-major
// matrix (NaN for null) and, per method, the outputs scikit-learn gave for
// them, flattened row-major. A classifier's predict output holds class
// indices into Model::classes.
struct SampleOutput {
  Method method = Method::Predict;
  size_t width = 0;
  std::vector<double> values;
};

struct Sample {
  size_t rows = 0;
  std::vector<double> inputs;
  std::vector<SampleOutput> outputs;
};

struct Model {
  int schemaVersion = 0;
  std::string exporterVersion;
  std::string sklearnVersion;
  // The file's "metadata" object as JSON text ("" when absent): fields the
  // app wrote at export (a model version, a training date, metrics).
  std::string metadata;

  std::vector<Feature> features;
  std::vector<Step> steps;

  Task task = Task::Regression;
  std::vector<Label> classes;  // classification with one output
  // Classification with several outputs (MultiOutputClassifier): each
  // output's classes. `classes` is then empty; predict gives a class index
  // per output, predict_proba each output's probabilities one after another.
  std::vector<std::vector<Label>> outputClasses;
  // "output.names": each output's name, for a model with several outputs
  // (a multilabel model's labels, from the exporter's target_encoder); empty
  // when the file has none.
  std::vector<Label> outputNames;
  size_t targets = 1;                // values predict gives per row: targets, or outputClasses.size()
  std::vector<std::string> methods;  // sklearn method names, e.g. "predict_proba"
  size_t sourceBytes = 0;            // the size of the file it was read from
  bool hasSample = false;            // a parity sample is embedded
  // A step was fitted on float32 data (its "fit_dtype", 0.22): selfTest()
  // holds the model to float32's precision (kFloat32RelTol).
  bool float32 = false;
  Sample sample;

  // The pipeline: transformers in order, then the final estimator (null for a
  // pipeline of transformers only, whose task is "transform").
  std::vector<std::unique_ptr<Transformer>> transformers;
  std::unique_ptr<Estimator> estimator;
  // How predict_log_proba is computed, from the final step's scikit-learn
  // class: None where scikit-learn has none, LogOfProba for its
  // np.log(predict_proba(X)), Own where the estimator computes it (naive
  // Bayes: jll - logsumexp(jll)). Files never list it; the loader adds it to
  // `methods` (deriveMethods()).
  enum class LogProba { None, LogOfProba, Own };
  LogProba logProba = LogProba::None;
  // How score(X, y) works (0.20), from the final step: None for a model
  // without one. The loader adds "score" to `methods` otherwise.
  ScoreKind score = ScoreKind::None;
  // Whether it has inverse_transform: a pipeline of transformers, each with
  // an inverse (Transformer::hasInverse()), whose transform writes numbers.
  bool inverse = false;
  // The category strings the steps know. Input strings become their ids
  // (inputValue()).
  StringTable strings;

  size_t numFeatures() const { return features.size(); }
  // Whether any input feature holds strings (a category or text feature).
  bool hasCategories() const;
  // The value a category feature's string takes in an input row: its id, or
  // kUnknownString for a string no step knows.
  double categoryValue(const std::string& s) const { return strings.find(s); }
};

// The category strings of one call's input rows: a string the model knows
// reads as its id; one it doesn't gets an id from model.strings.size() up, so
// a transform that passes it through can give the string back.
class RowStrings : public CallStrings {
 public:
  explicit RowStrings(const StringTable& known) : known_(known) {}
  double id(const std::string& s);
  // The string an id stands for; nullptr for kUnknownString.
  const std::string* text(double id) const override;

 private:
  const StringTable& known_;
  std::unordered_map<std::string, size_t> index_;
  std::vector<std::string> extra_;
};

const char* taskName(Task t);
const char* featureTypeName(FeatureType t);
// The kind of column a feature of type `t` gives.
ColumnKind columnKind(FeatureType t);

// Parses and validates a .lk.json document. Throws std::runtime_error.
// With `expectedSha256` (64 hex digits), the bytes are checked against it
// first, and a file with any other content is refused.
// Which library model format the bytes start as, by their first bytes:
// XGBoost UBJSON or LightGBM text (XGBoost JSON needs parsing to tell), or
// None. loadModel() reads these as well as learnkit files.
enum class LibraryFormat { None, XGBoostUbjson, LightGBMText };
LibraryFormat libraryFormat(const char* data, size_t size);

std::shared_ptr<Model> loadModel(const char* data, size_t size, const std::string& expectedSha256 = "");

// The file path in `pathOrUri`: a plain path, or a file:// URI (as
// expo-file-system returns), percent-decoded. Throws std::runtime_error for
// other schemes (content://, http://, ...), which name no file this process
// can open.
std::string modelFilePath(const std::string& pathOrUri);

// The bytes of the file at `pathOrUri` (see modelFilePath); `resolvedPath`
// gets the file path. Errors name the file.
std::string readModelFile(const std::string& pathOrUri, std::string* resolvedPath = nullptr);

// Reads the model file at `pathOrUri` (see modelFilePath) and loads it.
// Errors name the file.
std::shared_ptr<Model> loadModelFile(const std::string& pathOrUri, const std::string& expectedSha256 = "");

// Keeps only boosting rounds [begin, end) of a model whose final step is
// XGBoost, LightGBM or CatBoost (the iterationRange load option), right after loading
// and before the model is shared. The parity sample, computed with every
// round, is dropped. Throws for any other model or a range outside its rounds.
void keepIterations(Model& m, double begin, double end);

// For steps that hold whole pipelines (ensembles): reads the "steps" array
// of `json` (at `path`, e.g. "steps[0].estimators[1].") as a pipeline that
// takes the columns `in` describes and ends in an estimator for `task`, and
// returns it as one estimator. `label` names it in messages; `owner` says who
// needs `task` ("VotingClassifier"). Classifiers inside take in.numClasses.
// A regressor must predict `outputs` values per row (one, but for a
// TransformedTargetRegressor of several targets).
std::unique_ptr<Estimator> readNestedPipeline(const Value& json, const std::string& path, const std::string& label,
                                              const StepInput& in, Task task, const std::string& owner,
                                              size_t outputs = 1);

// The step kinds this runtime can run (sklearn class names).
const std::vector<std::string>& supportedSteps();

// Whether `type` is a step kind this runtime runs as an estimator (not a
// transformer).
bool isEstimatorStep(const std::string& type);

// How scikit-learn computes predict_log_proba for a model whose final step is
// of `finalType` (given it has predict_proba).
Model::LogProba logProbaFor(const std::string& finalType);

// Whether a model whose final step has this type has decision_path (a
// decision tree, a random forest or extra trees; scikit-learn's own,
// offered after any preprocessing steps too).
bool hasDecisionPath(const std::string& finalType);

// Whether a model whose final step has this type has kneighbors without
// listing it: KNeighborsClassifier, KNeighborsRegressor, LocalOutlierFactor.
// (NearestNeighbors lists it.)
bool hasKNeighbors(const std::string& finalType);
// Whether a model ending in `finalType` has predict_joint_log_proba (naive
// Bayes).
bool hasJointLogProba(const std::string& finalType);

// Whether a model whose final step has this type has radius_neighbors
// (never listed): RadiusNeighborsClassifier, RadiusNeighborsRegressor,
// NearestNeighbors.
bool hasRadiusNeighbors(const std::string& finalType);

// The staged methods (never listed) a model whose final step has this type
// has: gradient boosting's, staged_predict, and for a classifier
// staged_predict_proba and staged_decision_function.
std::vector<Method> stagedMethods(const std::string& finalType);

// The sklearn method names a file may list in output.methods.
const std::unordered_set<std::string>& knownMethods();

}  // namespace learnkit

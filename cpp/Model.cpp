#include "Model.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_set>

#include "Inference.h"
#include "JsonValue.h"
#include "Packed.h"
#include "Sha256.h"

namespace learnkit {

namespace {

[[noreturn]] void fail(const std::string& msg) {
  throw std::runtime_error(msg);
}

// The file names something this runtime doesn't know (the code "unsupported").
[[noreturn]] void unsupported(const std::string& msg) {
  throw UnsupportedError(msg);
}

const Value& require(const Value& obj, const char* key, std::string_view path) {
  const Value* v = obj.find(key);
  if (!v) fail("model file is missing '" + std::string(path) + key + "'");
  return *v;
}

const Value& requireObject(const Value& obj, const char* key, std::string_view path) {
  const Value& v = require(obj, key, path);
  if (!v.isObject()) fail("'" + std::string(path) + key + "' must be an object");
  return v;
}

const Value& requireArray(const Value& obj, const char* key, std::string_view path) {
  const Value& v = require(obj, key, path);
  if (!v.isArray()) fail("'" + std::string(path) + key + "' must be an array");
  return v;
}

const std::string& requireString(const Value& obj, const char* key, std::string_view path) {
  const Value& v = require(obj, key, path);
  if (!v.isString()) fail("'" + std::string(path) + key + "' must be a string");
  return v.string();
}

// Elements of a mixed array, including numeric ones stored compactly.
bool elementIsObject(const Value& arr, size_t i) {
  return arr.type() == Value::Type::Array && arr.at(i).isObject();
}

// ---------------------------------------------------------------------------
// Step registry: every step kind the runtime runs. Register a new kind here
// and in the exporter (python/learnkit_export/_steps.py), and list it in
// docs/supported-models.md.
// ---------------------------------------------------------------------------

enum class Role { Transformer, Regressor, Classifier, AnomalyDetector, Clusterer, Neighbors, Density, Covariance };

struct StepKind {
  const char* type;
  Role role;
  TransformerFactory transformer;
  EstimatorFactory estimator;
};

const std::vector<StepKind>& stepKinds() {
  static const std::vector<StepKind> kinds = {
      {"StandardScaler", Role::Transformer, makeStandardScaler, nullptr},
      {"MinMaxScaler", Role::Transformer, makeMinMaxScaler, nullptr},
      {"MaxAbsScaler", Role::Transformer, makeMaxAbsScaler, nullptr},
      {"RobustScaler", Role::Transformer, makeRobustScaler, nullptr},
      {"SimpleImputer", Role::Transformer, makeSimpleImputer, nullptr},
      {"MissingIndicator", Role::Transformer, makeMissingIndicator, nullptr},
      {"KNNImputer", Role::Transformer, makeKNNImputer, nullptr},
      {"IterativeImputer", Role::Transformer, makeIterativeImputer, nullptr},
      {"OneHotEncoder", Role::Transformer, makeOneHotEncoder, nullptr},
      {"DictVectorizer", Role::Transformer, makeDictVectorizer, nullptr},
      {"CountVectorizer", Role::Transformer, makeCountVectorizer, nullptr},
      {"TfidfVectorizer", Role::Transformer, makeTfidfVectorizer, nullptr},
      {"TfidfTransformer", Role::Transformer, makeTfidfTransformer, nullptr},
      {"HashingVectorizer", Role::Transformer, makeHashingVectorizer, nullptr},
      {"FeatureHasher", Role::Transformer, makeFeatureHasher, nullptr},
      {"OrdinalEncoder", Role::Transformer, makeOrdinalEncoder, nullptr},
      {"TargetEncoder", Role::Transformer, makeTargetEncoder, nullptr},
      {"ColumnTransformer", Role::Transformer, makeColumnTransformer, nullptr},
      {"FeatureUnion", Role::Transformer, makeFeatureUnion, nullptr},
      {"Binarizer", Role::Transformer, makeBinarizer, nullptr},
      {"Normalizer", Role::Transformer, makeNormalizer, nullptr},
      {"KBinsDiscretizer", Role::Transformer, makeKBinsDiscretizer, nullptr},
      {"PolynomialFeatures", Role::Transformer, makePolynomialFeatures, nullptr},
      {"PowerTransformer", Role::Transformer, makePowerTransformer, nullptr},
      {"QuantileTransformer", Role::Transformer, makeQuantileTransformer, nullptr},
      {"SplineTransformer", Role::Transformer, makeSplineTransformer, nullptr},
      {"FunctionTransformer", Role::Transformer, makeFunctionTransformer, nullptr},
      {"PCA", Role::Transformer, makePCA, nullptr},
      {"IncrementalPCA", Role::Transformer, makePCA, nullptr},
      {"TruncatedSVD", Role::Transformer, makeTruncatedSVD, nullptr},
      {"FastICA", Role::Transformer, makeProjection, nullptr},
      {"FactorAnalysis", Role::Transformer, makeProjection, nullptr},
      {"GaussianRandomProjection", Role::Transformer, makeProjection, nullptr},
      {"SparseRandomProjection", Role::Transformer, makeProjection, nullptr},
      {"NeighborhoodComponentsAnalysis", Role::Transformer, makeProjection, nullptr},
      {"PLSSVD", Role::Transformer, makeProjection, nullptr},
      {"BernoulliRBM", Role::Transformer, makeProjection, nullptr},
      {"KernelPCA", Role::Transformer, makeKernelTransformer, nullptr},
      {"Nystroem", Role::Transformer, makeKernelTransformer, nullptr},
      {"RBFSampler", Role::Transformer, makeSampler, nullptr},
      {"SkewedChi2Sampler", Role::Transformer, makeSampler, nullptr},
      {"AdditiveChi2Sampler", Role::Transformer, makeAdditiveChi2Sampler, nullptr},
      {"PolynomialCountSketch", Role::Transformer, makePolynomialCountSketch, nullptr},
      {"FeatureAgglomeration", Role::Transformer, makeFeatureAgglomeration, nullptr},
      {"Isomap", Role::Transformer, makeIsomap, nullptr},
      {"LocallyLinearEmbedding", Role::Transformer, makeLocallyLinearEmbedding, nullptr},
      {"KNeighborsTransformer", Role::Transformer, makeNeighborsTransformer, nullptr},
      {"RadiusNeighborsTransformer", Role::Transformer, makeNeighborsTransformer, nullptr},
      {"SparsePCA", Role::Transformer, makeProjection, nullptr},
      {"MiniBatchSparsePCA", Role::Transformer, makeProjection, nullptr},
      {"NMF", Role::Transformer, makeNmf, nullptr},
      {"MiniBatchNMF", Role::Transformer, makeNmf, nullptr},
      {"SparseCoder", Role::Transformer, makeSparseCoder, nullptr},
      {"DictionaryLearning", Role::Transformer, makeSparseCoder, nullptr},
      {"MiniBatchDictionaryLearning", Role::Transformer, makeSparseCoder, nullptr},
      {"LatentDirichletAllocation", Role::Transformer, makeLatentDirichletAllocation, nullptr},
      {"VarianceThreshold", Role::Transformer, makeFeatureSelector, nullptr},
      {"SelectKBest", Role::Transformer, makeFeatureSelector, nullptr},
      {"SelectPercentile", Role::Transformer, makeFeatureSelector, nullptr},
      {"SelectFpr", Role::Transformer, makeFeatureSelector, nullptr},
      {"SelectFdr", Role::Transformer, makeFeatureSelector, nullptr},
      {"SelectFwe", Role::Transformer, makeFeatureSelector, nullptr},
      {"GenericUnivariateSelect", Role::Transformer, makeFeatureSelector, nullptr},
      {"SelectFromModel", Role::Transformer, makeFeatureSelector, nullptr},
      {"RFE", Role::Transformer, makeFeatureSelector, nullptr},
      {"RFECV", Role::Transformer, makeFeatureSelector, nullptr},
      {"SequentialFeatureSelector", Role::Transformer, makeFeatureSelector, nullptr},
      {"LinearRegression", Role::Regressor, nullptr, makeLinearRegressor},
      {"PLSRegression", Role::Regressor, nullptr, makePlsRegressor},
      {"PLSCanonical", Role::Regressor, nullptr, makePlsRegressor},
      {"CCA", Role::Regressor, nullptr, makePlsRegressor},
      // An estimator with a transformer factory runs as one (its
      // transform) before the final step.
      {"LinearDiscriminantAnalysis", Role::Classifier, makeProjectionOfEstimator, makeLinearDiscriminantAnalysis},
      {"Ridge", Role::Regressor, nullptr, makeLinearRegressor},
      {"Lasso", Role::Regressor, nullptr, makeLinearRegressor},
      {"ElasticNet", Role::Regressor, nullptr, makeLinearRegressor},
      {"SGDRegressor", Role::Regressor, nullptr, makeLinearRegressor},
      {"LogisticRegression", Role::Classifier, nullptr, makeLinearClassifier},
      {"SGDClassifier", Role::Classifier, nullptr, makeLinearClassifier},
      {"LinearSVC", Role::Classifier, nullptr, makeLinearClassifier},
      {"RidgeCV", Role::Regressor, nullptr, makeLinearRegressor},
      {"LassoCV", Role::Regressor, nullptr, makeLinearRegressor},
      {"ElasticNetCV", Role::Regressor, nullptr, makeLinearRegressor},
      {"Lars", Role::Regressor, nullptr, makeLinearRegressor},
      {"LarsCV", Role::Regressor, nullptr, makeLinearRegressor},
      {"LassoLars", Role::Regressor, nullptr, makeLinearRegressor},
      {"LassoLarsCV", Role::Regressor, nullptr, makeLinearRegressor},
      {"LassoLarsIC", Role::Regressor, nullptr, makeLinearRegressor},
      {"OrthogonalMatchingPursuit", Role::Regressor, nullptr, makeLinearRegressor},
      {"OrthogonalMatchingPursuitCV", Role::Regressor, nullptr, makeLinearRegressor},
      {"HuberRegressor", Role::Regressor, nullptr, makeLinearRegressor},
      {"QuantileRegressor", Role::Regressor, nullptr, makeLinearRegressor},
      {"TheilSenRegressor", Role::Regressor, nullptr, makeLinearRegressor},
      {"ARDRegression", Role::Regressor, nullptr, makeLinearRegressor},
      {"BayesianRidge", Role::Regressor, nullptr, makeLinearRegressor},
      {"LinearSVR", Role::Regressor, nullptr, makeLinearRegressor},
      {"PassiveAggressiveRegressor", Role::Regressor, nullptr, makeLinearRegressor},
      {"MultiTaskLasso", Role::Regressor, nullptr, makeLinearRegressor},
      {"MultiTaskElasticNet", Role::Regressor, nullptr, makeLinearRegressor},
      {"MultiTaskLassoCV", Role::Regressor, nullptr, makeLinearRegressor},
      {"MultiTaskElasticNetCV", Role::Regressor, nullptr, makeLinearRegressor},
      {"PoissonRegressor", Role::Regressor, nullptr, makeLinearRegressor},
      {"GammaRegressor", Role::Regressor, nullptr, makeLinearRegressor},
      {"TweedieRegressor", Role::Regressor, nullptr, makeLinearRegressor},
      {"LogisticRegressionCV", Role::Classifier, nullptr, makeLinearClassifier},
      {"RidgeClassifier", Role::Classifier, nullptr, makeLinearClassifier},
      {"RidgeClassifierCV", Role::Classifier, nullptr, makeLinearClassifier},
      {"Perceptron", Role::Classifier, nullptr, makeLinearClassifier},
      {"PassiveAggressiveClassifier", Role::Classifier, nullptr, makeLinearClassifier},
      {"SGDOneClassSVM", Role::AnomalyDetector, nullptr, makeLinearOneClass},
      {"DummyClassifier", Role::Classifier, nullptr, makeDummyClassifier},
      {"DummyRegressor", Role::Regressor, nullptr, makeDummyRegressor},
      {"DecisionTreeClassifier", Role::Classifier, nullptr, makeForestClassifier},
      {"DecisionTreeRegressor", Role::Regressor, nullptr, makeForestRegressor},
      {"RandomForestClassifier", Role::Classifier, nullptr, makeForestClassifier},
      {"RandomForestRegressor", Role::Regressor, nullptr, makeForestRegressor},
      {"ExtraTreesClassifier", Role::Classifier, nullptr, makeForestClassifier},
      {"ExtraTreesRegressor", Role::Regressor, nullptr, makeForestRegressor},
      {"ExtraTreeClassifier", Role::Classifier, nullptr, makeForestClassifier},
      {"ExtraTreeRegressor", Role::Regressor, nullptr, makeForestRegressor},
      {"GradientBoostingClassifier", Role::Classifier, nullptr, makeGradientBoostingClassifier},
      {"GradientBoostingRegressor", Role::Regressor, nullptr, makeGradientBoostingRegressor},
      {"HistGradientBoostingClassifier", Role::Classifier, nullptr, makeHistGradientBoostingClassifier},
      {"HistGradientBoostingRegressor", Role::Regressor, nullptr, makeHistGradientBoostingRegressor},
      {"XGBClassifier", Role::Classifier, nullptr, makeXGBClassifier},
      {"XGBRegressor", Role::Regressor, nullptr, makeXGBRegressor},
      {"XGBRFClassifier", Role::Classifier, nullptr, makeXGBClassifier},
      {"XGBRFRegressor", Role::Regressor, nullptr, makeXGBRegressor},
      {"LGBMClassifier", Role::Classifier, nullptr, makeLGBMClassifier},
      {"LGBMRegressor", Role::Regressor, nullptr, makeLGBMRegressor},
      {"CatBoostClassifier", Role::Classifier, nullptr, makeCatBoostClassifier},
      {"CatBoostRegressor", Role::Regressor, nullptr, makeCatBoostRegressor},
      // Rankers (0.22): predict is one score per row, as a regressor's.
      {"XGBRanker", Role::Regressor, nullptr, makeXGBRanker},
      {"LGBMRanker", Role::Regressor, nullptr, makeLGBMRanker},
      {"CatBoostRanker", Role::Regressor, nullptr, makeCatBoostRanker},
      {"IsolationForest", Role::AnomalyDetector, nullptr, makeIsolationForest},
      {"RandomTreesEmbedding", Role::Transformer, makeRandomTreesEmbedding, nullptr},
      {"KMeans", Role::Clusterer, nullptr, makeKMeans},
      {"MiniBatchKMeans", Role::Clusterer, nullptr, makeKMeans},
      {"BisectingKMeans", Role::Clusterer, nullptr, makeBisectingKMeans},
      {"AffinityPropagation", Role::Clusterer, nullptr, makeNearestCentre},
      {"MeanShift", Role::Clusterer, nullptr, makeNearestCentre},
      {"Birch", Role::Clusterer, nullptr, makeBirch},
      {"VotingClassifier", Role::Classifier, nullptr, makeVotingClassifier},
      {"VotingRegressor", Role::Regressor, nullptr, makeVotingRegressor},
      {"StackingClassifier", Role::Classifier, nullptr, makeStackingClassifier},
      {"StackingRegressor", Role::Regressor, nullptr, makeStackingRegressor},
      {"OneVsRestClassifier", Role::Classifier, nullptr, makeOneVsRestClassifier},
      {"OneVsOneClassifier", Role::Classifier, nullptr, makeOneVsOneClassifier},
      {"CalibratedClassifierCV", Role::Classifier, nullptr, makeCalibratedClassifierCV},
      {"FixedThresholdClassifier", Role::Classifier, nullptr, makeThresholdClassifier},
      {"TunedThresholdClassifierCV", Role::Classifier, nullptr, makeThresholdClassifier},
      {"IsotonicRegression", Role::Regressor, nullptr, makeIsotonicRegression},
      {"NearestCentroid", Role::Classifier, nullptr, makeNearestCentroid},
      {"CategoricalNB", Role::Classifier, nullptr, makeCategoricalNB},
      {"AdaBoostClassifier", Role::Classifier, nullptr, makeAdaBoostClassifier},
      {"AdaBoostRegressor", Role::Regressor, nullptr, makeAdaBoostRegressor},
      {"BaggingClassifier", Role::Classifier, nullptr, makeBaggingClassifier},
      {"BaggingRegressor", Role::Regressor, nullptr, makeBaggingRegressor},
      {"TransformedTargetRegressor", Role::Regressor, nullptr, makeTransformedTargetRegressor},
      {"MultiOutputRegressor", Role::Regressor, nullptr, makeMultiOutputRegressor},
      {"MultiOutputClassifier", Role::Classifier, nullptr, makeMultiOutputClassifier},
      {"ClassifierChain", Role::Classifier, nullptr, makeClassifierChain},
      {"OutputCodeClassifier", Role::Classifier, nullptr, makeOutputCodeClassifier},
      {"RegressorChain", Role::Regressor, nullptr, makeRegressorChain},
      {"GaussianNB", Role::Classifier, nullptr, makeGaussianNB},
      {"MultinomialNB", Role::Classifier, nullptr, makeDiscreteNB},
      {"BernoulliNB", Role::Classifier, nullptr, makeDiscreteNB},
      {"ComplementNB", Role::Classifier, nullptr, makeDiscreteNB},
      {"MLPClassifier", Role::Classifier, nullptr, makeMlpClassifier},
      {"MLPRegressor", Role::Regressor, nullptr, makeMlpRegressor},
      {"SVC", Role::Classifier, nullptr, makeSvmClassifier},
      {"NuSVC", Role::Classifier, nullptr, makeSvmClassifier},
      {"SVR", Role::Regressor, nullptr, makeSvmRegressor},
      {"NuSVR", Role::Regressor, nullptr, makeSvmRegressor},
      {"OneClassSVM", Role::AnomalyDetector, nullptr, makeOneClassSvm},
      {"KNeighborsClassifier", Role::Classifier, nullptr, makeKNeighborsClassifier},
      {"KNeighborsRegressor", Role::Regressor, nullptr, makeKNeighborsRegressor},
      {"RadiusNeighborsClassifier", Role::Classifier, nullptr, makeRadiusNeighborsClassifier},
      {"RadiusNeighborsRegressor", Role::Regressor, nullptr, makeRadiusNeighborsRegressor},
      {"LocalOutlierFactor", Role::AnomalyDetector, nullptr, makeLocalOutlierFactor},
      {"NearestNeighbors", Role::Neighbors, nullptr, makeNearestNeighbors},
      {"GaussianMixture", Role::Clusterer, nullptr, makeGaussianMixture},
      {"BayesianGaussianMixture", Role::Clusterer, nullptr, makeGaussianMixture},
      {"QuadraticDiscriminantAnalysis", Role::Classifier, nullptr, makeQuadraticDiscriminantAnalysis},
      {"EllipticEnvelope", Role::AnomalyDetector, nullptr, makeEllipticEnvelope},
      {"KernelRidge", Role::Regressor, nullptr, makeKernelRidge},
      {"KernelDensity", Role::Density, nullptr, makeKernelDensity},
      {"LabelPropagation", Role::Classifier, nullptr, makeLabelPropagation},
      {"LabelSpreading", Role::Classifier, nullptr, makeLabelPropagation},
      {"EmpiricalCovariance", Role::Covariance, nullptr, makeCovarianceEstimator},
      {"ShrunkCovariance", Role::Covariance, nullptr, makeCovarianceEstimator},
      {"LedoitWolf", Role::Covariance, nullptr, makeCovarianceEstimator},
      {"OAS", Role::Covariance, nullptr, makeCovarianceEstimator},
      {"MinCovDet", Role::Covariance, nullptr, makeCovarianceEstimator},
      {"GraphicalLasso", Role::Covariance, nullptr, makeCovarianceEstimator},
      {"GraphicalLassoCV", Role::Covariance, nullptr, makeCovarianceEstimator},
      {"GaussianProcessRegressor", Role::Regressor, nullptr, makeGaussianProcessRegressor},
      {"GaussianProcessClassifier", Role::Classifier, nullptr, makeGaussianProcessClassifier},
  };
  return kinds;
}

const StepKind* findStepKind(const std::string& type) {
  for (const auto& k : stepKinds()) {
    if (type == k.type) return &k;
  }
  return nullptr;
}

Task parseTask(const std::string& s) {
  if (s == "classification") return Task::Classification;
  if (s == "regression") return Task::Regression;
  if (s == "anomaly_detection") return Task::AnomalyDetection;
  if (s == "transform") return Task::Transform;
  if (s == "clustering") return Task::Clustering;
  if (s == "neighbors") return Task::Neighbors;
  if (s == "density") return Task::Density;
  if (s == "covariance") return Task::Covariance;
  unsupported(
      "'output.task' must be one of classification, regression, anomaly_detection, transform, clustering, neighbors, "
      "density, covariance (got '" +
      s + "')");
}

void readHeader(const Value& root, Model& m) {
  const Value* format = root.find("format");
  if (!format || !format->isString() || format->string() != "learnkit") {
    fail("not a learnkit model file (expected \"format\": \"learnkit\"); export it with learnkit-export");
  }
  const Value& version = require(root, "schema_version", "");
  if (version.type() != Value::Type::Number || version.number() != std::floor(version.number()) ||
      version.number() < 1) {
    fail("'schema_version' must be a positive integer");
  }
  // Compared as a double: a version past int's range can't be converted.
  if (version.number() > kSchemaVersion) {
    unsupported("model file has schema_version " + formatDouble(version.number()) + " but this runtime reads up to " +
                std::to_string(kSchemaVersion) +
                "; upgrade react-native-learnkit or export with an older learnkit-export");
  }
  m.schemaVersion = static_cast<int>(version.number());
  m.exporterVersion = requireString(root, "exporter_version", "");
  m.sklearnVersion = requireString(root, "sklearn_version", "");
  if (const Value* metadata = root.find("metadata")) {
    if (!metadata->isObject()) fail("'metadata' must be an object");
    m.metadata = toJson(*metadata);
  }
}

void readInput(const Value& root, Model& m) {
  const Value& input = requireObject(root, "input", "");
  const Value& features = requireArray(input, "features", "input.");
  if (features.size() == 0) fail("'input.features' must not be empty");
  std::unordered_set<std::string> seen;
  for (size_t i = 0; i < features.size(); ++i) {
    const std::string path = "input.features[" + std::to_string(i) + "].";
    if (!elementIsObject(features, i)) fail("'input.features[" + std::to_string(i) + "]' must be an object");
    const Value& f = features.at(i);
    Feature feature;
    feature.name = requireString(f, "name", path);
    if (feature.name.empty()) fail("'" + path + "name' must not be empty");
    if (!seen.insert(feature.name).second) fail("duplicate feature name '" + feature.name + "'");
    const std::string& type = requireString(f, "type", path);
    if (type == "number") {
      feature.type = FeatureType::Number;
    } else if (type == "category") {
      feature.type = FeatureType::Category;
    } else if (type == "text") {
      feature.type = FeatureType::Text;
    } else if (type == "hashed") {
      feature.type = FeatureType::Hashed;
    } else {
      unsupported("'" + path + "type' must be 'number', 'category', 'text' or 'hashed' (got '" + type + "')");
    }
    const Value* cats = f.find("categories");
    if (cats && !cats->isNull()) {
      if (feature.type != FeatureType::Category) fail("'" + path + "categories' is only for a category feature");
      if (!cats->isArray()) fail("'" + path + "categories' must be an array of strings");
      for (size_t k = 0; k < cats->size(); ++k) {
        if (cats->type() != Value::Type::Array || !cats->at(k).isString()) {
          fail("'" + path + "categories' must be an array of strings");
        }
        feature.categories.push_back(cats->at(k).string());
      }
    }
    if (const Value* opt = f.find("optional"); opt && !opt->isNull()) {
      if (opt->type() != Value::Type::Bool) fail("'" + path + "optional' must be true or false");
      feature.optional = opt->number() != 0;
      // A hashed one is a DictVectorizer's key that holds lists (0.22):
      // left out, it's an empty list.
      if (feature.optional && feature.type == FeatureType::Text) {
        fail("'" + path + "optional' is only for a number, category or hashed feature");
      }
    }
    m.features.push_back(std::move(feature));
  }
}

// Refuses string columns reaching a step that takes only numbers.
void checkKinds(const StepBase& step) {
  for (size_t j = 0; j < step.inputWidth(); ++j) {
    if (step.inputKinds()[j] == ColumnKind::Text && !step.acceptsText()) {
      fail(step.label() + " can't read text, but its column '" + step.inputNames()[j] +
           "' holds text; turn it into numbers first (CountVectorizer)");
    }
    if (step.inputKinds()[j] == ColumnKind::Hashed && !step.acceptsText()) {
      fail(step.label() + " can't read hashed features, but its column '" + step.inputNames()[j] +
           "' holds them; turn them into numbers first (FeatureHasher)");
    }
  }
  if (step.acceptsStrings()) return;
  for (size_t j = 0; j < step.inputWidth(); ++j) {
    if (step.inputKinds()[j] == ColumnKind::String) {
      fail(step.label() + " needs numbers, but its column '" + step.inputNames()[j] +
           "' holds category strings; encode it first (OneHotEncoder or OrdinalEncoder)");
    }
  }
}

// A chain of steps read from a "steps" array: transformers, then at most one
// estimator, last.
struct Chain {
  std::vector<std::string> types;
  std::vector<std::unique_ptr<Transformer>> transformers;
  std::unique_ptr<Estimator> estimator;
};

// Reads `path` + "steps" from `parent`. Steps are labelled `prefix` + "step i
// (Type)"; an estimator must be for `task`, which `need` explains in messages
// ("'output.task' is regression").
Chain readChain(const Value& parent, const std::string& path, const std::string& prefix, ColumnNames names,
                std::vector<ColumnKind> kinds, StringTable& strings, size_t numClasses, Task task,
                const std::string& need, const std::vector<size_t>& outputClasses = {}) {
  const Value& steps = requireArray(parent, "steps", path);
  if (steps.size() == 0) fail("'" + path + "steps' must not be empty");
  Chain chain;
  for (size_t i = 0; i < steps.size(); ++i) {
    const std::string index = std::to_string(i);
    const std::string stepPath = path + "steps[" + index + "].";
    if (!elementIsObject(steps, i)) fail("'" + path + "steps[" + index + "]' must be an object");
    const Value& json = steps.at(i);
    const std::string type = requireString(json, "type", stepPath);
    const std::string label = prefix + "step " + index + " (" + type + ")";
    const StepKind* kind = findStepKind(type);
    if (!kind)
      unsupported(label + " is not supported by this version of react-native-learnkit; see docs/supported-models.md");
    if (chain.estimator) fail(label + " comes after the final estimator (" + chain.types.back() + ")");
    // "fit_dtype" (optional, 0.22): "float32" when the step was fitted on
    // float32 data ("float64", or no field, otherwise); fittedOnFloat32()
    // finds it.
    if (const Value* f = json.find("fit_dtype"); f && !f->isNull()) {
      if (!f->isString() || (f->string() != "float32" && f->string() != "float64")) {
        fail("'" + stepPath + "fit_dtype' must be \"float32\" or \"float64\"");
      }
    }
    StepInput in{json, stepPath, label, names, kinds, strings, numClasses, outputClasses};
    if (kind->role == Role::Transformer || (kind->transformer && i + 1 < steps.size())) {
      auto t = kind->transformer(in);
      checkKinds(*t);
      names = t->outputNames();
      kinds = t->outputKinds();
      chain.transformers.push_back(std::move(t));
    } else {
      const Task expected = kind->role == Role::Classifier   ? Task::Classification
                            : kind->role == Role::Regressor  ? Task::Regression
                            : kind->role == Role::Clusterer  ? Task::Clustering
                            : kind->role == Role::Neighbors  ? Task::Neighbors
                            : kind->role == Role::Density    ? Task::Density
                            : kind->role == Role::Covariance ? Task::Covariance
                                                             : Task::AnomalyDetection;
      if (task != expected) fail(label + " is for " + taskName(expected) + " but " + need);
      // A model that encodes its own categorical features (sklearn's
      // `_preprocessor`) carries that ColumnTransformer as "preprocessor". It
      // runs as part of this step, before the model.
      const Value* pre = json.find("preprocessor");
      if (pre && !pre->isNull()) {
        if (!pre->isObject()) fail("'" + stepPath + "preprocessor' must be an object or null");
        StepInput pin{*pre, stepPath + "preprocessor.", label + ", categorical encoding", names, kinds, strings, 0, {}};
        auto t = makeTransformer("ColumnTransformer", pin);
        in.names = t->outputNames();
        in.kinds = t->outputKinds();
        chain.transformers.push_back(std::move(t));
      }
      chain.estimator = kind->estimator(in);
      checkKinds(*chain.estimator);
    }
    chain.types.push_back(type);
  }
  return chain;
}

// Whether a step under `v`, at any depth (a ColumnTransformer's branches, an
// ensemble's pipelines), says "fit_dtype": "float32".
bool fittedOnFloat32(const Value& v) {
  if (v.isObject()) {
    const Value* f = v.find("fit_dtype");
    if (f && f->isString() && f->string() == "float32" && v.find("type")) return true;
    for (const auto& [key, member] : v.members()) {
      if (fittedOnFloat32(member)) return true;
    }
  } else if (v.type() == Value::Type::Array) {
    for (size_t i = 0; i < v.size(); ++i) {
      if (fittedOnFloat32(v.at(i))) return true;
    }
  }
  return false;
}

// Builds the pipeline. Runs after readOutput: classifiers need the classes.
void readSteps(const Value& root, Model& m) {
  ColumnNames names;
  std::vector<ColumnKind> kinds;
  for (const auto& f : m.features) {
    names.push_back(f.name);
    kinds.push_back(columnKind(f.type));
  }
  std::vector<size_t> outputClasses;
  for (const auto& c : m.outputClasses) outputClasses.push_back(c.size());
  if (!outputClasses.empty()) {
    // Only these final steps read classes per output (OneVsRestClassifier,
    // MLPClassifier, RidgeClassifier, the XGBoost and, from 0.22, CatBoost
    // classifiers fitted on a label indicator).
    static const std::unordered_set<std::string> multiOutput = {
        "MultiOutputClassifier", "ClassifierChain", "OneVsRestClassifier", "MLPClassifier",     "RidgeClassifier",
        "RidgeClassifierCV",     "XGBClassifier",   "XGBRFClassifier",     "CatBoostClassifier"};
    const Value& steps = requireArray(root, "steps", "");
    const Value* type = steps.size() > 0 && elementIsObject(steps, steps.size() - 1)
                            ? steps.at(steps.size() - 1).find("type")
                            : nullptr;
    if (!type || !type->isString() || !multiOutput.count(type->string())) {
      fail(
          "'output.classes' lists classes per output, which only a final MultiOutputClassifier, ClassifierChain, "
          "OneVsRestClassifier, MLPClassifier, RidgeClassifier, XGBClassifier or CatBoostClassifier step predicts");
    }
  }
  Chain chain = readChain(root, "", "", names, kinds, m.strings, m.classes.size(), m.task,
                          "'output.task' is " + std::string(taskName(m.task)), outputClasses);
  if (!chain.estimator && m.task != Task::Transform) {
    fail("'output.task' is " + std::string(taskName(m.task)) + " but the pipeline has no final estimator");
  }
  if (m.task == Task::Regression && chain.estimator->width(Method::Predict) != m.targets) {
    fail("'output.targets' is " + std::to_string(m.targets) + " but the model predicts " +
         std::to_string(chain.estimator->width(Method::Predict)) + " value(s) per row");
  }
  // Every method's row fits in kMaxOutputColumns. A HashingVectorizer's
  // n_features (up to 2^20) is the one width no array in the file backs; a
  // model after it backs it, but its transform alone would be megabytes a row.
  for (Method method : {Method::Predict, Method::PredictProba, Method::DecisionFunction, Method::Transform,
                        Method::ScoreSamples, Method::Apply}) {
    size_t width = 0;
    if (chain.estimator && chain.estimator->supports(method)) {
      width = chain.estimator->width(method);
    } else if (!chain.estimator && method == Method::Transform) {
      width = chain.transformers.back()->outputWidth();
    }
    if (width > kMaxOutputColumns) {
      fail("the model's " + std::string(methodName(method)) + " gives " + std::to_string(width) +
           " columns per row; this runtime returns at most " + std::to_string(kMaxOutputColumns) +
           " (a HashingVectorizer's output is for a model after it to read)");
    }
  }
  for (auto& type : chain.types) m.steps.push_back(Step{std::move(type)});
  m.transformers = std::move(chain.transformers);
  m.estimator = std::move(chain.estimator);
}

// Every method the file declares must be one the runtime computes.
void checkMethods(const Model& m) {
  for (const auto& name : m.methods) {
    Method method;
    if (!methodFromName(name, &method) || !supports(m, method)) {
      fail("'output.methods' lists '" + name + "', which this version of react-native-learnkit can't compute for " +
           "this model");
    }
  }
}

// The methods the runtime offers beyond the file's: predict_log_proba where
// scikit-learn has it for the final step's class (and the model has
// predict_proba, which SVC and SGDClassifier have only with some settings);
// inverse_transform for a pipeline of transformers that all have one;
// decision_path where the final step is a tree or a forest of them;
// kneighbors for the k-neighbours models (NearestNeighbors lists it);
// radius_neighbors for the radius models and NearestNeighbors;
// predict_joint_log_proba for naive Bayes.
void deriveMethods(Model& m) {
  if (!m.estimator && !m.transformers.empty()) {
    bool all = true;
    for (const auto& t : m.transformers) all = all && t->hasInverse();
    for (ColumnKind k : m.transformers.back()->outputKinds()) all = all && k == ColumnKind::Number;
    if (all) {
      m.inverse = true;
      m.methods.push_back(methodName(Method::InverseTransform));
    }
    // apply, from a last step that has it (RandomTreesEmbedding; from 0.16).
    if (m.transformers.back()->applyWidth() > 0) m.methods.push_back(methodName(Method::Apply));
    // score_samples and score, their mean (PCA, FactorAnalysis; 0.22).
    if (m.transformers.back()->hasScoreSamples()) {
      m.methods.push_back(methodName(Method::ScoreSamples));
      m.score = ScoreKind::MeanScoreSamples;
      m.methods.push_back(kScoreMethod);
    }
    return;
  }
  if (!m.estimator || m.steps.empty()) return;
  const Model::LogProba kind = logProbaFor(m.steps.back().type);
  // Only where the file offers predict_proba (as inspectModel reads it): a
  // classifier fitted on one class is a DummyClassifier offering only predict
  // when scikit-learn's predict_proba isn't one column of 1 (0.22).
  const bool proba = std::find(m.methods.begin(), m.methods.end(), "predict_proba") != m.methods.end();
  if (kind != Model::LogProba::None && proba && m.estimator->supports(Method::PredictProba) &&
      (kind != Model::LogProba::Own || m.estimator->supports(Method::PredictLogProba))) {
    m.logProba = kind;
    m.methods.push_back(methodName(Method::PredictLogProba));
  }
  if (hasDecisionPath(m.steps.back().type)) m.methods.push_back(methodName(Method::DecisionPath));
  if (hasKNeighbors(m.steps.back().type)) m.methods.push_back(methodName(Method::KNeighbors));
  if (hasJointLogProba(m.steps.back().type) && m.estimator->supports(Method::PredictJointLogProba)) {
    m.methods.push_back(methodName(Method::PredictJointLogProba));
  }
  if (hasRadiusNeighbors(m.steps.back().type)) m.methods.push_back(methodName(Method::RadiusNeighbors));
  for (Method staged : stagedMethods(m.steps.back().type)) {
    if (m.estimator->supports(staged)) m.methods.push_back(methodName(staged));
  }
  // predict(return_std=True), predict(return_cov=True) (0.19).
  for (Method m2 : {Method::PredictStd, Method::PredictCov}) {
    if (m.estimator->supports(m2)) m.methods.push_back(methodName(m2));
  }
  // score (0.20): the estimator's own, or a classifier's accuracy and a
  // regressor's R^2 (ClassifierMixin, RegressorMixin).
  ScoreKind score = m.estimator->scoreKind();
  if (score == ScoreKind::Default) {
    score = m.task == Task::Classification ? ScoreKind::Accuracy
            : m.task == Task::Regression   ? ScoreKind::R2
                                           : ScoreKind::None;
  }
  m.score = score;
  if (score != ScoreKind::None) m.methods.push_back(kScoreMethod);
}

// A list of class labels, each a string, a number or (schema_version 5) a
// boolean. A list mixes booleans with nothing else, as numpy's classes_ can't.
std::vector<Label> readLabels(const Value& list, const std::string& path, int schemaVersion) {
  std::vector<Label> labels;
  size_t booleans = 0;
  for (size_t i = 0; i < list.size(); ++i) {
    Label label;
    if (list.type() != Value::Type::NumberArray && list.at(i).type() == Value::Type::Bool) {
      if (schemaVersion < kOptionsSchemaVersion) {
        fail("'" + path + "[" + std::to_string(i) + "]' is a boolean, which needs schema_version " +
             std::to_string(kOptionsSchemaVersion) + " (the file has " + std::to_string(schemaVersion) + ")");
      }
      label.isBool = true;
      label.number = list.at(i).number();
      ++booleans;
    } else if (list.type() == Value::Type::NumberArray || list.at(i).isNumber()) {
      label.isNumber = true;
      label.number = list.numberAt(i);
    } else if (list.at(i).isString()) {
      label.text = list.at(i).string();
    } else {
      fail("'" + path + "[" + std::to_string(i) + "]' must be a string or a number");
    }
    labels.push_back(std::move(label));
  }
  if (booleans != 0 && booleans != labels.size()) fail("'" + path + "' mixes booleans with other labels");
  return labels;
}

void readOutput(const Value& root, Model& m) {
  const Value& output = requireObject(root, "output", "");
  m.task = parseTask(requireString(output, "task", "output."));

  const Value* classes = output.find("classes");
  if (m.task == Task::Classification) {
    if (!classes || !classes->isArray() || classes->size() == 0) {
      fail("'output.classes' must list the classifier's classes");
    }
    // A list per output: a classifier with several outputs (schema 3), or
    // one fitted on a single target column.
    if (classes->type() == Value::Type::Array && classes->at(0).isArray()) {
      if (m.schemaVersion < kMultiOutputSchemaVersion) {
        fail("'output.classes' lists classes per output, which needs schema_version " +
             std::to_string(kMultiOutputSchemaVersion) + " (the file has " + std::to_string(m.schemaVersion) + ")");
      }
      for (size_t k = 0; k < classes->size(); ++k) {
        const std::string path = "output.classes[" + std::to_string(k) + "]";
        if (!classes->at(k).isArray() || classes->at(k).size() == 0) {
          fail("'" + path + "' must list the output's classes");
        }
        m.outputClasses.push_back(readLabels(classes->at(k), path, m.schemaVersion));
      }
      m.targets = m.outputClasses.size();
    } else {
      // One class (0.22): a classifier fitted on one, written as the
      // DummyClassifier it amounts to.
      m.classes = readLabels(*classes, "output.classes", m.schemaVersion);
    }
  } else if (classes) {
    fail("'output.classes' is only allowed when output.task is classification");
  }

  // "targets": the values predict gives per row (several for multi-output
  // regression); absent means 1.
  if (const Value* targets = output.find("targets")) {
    const double t = targets->isNumber() ? targets->number() : 0;
    if (!(t >= 1 && t <= (1 << 20) && t == std::floor(t))) {
      fail("'output.targets' must be a whole number from 1 to " + std::to_string(1 << 20));
    }
    m.targets = static_cast<size_t>(t);
    if (t != 1 && m.task != Task::Regression) {
      fail("'output.targets' can be more than 1 only when output.task is regression");
    }
  }
  if (const Value* names = output.find("names")) {
    if (m.targets < 2) fail("'output.names' is only allowed for a model with several outputs");
    if (!names->isArray() || names->size() != m.targets) {
      fail("'output.names' must name each of the " + std::to_string(m.targets) + " outputs");
    }
    m.outputNames = readLabels(*names, "output.names", m.schemaVersion);
  }
  const Value& methods = requireArray(output, "methods", "output.");
  if (methods.size() == 0) fail("'output.methods' must not be empty");
  for (size_t i = 0; i < methods.size(); ++i) {
    if (methods.type() != Value::Type::Array || !methods.at(i).isString()) {
      fail("'output.methods[" + std::to_string(i) + "]' must be a string");
    }
    const std::string& name = methods.at(i).string();
    if (!knownMethods().count(name)) unsupported("'output.methods' has unknown method '" + name + "'");
    m.methods.push_back(name);
  }
}

bool sameLabel(const Label& a, const Value& v) {
  if (a.isBool) return v.type() == Value::Type::Bool && v.number() == a.number;
  if (a.isNumber) return v.type() == Value::Type::Number && v.number() == a.number;
  return v.isString() && v.string() == a.text;
}

// A number, or null for NaN (the file is strict JSON, which has no NaN).
bool readNumber(const Value& v, double* out) {
  if (v.type() == Value::Type::Number) {
    *out = v.number();
    return true;
  }
  if (v.isNull()) {
    *out = std::nan("");
    return true;
  }
  return false;
}

// Appends the numbers of `v`, a number or nested arrays of numbers (sklearn's
// output for one row: a scalar, a row, or a matrix such as
// GradientBoosting.apply's stages x classes).
void flattenNumbers(const Model& m, const Value& v, const std::string& path, std::vector<double>& out) {
  double d = 0;
  if (readNumber(v, &d)) {
    out.push_back(d);
  } else if (v.isString()) {
    // A transform output column of category strings; one no step knows
    // reads as kUnknownString, as it does in an input row.
    out.push_back(m.strings.find(v.string()));
  } else if (v.type() == Value::Type::NumberArray) {
    for (size_t k = 0; k < v.size(); ++k) out.push_back(v.numberAt(k));
  } else if (v.type() == Value::Type::Array) {
    for (size_t k = 0; k < v.size(); ++k) flattenNumbers(m, v.at(k), path + "[" + std::to_string(k) + "]", out);
  } else {
    fail("'" + path + "' must be a number, null or an array of numbers");
  }
}

// One row of a sample output: `width` numbers in all.
void readSampleRow(const Model& m, const Value& entry, const std::string& path, size_t width,
                   std::vector<double>& out) {
  const size_t before = out.size();
  flattenNumbers(m, entry, path, out);
  if (out.size() - before != width) {
    fail("'" + path + "' must hold " + std::to_string(width) + " values (got " + std::to_string(out.size() - before) +
         ")");
  }
}

void readSample(const Value& root, Model& m) {
  const Value* sample = root.find("sample");
  if (!sample || sample->isNull()) return;
  if (!sample->isObject()) fail("'sample' must be an object");
  const Value& inputs = requireArray(*sample, "inputs", "sample.");
  const Value& outputs = requireObject(*sample, "outputs", "sample.");
  const size_t rows = inputs.size();
  Sample& s = m.sample;
  s.rows = rows;
  s.inputs.reserve(rows * m.numFeatures());
  for (size_t r = 0; r < rows; ++r) {
    const std::string path = "sample.inputs[" + std::to_string(r) + "]";
    if (!elementIsObject(inputs, r)) fail("'" + path + "' must be an object");
    const Value& row = inputs.at(r);
    for (const auto& f : m.features) {
      const Value* v = row.find(f.name);
      if (!v && f.optional) {
        s.inputs.push_back(absentValue(f));
        continue;
      }
      if (!v) fail("'" + path + "' has no '" + f.name + "'");
      if (v->isNull()) {
        s.inputs.push_back(std::nan(""));
      } else if (f.type == FeatureType::Number && v->type() == Value::Type::Number) {
        s.inputs.push_back(v->number());
      } else if (f.type == FeatureType::Category && v->isString()) {
        // A string no step knows gets an id of its own, as in a call's rows
        // (steps only compare ids), so a step that reads a category's text
        // (CatBoost hashes it) can.
        s.inputs.push_back(m.strings.intern(v->string()));
      } else if (f.type == FeatureType::Text && v->isString()) {
        // The sample's text joins the table, so selfTest can read it back.
        s.inputs.push_back(m.strings.intern(v->string()));
      } else if (f.type == FeatureType::Hashed && (v->isObject() || v->isArray())) {
        // As JSON, as the app's values reach the step.
        s.inputs.push_back(m.strings.intern(hashedJson(*v, path + "." + f.name)));
      } else if (f.type == FeatureType::Hashed) {
        fail("'" + path + "." + f.name + "' must be an object or an array (the features FeatureHasher hashes)");
      } else {
        fail("'" + path + "." + f.name + "' must be " + (f.type == FeatureType::Number ? "a number" : "a string") +
             " or null");
      }
    }
  }

  for (const auto& kv : outputs.members()) {
    const std::string& name = kv.first;
    const Value& values = kv.second;
    if (!knownMethods().count(name)) unsupported("'sample.outputs' has unknown method '" + name + "'");
    bool declared = false;
    for (const auto& d : m.methods) declared = declared || d == name;
    if (!declared) fail("'sample.outputs." + name + "' is not one of 'output.methods'");
    if (!values.isArray() || values.size() != rows) {
      fail("'sample.outputs." + name + "' must have one entry per sample input");
    }
    SampleOutput out;
    methodFromName(name, &out.method);  // checkMethods() already accepted it
    out.width = outputWidth(m, out.method);
    out.values.reserve(rows * out.width);
    for (size_t r = 0; r < rows; ++r) {
      const std::string path = "sample.outputs." + name + "[" + std::to_string(r) + "]";
      if (out.method == Method::Predict && !m.outputClasses.empty()) {
        // A label per output, each one of that output's classes.
        const Value& entry = values.type() == Value::Type::Array ? values.at(r) : values;
        if (!entry.isArray() || entry.size() != m.outputClasses.size()) {
          fail("'" + path + "' must hold a label for each of the " + std::to_string(m.outputClasses.size()) +
               " outputs");
        }
        for (size_t k = 0; k < m.outputClasses.size(); ++k) {
          const auto& labels = m.outputClasses[k];
          double index = -1;
          for (size_t c = 0; c < labels.size() && index < 0; ++c) {
            const bool match = entry.type() == Value::Type::NumberArray
                                   ? labels[c].isNumber && labels[c].number == entry.numberAt(k)
                                   : sameLabel(labels[c], entry.at(k));
            if (match) index = static_cast<double>(c);
          }
          if (index < 0)
            fail("'" + path + "[" + std::to_string(k) + "]' is not one of 'output.classes[" + std::to_string(k) + "]'");
          out.values.push_back(index);
        }
      } else if (out.method == Method::Predict && m.task == Task::Classification) {
        const Value* entry = values.type() == Value::Type::Array ? &values.at(r) : nullptr;
        double index = -1;
        for (size_t c = 0; c < m.classes.size(); ++c) {
          const bool match = entry ? sameLabel(m.classes[c], *entry)
                                   : (m.classes[c].isNumber && m.classes[c].number == values.numberAt(r));
          if (match) {
            index = static_cast<double>(c);
            break;
          }
        }
        if (index < 0) fail("'" + path + "' is not one of 'output.classes'");
        out.values.push_back(index);
      } else if (out.method == Method::Predict && m.task == Task::Clustering) {
        // A cluster number, which selfTest compares as an index.
        const Value* entry = values.type() == Value::Type::Array ? &values.at(r) : nullptr;
        double v = 0;
        if (entry ? !entry->isNumber() : false) fail("'" + path + "' must be a cluster number");
        v = entry ? entry->number() : values.numberAt(r);
        const size_t count = m.estimator->numClusters();
        const auto clusters = static_cast<double>(count);
        if (!(v >= 0 && v < clusters && v == std::floor(v))) {
          fail("'" + path + "' must be a cluster number from 0 to " + std::to_string(count - 1));
        }
        out.values.push_back(v);
      } else if (values.type() == Value::Type::NumberArray) {
        if (out.width != 1) fail("'" + path + "' must hold " + std::to_string(out.width) + " values (got 1)");
        out.values.push_back(values.numberAt(r));
      } else {
        readSampleRow(m, values.at(r), path, out.width, out.values);
      }
    }
    s.outputs.push_back(std::move(out));
  }
  m.hasSample = true;
}

}  // namespace

const char* taskName(Task t) {
  switch (t) {
    case Task::Classification:
      return "classification";
    case Task::Regression:
      return "regression";
    case Task::AnomalyDetection:
      return "anomaly_detection";
    case Task::Transform:
      return "transform";
    case Task::Clustering:
      return "clustering";
    case Task::Neighbors:
      return "neighbors";
    case Task::Density:
      return "density";
    case Task::Covariance:
      return "covariance";
  }
  return "unknown";
}

const char* featureTypeName(FeatureType t) {
  switch (t) {
    case FeatureType::Number:
      return "number";
    case FeatureType::Category:
      return "category";
    case FeatureType::Text:
      return "text";
    case FeatureType::Hashed:
      return "hashed";
  }
  return "number";
}

std::string hashedNumber(double v) {
  if (std::isnan(v)) return "null";
  if (std::isinf(v)) return v > 0 ? "1e999" : "-1e999";
  char buf[32];
  std::snprintf(buf, sizeof buf, "%.17g", v);
  return buf;
}

std::string hashedString(const std::string& s) {
  std::string out = "\"";
  for (unsigned char c : s) {
    if (c == '"' || c == '\\') {
      out += '\\';
      out += static_cast<char>(c);
    } else if (c < 0x20) {
      char buf[8];
      std::snprintf(buf, sizeof buf, "\\u%04x", c);
      out += buf;
    } else {
      out += static_cast<char>(c);  // UTF-8 as it is
    }
  }
  return out + "\"";
}

namespace {

void writeHashed(const Value& v, std::string& out, int depth, const std::string& path) {
  if (depth > kMaxHashedDepth) fail("'" + path + "' is nested too deeply");
  switch (v.type()) {
    case Value::Type::Null:
      out += "null";
      return;
    case Value::Type::Bool:
      out += v.number() != 0 ? "true" : "false";
      return;
    case Value::Type::Number:
      out += hashedNumber(v.number());
      return;
    case Value::Type::String:
      out += hashedString(v.string());
      return;
    case Value::Type::NumberArray:
    case Value::Type::Array:
      out += '[';
      for (size_t i = 0; i < v.size(); ++i) {
        if (i) out += ',';
        if (v.type() == Value::Type::NumberArray) {
          out += hashedNumber(v.numberAt(i));
        } else {
          writeHashed(v.at(i), out, depth + 1, path);
        }
      }
      out += ']';
      return;
    case Value::Type::Object:
      out += '{';
      for (size_t i = 0; i < v.members().size(); ++i) {
        if (i) out += ',';
        out += hashedString(v.members()[i].first);
        out += ':';
        writeHashed(v.members()[i].second, out, depth + 1, path);
      }
      out += '}';
      return;
  }
}

}  // namespace

std::string hashedJson(const Value& v, const std::string& path) {
  std::string out;
  writeHashed(v, out, 0, path);
  return out;
}

double RowStrings::id(const std::string& s) {
  const double known = known_.find(s);
  if (known != kUnknownString) return known;
  auto it = index_.find(s);
  if (it == index_.end()) {
    it = index_.emplace(s, extra_.size()).first;
    extra_.push_back(s);
  }
  return static_cast<double>(known_.size() + it->second);
}

const std::string* RowStrings::text(double id) const {
  if (!(id >= 0)) return nullptr;
  const auto i = static_cast<size_t>(id);
  if (i < known_.size()) return &known_.text(id);
  if (i - known_.size() < extra_.size()) return &extra_[i - known_.size()];
  return nullptr;
}

ColumnKind columnKind(FeatureType t) {
  switch (t) {
    case FeatureType::Category:
      return ColumnKind::String;
    case FeatureType::Text:
      return ColumnKind::Text;
    case FeatureType::Hashed:
      return ColumnKind::Hashed;
    case FeatureType::Number:
      break;
  }
  return ColumnKind::Number;
}

bool Model::hasCategories() const {
  for (const auto& f : features) {
    if (f.type != FeatureType::Number) return true;
  }
  return false;
}

std::unique_ptr<Transformer> makeTransformer(const std::string& type, const StepInput& in) {
  const StepKind* kind = findStepKind(type);
  if (!kind)
    unsupported(in.label + " is not supported by this version of react-native-learnkit; see docs/supported-models.md");
  if (!kind->transformer) fail(in.label + " is not a transformer");
  auto t = kind->transformer(in);
  checkKinds(*t);
  return t;
}

std::unique_ptr<Estimator> readNestedPipeline(const Value& json, const std::string& path, const std::string& label,
                                              const StepInput& in, Task task, const std::string& owner,
                                              size_t outputs) {
  Chain chain = readChain(json, path, label + ": ", in.names, in.kinds, in.strings, in.numClasses, task,
                          owner + " needs " + taskName(task), in.outputClasses);
  if (!chain.estimator) fail(label + " has no final estimator");
  // Every wrapper of regressors holds `outputs` values a member: a member
  // that predicts more would write past them.
  if (task == Task::Regression &&
      (!chain.estimator->supports(Method::Predict) || chain.estimator->width(Method::Predict) != outputs)) {
    fail(label + (outputs == 1 ? std::string(" must predict one value per row")
                               : " must predict " + std::to_string(outputs) + " values per row ('targets')"));
  }
  StepInput self{json, path, label, in.names, in.kinds, in.strings, in.numClasses, in.outputClasses};
  return makePipelineEstimator(self, std::move(chain.transformers), std::move(chain.estimator));
}

const std::unordered_set<std::string>& knownMethods() {
  static const std::unordered_set<std::string> methods = {"predict",    "predict_proba", "decision_function",
                                                          "transform",  "score_samples", "apply",
                                                          "kneighbors", "mahalanobis"};
  return methods;
}

bool isEstimatorStep(const std::string& type) {
  const StepKind* kind = findStepKind(type);
  return kind && kind->role != Role::Transformer;
}

const std::vector<std::string>& supportedSteps() {
  static const std::vector<std::string> steps = [] {
    std::vector<std::string> names;
    for (const auto& k : stepKinds()) names.push_back(k.type);
    return names;
  }();
  return steps;
}

namespace {

size_t bomLength(const char* data, size_t size) {
  const auto* bytes = reinterpret_cast<const unsigned char*>(data);
  return size >= 3 && bytes[0] == 0xEF && bytes[1] == 0xBB && bytes[2] == 0xBF ? 3 : 0;
}

}  // namespace

LibraryFormat libraryFormat(const char* data, size_t size) {
  // UBJSON: an object whose first key's length marker follows '{' (in JSON
  // only whitespace, '"' or '}' can).
  if (size > 1 && data[0] == '{' && data[1] != 0 && std::strchr("iUIlL$#N", data[1])) {
    return LibraryFormat::XGBoostUbjson;
  }
  const size_t start = bomLength(data, size);
  if (size - start > 4 && std::memcmp(data + start, "tree", 4) == 0 &&
      (data[start + 4] == '\n' || data[start + 4] == '\r')) {
    return LibraryFormat::LightGBMText;
  }
  return LibraryFormat::None;
}

namespace {

// The file as a learnkit document. XGBoost's and LightGBM's own model files
// (XGBoost's JSON or UBJSON, LightGBM's text) become one: forest's formats.
Value parseModelDocument(const char* data, size_t size) {
  switch (libraryFormat(data, size)) {
    case LibraryFormat::XGBoostUbjson:
      try {
        return xgboostDocument(parseUbjson(reinterpret_cast<const unsigned char*>(data), size));
      } catch (const std::exception& e) {
        rethrowWith("XGBoost UBJSON model: ", e);
      }
    case LibraryFormat::LightGBMText: {
      const size_t start = bomLength(data, size);
      try {
        return lightgbmDocument(std::string(data + start, size - start));
      } catch (const std::exception& e) {
        rethrowWith("LightGBM model: ", e);
      }
    }
    case LibraryFormat::None:
      break;
  }
  Value root = parseJson(data, size);
  if (root.isObject() && !root.find("format") && root.find("learner")) {
    try {
      return xgboostDocument(std::move(root));
    } catch (const std::exception& e) {
      rethrowWith("XGBoost model: ", e);
    }
  }
  if (root.isObject() && !root.find("format") && root.find("features_info") &&
      (root.find("oblivious_trees") || root.find("trees"))) {
    try {
      return catboostDocument(std::move(root));
    } catch (const std::exception& e) {
      rethrowWith("CatBoost model: ", e);
    }
  }
  return root;
}

}  // namespace

bool hasDecisionPath(const std::string& finalType) {
  const StepKind* kind = findStepKind(finalType);
  return kind && (kind->estimator == makeForestClassifier || kind->estimator == makeForestRegressor);
}

bool hasJointLogProba(const std::string& finalType) {
  return finalType == "GaussianNB" || finalType == "MultinomialNB" || finalType == "BernoulliNB" ||
         finalType == "ComplementNB" || finalType == "CategoricalNB";
}

bool hasKNeighbors(const std::string& finalType) {
  const StepKind* kind = findStepKind(finalType);
  return kind && (kind->estimator == makeKNeighborsClassifier || kind->estimator == makeKNeighborsRegressor ||
                  kind->estimator == makeLocalOutlierFactor);
}

bool hasRadiusNeighbors(const std::string& finalType) {
  const StepKind* kind = findStepKind(finalType);
  return kind && (kind->estimator == makeRadiusNeighborsClassifier || kind->estimator == makeRadiusNeighborsRegressor ||
                  kind->estimator == makeNearestNeighbors);
}

std::vector<Method> stagedMethods(const std::string& finalType) {
  const StepKind* kind = findStepKind(finalType);
  if (!kind) return {};
  if (kind->estimator == makeGradientBoostingClassifier || kind->estimator == makeHistGradientBoostingClassifier ||
      kind->estimator == makeAdaBoostClassifier) {
    return {Method::StagedPredict, Method::StagedPredictProba, Method::StagedDecisionFunction};
  }
  if (kind->estimator == makeGradientBoostingRegressor || kind->estimator == makeHistGradientBoostingRegressor ||
      kind->estimator == makeAdaBoostRegressor) {
    return {Method::StagedPredict};
  }
  return {};
}

Model::LogProba logProbaFor(const std::string& finalType) {
  static const std::unordered_set<std::string> logOfProba = {"LogisticRegression",
                                                             "LogisticRegressionCV",
                                                             "DummyClassifier",
                                                             "AdaBoostClassifier",
                                                             "SGDClassifier",
                                                             "DecisionTreeClassifier",
                                                             "ExtraTreeClassifier",
                                                             "RandomForestClassifier",
                                                             "ExtraTreesClassifier",
                                                             "GradientBoostingClassifier",
                                                             "MLPClassifier",
                                                             "SVC",
                                                             "NuSVC",
                                                             "ClassifierChain"};
  // Own: the step computes it (naive Bayes; a threshold classifier passes on
  // its estimator's).
  static const std::unordered_set<std::string> own = {"GaussianNB",
                                                      "MultinomialNB",
                                                      "BernoulliNB",
                                                      "ComplementNB",
                                                      "CategoricalNB",
                                                      "NearestCentroid",
                                                      "LinearDiscriminantAnalysis",
                                                      "QuadraticDiscriminantAnalysis",
                                                      "FixedThresholdClassifier",
                                                      "BaggingClassifier",
                                                      "TunedThresholdClassifierCV",
                                                      "CatBoostClassifier"};
  if (logOfProba.count(finalType)) return Model::LogProba::LogOfProba;
  if (own.count(finalType)) return Model::LogProba::Own;
  return Model::LogProba::None;
}

std::shared_ptr<Model> loadModel(const char* data, size_t size, const std::string& expectedSha256) {
  checkSha256(data, size, expectedSha256);
  if (size == 0) fail("model file is empty");
  // A binary file (.lkb): a learnkit document as its header, its raw arrays
  // in the buffer after it.
  BinaryFile binary;
  const bool isBinary = readBinaryFile(data, size, &binary);
  Value root = isBinary ? parseJson(binary.header, binary.headerSize) : parseModelDocument(data, size);
  if (!root.isObject())
    fail(isBinary ? "binary model file's header must be a JSON object" : "model file must be a JSON object");
  auto m = std::make_shared<Model>();
  m->sourceBytes = size;
  readHeader(root, *m);
  if (isBinary || m->schemaVersion >= kPackedSchemaVersion) {
    for (auto& [key, value] : root.mutableObject()) {
      if (key == "steps") unpackArrays(value, "steps", isBinary ? &binary : nullptr);
    }
  }
  readInput(root, *m);
  readOutput(root, *m);
  readSteps(root, *m);
  m->float32 = fittedOnFloat32(root["steps"]);
  checkMethods(*m);
  deriveMethods(*m);
  readSample(root, *m);
  return m;
}

namespace {

int hexDigit(char c) {
  if (c >= '0' && c <= '9') return c - '0';
  if (c >= 'a' && c <= 'f') return c - 'a' + 10;
  if (c >= 'A' && c <= 'F') return c - 'A' + 10;
  return -1;
}

// The scheme of a URI ("content" in "content://..."), or "" for a path.
std::string schemeOf(const std::string& s) {
  size_t i = 0;
  while (i < s.size() &&
         (std::isalnum(static_cast<unsigned char>(s[i])) || s[i] == '+' || s[i] == '-' || s[i] == '.')) {
    ++i;
  }
  if (i == 0 || i >= s.size() || s[i] != ':' || !std::isalpha(static_cast<unsigned char>(s[0]))) return "";
  return s.substr(0, i);
}

}  // namespace

std::string modelFilePath(const std::string& pathOrUri) {
  if (pathOrUri.empty()) throw ArgumentError("model file path is empty");
  const std::string scheme = schemeOf(pathOrUri);
  if (scheme.empty()) return pathOrUri;
  std::string lower = scheme;
  for (char& c : lower) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  if (lower != "file") {
    throw ArgumentError(
        "'" + pathOrUri + "' is a " + scheme +
        ": URI, not a file path; copy or download it to a file first (for example into the app's cache directory) "
        "and pass that file's path");
  }
  std::string rest = pathOrUri.substr(scheme.size() + 1);
  if (rest.compare(0, 2, "//") == 0) {
    rest.erase(0, 2);
    if (rest.compare(0, 9, "localhost") == 0) rest.erase(0, 9);  // file://localhost/path
  }
  if (rest.empty() || rest[0] != '/')
    throw ArgumentError("'" + pathOrUri + "' is not a file URI with an absolute path");
  std::string path;
  for (size_t i = 0; i < rest.size(); ++i) {
    if (rest[i] != '%') {
      path += rest[i];
      continue;
    }
    const int hi = i + 2 < rest.size() ? hexDigit(rest[i + 1]) : -1;
    const int lo = hi >= 0 ? hexDigit(rest[i + 2]) : -1;
    if (lo < 0) throw ArgumentError("'" + pathOrUri + "' has an invalid percent escape");
    if (hi == 0 && lo == 0) throw ArgumentError("'" + pathOrUri + "' contains %00");
    path += static_cast<char>(hi * 16 + lo);
    i += 2;
  }
  return path;
}

std::string readModelFile(const std::string& pathOrUri, std::string* resolvedPath) {
  const std::string path = modelFilePath(pathOrUri);
  if (resolvedPath) *resolvedPath = path;
  std::FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) throw FileError("cannot open model file '" + path + "': " + std::strerror(errno));
  std::string text;
  char buffer[1 << 16];
  size_t n = 0;
  while ((n = std::fread(buffer, 1, sizeof buffer, f)) > 0) text.append(buffer, n);
  const bool readError = std::ferror(f) != 0;
  const int err = errno;
  std::fclose(f);
  if (readError) throw FileError("cannot read model file '" + path + "': " + std::strerror(err));
  return text;
}

void keepIterations(Model& m, double begin, double end) {
  const size_t rounds = m.estimator ? m.estimator->iterations() : 0;
  if (rounds == 0) {
    throw ArgumentError(
        "iterationRange is for a model whose final step is XGBoost, LightGBM or CatBoost (this one ends in " +
        (m.steps.empty() ? std::string("no estimator") : m.steps.back().type) + ")");
  }
  const bool whole = begin == std::floor(begin) && end == std::floor(end);
  if (!whole || !(begin >= 0) || !(end > begin) || !(end <= static_cast<double>(rounds))) {
    throw ArgumentError("iterationRange [" + formatDouble(begin) + ", " + formatDouble(end) +
                        "] must be whole numbers [begin, end] with 0 <= begin < end <= " + std::to_string(rounds) +
                        " (the model's boosting rounds)");
  }
  m.estimator->keepIterations(static_cast<size_t>(begin), static_cast<size_t>(end));
  m.hasSample = false;
  m.sample = Sample();
}

std::shared_ptr<Model> loadModelFile(const std::string& pathOrUri, const std::string& expectedSha256) {
  std::string path;
  const std::string text = readModelFile(pathOrUri, &path);
  try {
    return loadModel(text.data(), text.size(), expectedSha256);
  } catch (const std::exception& e) {
    rethrowWith("model file '" + path + "': ", e);
  }
}

}  // namespace learnkit

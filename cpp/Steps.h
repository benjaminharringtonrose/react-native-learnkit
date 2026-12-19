// Fitted pipeline steps: the transformers and final estimators the runtime
// runs, built from the "steps" entries of a .lk.json file.
//
// Every step works on one row at a time, so a row's result never depends on
// the batch it arrives in: single-row, batch, typed-array, object-row and
// async calls give bit-identical results. The arithmetic follows
// scikit-learn's own, operation by operation (docs/model-format.md lists each
// step's parameters and formula).
//
// Core file: C++17.
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace learnkit {

class Value;

// The scikit-learn methods the runtime computes.
// PredictLogProba, InverseTransform and DecisionPath are never in a file's
// output.methods: the runtime offers them wherever scikit-learn has them
// (Model::logProba, Model::inverse, the estimator's supports()).
// InverseTransform reads transform's output columns and writes the model's
// features. DecisionPath writes each tree's path from the root (node 0) in
// a slot of the tree's depth + 1 values, padded with -1.
// KNeighbors is in a file's output.methods only for NearestNeighbors; the
// runtime adds it for the other k-neighbours models. It writes the k
// distances, nearest first, then their k indices into the stored points.
// RadiusNeighbors (never in a file's output.methods) gives each row a
// different number of values: its width() is the most a row can take,
// 1 + 2 * the stored points, and a row is [count, its count distances
// nearest first, their count indices], the rest of the width zeros.
// isRagged() says which methods do this; runRagged() packs their rows.
// StagedPredict, StagedPredictProba and StagedDecisionFunction (never in a
// file's output.methods; gradient boosting) write predict's,
// predict_proba's or decision_function's values after each boosting stage,
// the stages one after another: width() is stages * the method's width.
// PredictJointLogProba (never in a file's output.methods; naive Bayes) writes
// each class's joint log likelihood, log P(x, class), before normalizing.
// PredictStd and PredictCov (never in a file's output.methods; 0.19) are
// scikit-learn's predict(X, return_std=True) and return_cov=True: the
// standard deviation of each target's prediction, and the covariance of
// the predictions of every pair of the call's rows. PredictCov is the one
// method whose rows depend on each other: its width() is the targets of a
// pair, and a call of n rows gives n * n pairs, row-major (runPacked()).
// Mahalanobis (the covariance estimators; 0.19) is the squared Mahalanobis
// distance from the fitted location.
enum class Method {
  Predict,
  PredictProba,
  DecisionFunction,
  Transform,
  ScoreSamples,
  Apply,
  PredictLogProba,
  InverseTransform,
  DecisionPath,
  KNeighbors,
  RadiusNeighbors,
  StagedPredict,
  StagedPredictProba,
  StagedDecisionFunction,
  PredictJointLogProba,
  PredictStd,
  PredictCov,
  Mahalanobis,
  // Internal (no name a file or the app uses): what score() sums per row
  // (scoreKind()): k-means's squared distance to the nearest centre, a GLM's
  // linear predictor, a covariance estimator's x - location.
  ScoreTerm
};

// score's name in a model's methods (Model::methods). Not a Method: it
// reads a batch and targets, not a row (score() in Inference.h).
constexpr const char* kScoreMethod = "score";

// How scikit-learn's score(X, y) works for a model (0.20). Default: by the
// final step's role, Accuracy for a classifier and R2 for a regressor.
enum class ScoreKind {
  Default,
  None,              // scikit-learn has no score, or one the runtime doesn't repeat
  Accuracy,          // accuracy_score(y, predict(X)): every output right
  R2,                // r2_score(y, predict(X)), outputs averaged
  Deviance,          // a GLM's D^2: 1 - deviance / the null model's
  NegInertia,        // k-means: -(weighted sum of squared distances to the nearest centre)
  MeanScoreSamples,  // the mixtures: mean(score_samples(X))
  SumScoreSamples,   // KernelDensity: sum(score_samples(X))
  LogLikelihood      // covariance estimators: X's Gaussian log-likelihood under the fit
};

// The method a staged method gives after each stage (Predict for
// StagedPredict), or `m` itself.
inline Method stagedBase(Method m) {
  switch (m) {
    case Method::StagedPredict:
      return Method::Predict;
    case Method::StagedPredictProba:
      return Method::PredictProba;
    case Method::StagedDecisionFunction:
      return Method::DecisionFunction;
    default:
      return m;
  }
}
inline bool isStaged(Method m) {
  return stagedBase(m) != m;
}

// Whether `m`'s rows have a length of their own (RadiusNeighbors): a row
// starting with count c holds 1 + 2 c values.
inline bool isRagged(Method m) {
  return m == Method::RadiusNeighbors;
}
inline size_t raggedLength(const double* row) {
  return 1 + 2 * static_cast<size_t>(row[0]);
}

// Whether a call's output isn't rows of one width each: a ragged method's,
// or PredictCov's pairs. runPacked() computes these.
inline bool isPacked(Method m) {
  return isRagged(m) || m == Method::PredictCov;
}

// scikit-learn's name for `m`, e.g. "predict_proba".
const char* methodName(Method m);
// Reads a scikit-learn method name. Returns false for names the runtime
// doesn't compute.
bool methodFromName(const std::string& name, Method* out);

// What a column holds: numbers, category strings, text (a document a
// vectorizer reads), or hashed features (FeatureHasher's dict or list, as its
// JSON: hashedJson() in Model.h). String, text and hashed columns hold each
// value as its id in the model's StringTable, or in the call's strings (NaN
// for missing). A step that takes text (acceptsText()) passes hashed columns
// on too.
enum class ColumnKind : unsigned char { Number, String, Text, Hashed };

// The category strings a model knows: every string a step was fitted with
// gets an id, a whole number from 0. A string column holds these ids. An
// input string no step knows gets an id outside the table: kUnknownString in
// the file's sample, an id from size() up in a call's rows (RowStrings in
// Model.h). Steps only compare ids, so any id they don't know is unknown to
// them. The table is filled while the model loads and only read after that,
// so threads may share it.
constexpr double kUnknownString = -1;

class StringTable {
 public:
  double intern(const std::string& s);
  double find(const std::string& s) const;
  // The string with id `id` (`id` must come from intern()).
  const std::string& text(double id) const;
  size_t size() const { return strings_.size(); }

 private:
  std::unordered_map<std::string, size_t> ids_;
  std::vector<std::string> strings_;
};

// The strings of the call running on this thread: an input string the
// model doesn't know gets an id past its StringTable (RowStrings in
// Model.h). run() makes them current while it runs a call's rows, so a step
// that needs a value's text, not only its id (a vectorizer), can look it up.
class CallStrings {
 public:
  virtual ~CallStrings() = default;
  // The string `id` stands for, or nullptr.
  virtual const std::string* text(double id) const = 0;
};

// Makes `strings` the current call's strings on this thread while it lives.
class CallStringsScope {
 public:
  explicit CallStringsScope(const CallStrings* strings);
  ~CallStringsScope();
  CallStringsScope(const CallStringsScope&) = delete;
  CallStringsScope& operator=(const CallStringsScope&) = delete;

 private:
  const CallStrings* previous_;
};

// The text of string id `id`: from the current call's strings if there are
// any, else from `known` (the model's table, which holds its sample's text).
// nullptr if neither has it.
const std::string* textOf(const StringTable& known, double id);

// A row of mostly zeros, as scikit-learn's CSR rows hold them: the columns
// that are stored, in ascending order, and their values. Every other column
// is 0. A stored value may be 0 too (scipy keeps those), which matters where
// sklearn works on the stored values (binary, log).
struct SparseRow {
  size_t width = 0;
  std::vector<size_t> index;
  std::vector<double> value;
  void reset(size_t w) {
    width = w;
    index.clear();
    value.clear();
  }
  // Writes the row into `out` (width values).
  void toDense(double* out) const;
};

// A bad input value. The message names the column and the step but not the
// row: the runtime puts "row R: " in front.
class ValueError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

// A step's column names, which messages quote. A step can have very many
// columns (a HashingVectorizer has 2^20), so the names are kept as runs:
// names listed one by one, or numbered ones made on demand (prefix + i).
class ColumnNames {
 public:
  ColumnNames() = default;
  ColumnNames(const std::vector<std::string>& names) {  // NOLINT: implicit, as a list
    for (const auto& n : names) push_back(n);
  }
  // prefix + "0", prefix + "1", ... for `count` columns.
  static ColumnNames numbered(const std::string& prefix, size_t count) {
    ColumnNames c;
    c.appendNumbered(prefix, count);
    return c;
  }

  size_t size() const { return size_; }
  bool empty() const { return size_ == 0; }
  std::string operator[](size_t i) const;
  void push_back(std::string name);
  // Appends `other`'s names, each with `prefix` in front.
  void append(const ColumnNames& other, const std::string& prefix = "");
  void clear() {
    runs_.clear();
    size_ = 0;
  }
  // Every name. Only for a step with few columns: a model's outputs.
  std::vector<std::string> toVector() const;

 private:
  struct Run {
    size_t offset = 0;              // the first column of the run
    std::vector<std::string> list;  // its names, or
    std::string prefix;             // with `count`: prefix + 0 .. count - 1
    size_t count = 0;
    bool numbered = false;
    size_t size() const { return numbered ? count : list.size(); }
  };
  void appendNumbered(const std::string& prefix, size_t count);
  std::vector<Run> runs_;
  size_t size_ = 0;
};

// What a step's factory receives.
struct StepInput {
  const Value& json;                  // the step's entry in the file
  std::string path;                   // its location for messages about the file, e.g. "steps[1]."
  std::string label;                  // its name for messages about values, e.g. "step 1 (OneHotEncoder)"
  ColumnNames names;                  // the columns it receives
  std::vector<ColumnKind> kinds;      // what those columns hold
  StringTable& strings;               // the model's category strings
  size_t numClasses = 0;              // classifiers: the number of classes
  std::vector<size_t> outputClasses;  // a classifier with several outputs: each one's number of classes
  size_t width() const { return names.size(); }
};

// What transformers and estimators share: their input columns and the checks
// sklearn makes on input values.
class StepBase {
 public:
  explicit StepBase(const StepInput& in) : label_(in.label), names_(in.names), kinds_(in.kinds) {}
  virtual ~StepBase() = default;

  const std::string& label() const { return label_; }
  size_t inputWidth() const { return names_.size(); }
  const ColumnNames& inputNames() const { return names_; }
  const std::vector<ColumnKind>& inputKinds() const { return kinds_; }

  // Whether NaN (a missing value) may reach this step, as in scikit-learn.
  virtual bool acceptsMissing() const = 0;
  // Whether infinite values may reach this step (sklearn's
  // ensure_all_finite=False).
  virtual bool acceptsInfinite() const { return false; }
  // Whether sklearn casts the input to float32 first (the tree models): values
  // too large for a float32 count as infinite.
  virtual bool float32Input() const { return false; }
  // Whether the step takes category string columns (encoders, imputers).
  virtual bool acceptsStrings() const { return false; }
  // Whether the step takes text columns (the vectorizers).
  virtual bool acceptsText() const { return false; }

  // Throws ValueError for a value of row `x` the step doesn't take.
  void check(const double* x) const;
  // The same for a sparse row's stored values (its zeros are always fine).
  void checkSparse(const SparseRow& x) const;

 private:
  void checkValue(size_t j, double v) const;
  std::string label_;
  ColumnNames names_;
  std::vector<ColumnKind> kinds_;
};

// A fitted transformer: maps a row of inputWidth() values to outputWidth().
class Transformer : public StepBase {
 public:
  using StepBase::StepBase;
  size_t outputWidth() const { return outputNames_.size(); }
  bool acceptsMissing() const override { return true; }
  // `in` and `out` do not overlap. May throw ValueError.
  virtual void transform(const double* in, double* out) const = 0;
  // Whether the output is bit-identical to sklearn's. False where sklearn's
  // own order of operations depends on the machine (SIMD or BLAS sums): the
  // output then matches within the parity tolerance.
  virtual bool exact() const { return true; }
  // Whether scikit-learn's own rounding decides this row's output (as
  // Estimator::unsettled: KNNImputer's donors tied at the cut-off), so
  // selfTest() doesn't compare the row.
  virtual bool unsettled(const double* in) const {
    (void)in;
    return false;
  }
  // Whether unsettled() can ever say true (so selfTest() asks it).
  virtual bool mayBeUnsettled() const { return false; }
  // apply, for a step that has it (RandomTreesEmbedding: each tree's leaf),
  // as the last step of a model with no estimator: applyWidth() values a
  // row, 0 for a step without it. Called after check().
  virtual size_t applyWidth() const { return 0; }
  virtual void apply(const double* in, double* out) const {
    (void)in;
    (void)out;
  }
  // score_samples, likewise (0.22: PCA, FactorAnalysis, a GaussianScore):
  // one value a row, and the size of its terms for the parity tolerance.
  virtual bool hasScoreSamples() const { return false; }
  virtual double scoreSample(const double* in) const {
    (void)in;
    return 0;
  }
  virtual double scoreSampleMagnitude(const double* in) const {
    (void)in;
    return 1;
  }
  // For an inexact transform: the size of the terms summed for the outputs
  // of row `in` (as Estimator::magnitude), which scales the parity tolerance.
  // 1 for the rest.
  virtual double magnitude(const double* in) const {
    (void)in;
    return 1.0;
  }
  // Sparse rows. A step whose output is mostly zeros (a vectorizer) says so
  // with sparseOutput() and writes it with transformToSparse(). A step that
  // can read one (sparseInput(); such a step also writes one) does so in
  // transformSparse(). Both must give the bits that transform() gives on the
  // same row written out densely, unless scikit-learn's own arithmetic
  // differs for a sparse matrix (the scalers multiply by 1 / scale_). The runtime writes a sparse row out
  // densely before any other step.
  virtual bool sparseOutput() const { return false; }
  virtual void transformToSparse(const double* in, SparseRow& out) const;
  virtual bool sparseInput() const { return false; }
  virtual void transformSparse(const SparseRow& in, SparseRow& out) const;

  // inverse_transform, as scikit-learn's: maps outputWidth() values back to
  // inputWidth(), a category column's value as its id (in the model's
  // StringTable) or number. hasInverse() says whether the step has one with
  // its settings; inverseTransform() is called only then. May throw
  // ValueError (an index out of range). inverseExact() and
  // inverseMagnitude() are exact() and magnitude() for it.
  // inverseInput() is what scikit-learn's check_array lets in;
  // checkInverse() throws ValueError for a value it doesn't.
  enum class InverseInput { Finite, AllowNaN, Any };
  virtual bool hasInverse() const { return false; }
  virtual InverseInput inverseInput() const { return InverseInput::Finite; }
  void checkInverse(const double* in) const;
  virtual void inverseTransform(const double* in, double* out) const;
  virtual bool inverseExact() const { return true; }
  virtual double inverseMagnitude(const double* in) const {
    (void)in;
    return 1.0;
  }

  // The output columns: names (for messages) and kinds.
  const ColumnNames& outputNames() const { return outputNames_; }
  const std::vector<ColumnKind>& outputKinds() const { return outputKinds_; }

 protected:
  // For steps whose outputs are their inputs, column for column.
  void sameOutputs() {
    outputNames_ = inputNames();
    outputKinds_ = inputKinds();
  }
  ColumnNames outputNames_;
  std::vector<ColumnKind> outputKinds_;
};

// The final estimator of a pipeline.
class Estimator : public StepBase {
 public:
  using StepBase::StepBase;
  // A boosted model's rounds (XGBoost, LightGBM), or 0 for anything else.
  virtual size_t iterations() const { return 0; }
  // Keeps only rounds [begin, end), checked against iterations().
  virtual void keepIterations(size_t /*begin*/, size_t /*end*/) {}
  virtual bool isClassifier() const = 0;
  bool acceptsMissing() const override { return false; }
  virtual bool supports(Method m) const = 0;
  // Values per row that `m` writes.
  virtual size_t width(Method m) const = 0;
  // A clusterer's number of clusters, which bounds predict's: transform's
  // distances (k-means) or predict_proba's components (the mixtures).
  virtual size_t numClusters() const {
    return width(supports(Method::Transform) ? Method::Transform : Method::PredictProba);
  }
  // Computes `m` for one row. Predict on a classifier writes the index of the
  // class in classes_.
  virtual void compute(Method m, const double* x, double* out) const = 0;
  // Whether the estimator computes from a sparse row (computeSparse), with
  // the bits compute() gives on the row written out densely.
  virtual bool sparseInput() const { return false; }
  virtual void computeSparse(Method m, const SparseRow& x, double* out) const;
  // The size of the terms summed for row `x` (for a linear model,
  // max over outputs of |intercept| + sum |coef * x|). Parity tolerances scale
  // with it, since the summation order is all that differs from sklearn.
  virtual double magnitude(const double* x) const = 0;
  // The tolerance scale for transform's outputs (a clusterer's distances),
  // where it differs from magnitude().
  virtual double transformMagnitude(const double* x) const { return magnitude(x); }
  // A clusterer's transform: the names of its output columns.
  virtual std::vector<std::string> transformNames() const { return {}; }
  // Classifiers: the scores whose largest entry predict picks (one score for
  // a binary decision compared with 0), for telling a near-tie from a wrong
  // label. Returns false when there are none.
  virtual bool predictScores(const double* x, std::vector<double>& out) const;
  // Whether scikit-learn's own arithmetic can't settle the outputs for row x
  // within the tolerance, so selfTest() doesn't compare them: neighbours
  // tied at the cut-off (Neighbors.cpp). Most estimators are always settled.
  virtual bool unsettled(const double*) const { return false; }
  // Before selfTest() compares row x's output of `m` with scikit-learn's:
  // makes `actual` agree with `expected` where the two differ only as
  // scikit-learn's own arithmetic allows (a neighbour's distance through
  // BLAS, neighbours tied at a distance listed in another order).
  virtual void alignOutput(Method, const double* /*x*/, const double* /*expected*/, double* /*actual*/) const {}
  // The tolerance scale for method `m`'s outputs on row x: transformMagnitude()
  // for Transform and magnitude() for the rest, unless a method's outputs
  // have a scale of their own (PredictStd).
  virtual double scaleFor(Method m, const double* x) const {
    return m == Method::Transform ? transformMagnitude(x) : magnitude(x);
  }
  // PredictCov (an estimator that supports it): covarianceTerms() values
  // computed from each row alone (a Gaussian process's L^-1 k(x, X_train)),
  // then covariance() for a pair of rows from their inputs and terms
  // (`same`: the pair is a row with itself, where scikit-learn's WhiteKernel
  // adds its noise), width(PredictCov) values; covarianceScale() its
  // tolerance scale.
  // score() (0.20): which score scikit-learn's has (scoreKind()); a GLM's
  // half-deviance (Deviance: its power and whether its link is log); a
  // covariance estimator's log-likelihood of a test covariance (p * p,
  // row-major; LogLikelihood). scoresEveryLabel(): a classifier with
  // several outputs whose score takes any labels (MultiOutputClassifier's
  // own score), not only 0/1 columns as accuracy_score.
  virtual ScoreKind scoreKind() const { return ScoreKind::Default; }
  virtual bool scoresEveryLabel() const { return false; }
  virtual bool glmFamily(double* /*power*/, bool* /*logLink*/) const { return false; }
  virtual double logLikelihood(const std::vector<double>& /*testCov*/) const { return 0; }
  virtual size_t covarianceTerms() const { return 0; }
  virtual void covarianceRow(const double* /*x*/, double* /*terms*/) const {}
  virtual void covariance(const double* /*xi*/, const double* /*ti*/, const double* /*xj*/, const double* /*tj*/,
                          bool /*same*/, double* /*out*/) const {}
  virtual double covarianceScale(const double* /*xi*/, const double* /*ti*/, const double* /*xj*/,
                                 const double* /*tj*/) const {
    return 1;
  }
};

// The smallest magnitude that rounds to infinity as a float32 (FLT_MAX plus
// half an ulp; the tie rounds to even, which is infinity).
constexpr double kFloat32Overflow = 0x1.ffffffp127;

// The double nearest the float32 that numpy's astype(np.float32) gives
// (infinite past float32's range). Inline: tree models call it for every
// value of every row.
inline double toFloat32(double v) {
  if (std::isnan(v)) return v;
  if (std::fabs(v) >= kFloat32Overflow) return v > 0 ? INFINITY : -INFINITY;
  return static_cast<double>(static_cast<float>(v));
}

// Factories, one per step kind. Each reads the step's parameters from
// `in.json`, checks them against the columns it receives, and throws
// std::runtime_error naming the field at fault. The registry that maps
// sklearn class names to them is in Model.cpp.
using TransformerFactory = std::unique_ptr<Transformer> (*)(const StepInput&);
using EstimatorFactory = std::unique_ptr<Estimator> (*)(const StepInput&);

// Builds the registered transformer `type` (Model.cpp), for steps that hold
// others (ColumnTransformer). Refuses estimators and string columns the step
// can't take.
std::unique_ptr<Transformer> makeTransformer(const std::string& type, const StepInput& in);

std::unique_ptr<Transformer> makeStandardScaler(const StepInput& in);
std::unique_ptr<Transformer> makeMinMaxScaler(const StepInput& in);
std::unique_ptr<Transformer> makeMaxAbsScaler(const StepInput& in);
std::unique_ptr<Transformer> makeRobustScaler(const StepInput& in);
std::unique_ptr<Transformer> makeSimpleImputer(const StepInput& in);
std::unique_ptr<Transformer> makeMissingIndicator(const StepInput& in);
std::unique_ptr<Transformer> makeKNNImputer(const StepInput& in);
std::unique_ptr<Transformer> makeIterativeImputer(const StepInput& in);

// Encoders.cpp
std::unique_ptr<Transformer> makeOneHotEncoder(const StepInput& in);
std::unique_ptr<Transformer> makeDictVectorizer(const StepInput& in);
std::unique_ptr<Transformer> makeOrdinalEncoder(const StepInput& in);
std::unique_ptr<Transformer> makeTargetEncoder(const StepInput& in);
std::unique_ptr<Transformer> makeColumnTransformer(const StepInput& in);
std::unique_ptr<Transformer> makeFeatureUnion(const StepInput& in);

// Vectorizers.cpp
std::unique_ptr<Transformer> makeCountVectorizer(const StepInput& in);
std::unique_ptr<Transformer> makeTfidfVectorizer(const StepInput& in);
std::unique_ptr<Transformer> makeHashingVectorizer(const StepInput& in);
std::unique_ptr<Transformer> makeFeatureHasher(const StepInput& in);
// sklearn.utils.murmurhash3_32(key, seed): HashingVectorizer's hash.
int32_t murmurhash3_32(const std::string& key, uint32_t seed);
std::unique_ptr<Transformer> makeTfidfTransformer(const StepInput& in);

// Preprocessing.cpp
std::unique_ptr<Transformer> makeBinarizer(const StepInput& in);
std::unique_ptr<Transformer> makeNormalizer(const StepInput& in);
std::unique_ptr<Transformer> makeKBinsDiscretizer(const StepInput& in);
std::unique_ptr<Transformer> makePolynomialFeatures(const StepInput& in);
std::unique_ptr<Transformer> makePowerTransformer(const StepInput& in);
std::unique_ptr<Transformer> makeQuantileTransformer(const StepInput& in);
std::unique_ptr<Transformer> makeSplineTransformer(const StepInput& in);
// FunctionTransformer with an element-wise numpy function (or none) each way.
std::unique_ptr<Transformer> makeFunctionTransformer(const StepInput& in);

// Decomposition.cpp: PCA and IncrementalPCA, TruncatedSVD.
std::unique_ptr<Transformer> makePCA(const StepInput& in);

// A Gaussian's log-likelihood, PCA's and FactorAnalysis's score_samples
// (0.22), from a step's optional "score_samples" field: {"mean", "precision"
// (rows), "log_det"}, all from scikit-learn (get_precision(), fast_logdet()).
// -0.5 * sum(xr * (xr @ precision)) - 0.5 * (n log(2 pi) - log_det), xr = x - mean.
class GaussianScore {
 public:
  // Absent or null: no score_samples.
  GaussianScore(const Value& step, const std::string& path, size_t width);
  bool present() const { return !mean_.empty(); }
  double score(const double* x) const;
  double magnitude(const double* x) const;

 private:
  std::vector<double> mean_;
  std::vector<double> precision_;  // width x width, row-major
  double logDet_ = 0;
};
std::unique_ptr<Transformer> makeTruncatedSVD(const StepInput& in);

// Projections.cpp: FastICA, FactorAnalysis, the random projections,
// NeighborhoodComponentsAnalysis, PLSSVD (makeProjection); the PLS
// regressors; LinearDiscriminantAnalysis, and its transform run as a
// transformer before the final step (makeProjectionOfEstimator).
std::unique_ptr<Transformer> makeProjection(const StepInput& in);
std::unique_ptr<Transformer> makeProjectionOfEstimator(const StepInput& in);
std::unique_ptr<Estimator> makePlsRegressor(const StepInput& in);
std::unique_ptr<Estimator> makeLinearDiscriminantAnalysis(const StepInput& in);
// KernelPCA, Nystroem; RBFSampler, SkewedChi2Sampler (makeSampler);
// AdditiveChi2Sampler; PolynomialCountSketch; FeatureAgglomeration.
// BernoulliRBM is a projection.
std::unique_ptr<Transformer> makeKernelTransformer(const StepInput& in);
std::unique_ptr<Transformer> makeSampler(const StepInput& in);
std::unique_ptr<Transformer> makeAdditiveChi2Sampler(const StepInput& in);
std::unique_ptr<Transformer> makePolynomialCountSketch(const StepInput& in);
std::unique_ptr<Transformer> makeFeatureAgglomeration(const StepInput& in);
// VarianceThreshold, SelectKBest, SelectFromModel, RFE and the other
// fitted selectors: the columns they keep.
std::unique_ptr<Transformer> makeFeatureSelector(const StepInput& in);

// Linear regressors: LinearRegression, Ridge, Lasso, their CV forms and the
// rest of sklearn.linear_model's regressors, LinearSVR, and the GLMs (a log
// link).
std::unique_ptr<Estimator> makeLinearRegressor(const StepInput& in);
// Linear classifiers: LogisticRegression, SGDClassifier, LinearSVC,
// RidgeClassifier, Perceptron and their CV forms.
std::unique_ptr<Estimator> makeLinearClassifier(const StepInput& in);
// SGDOneClassSVM: anomaly detection.
std::unique_ptr<Estimator> makeLinearOneClass(const StepInput& in);
// DummyClassifier and DummyRegressor (the strategies that don't draw at
// random).
std::unique_ptr<Estimator> makeDummyClassifier(const StepInput& in);
std::unique_ptr<Estimator> makeDummyRegressor(const StepInput& in);

// Trees (Trees.cpp).
// DecisionTree*, RandomForest*, ExtraTrees*: the average of the trees.
std::unique_ptr<Estimator> makeForestClassifier(const StepInput& in);
std::unique_ptr<Estimator> makeForestRegressor(const StepInput& in);
// GradientBoosting*: init + learning_rate * the sum of the stages.
std::unique_ptr<Estimator> makeGradientBoostingClassifier(const StepInput& in);
std::unique_ptr<Estimator> makeGradientBoostingRegressor(const StepInput& in);
// HistGradientBoosting*: baseline + the sum of the iterations.
std::unique_ptr<Estimator> makeHistGradientBoostingClassifier(const StepInput& in);
std::unique_ptr<Estimator> makeHistGradientBoostingRegressor(const StepInput& in);
// Boosters.cpp: XGBoost and LightGBM, from the library's own model. XGBRanker
// and LGBMRanker (0.22) run as their regressors (predict is the ranking
// objective's raw score), without score: theirs is a ranking metric over
// query groups.
std::unique_ptr<Estimator> makeXGBClassifier(const StepInput& in);
std::unique_ptr<Estimator> makeXGBRegressor(const StepInput& in);
std::unique_ptr<Estimator> makeLGBMClassifier(const StepInput& in);
std::unique_ptr<Estimator> makeLGBMRegressor(const StepInput& in);
std::unique_ptr<Estimator> makeXGBRanker(const StepInput& in);
std::unique_ptr<Estimator> makeLGBMRanker(const StepInput& in);
// CatBoost.cpp
std::unique_ptr<Estimator> makeCatBoostClassifier(const StepInput& in);
std::unique_ptr<Estimator> makeCatBoostRegressor(const StepInput& in);
std::unique_ptr<Estimator> makeCatBoostRanker(const StepInput& in);

// A library's own model file (XGBoost's JSON or UBJSON object, LightGBM's
// model text) as the learnkit document that runs it: one booster step,
// features named as the library names them, no sample. Throws when the
// header is unusable; the step checks the rest.
Value xgboostDocument(Value booster);
Value lightgbmDocument(std::string model);
// CatBoost's JSON model (save_model(format="json")), the same way.
Value catboostDocument(Value model);
std::unique_ptr<Estimator> makeIsolationForest(const StepInput& in);

// Ensembles.cpp. A pipeline held by another step (an ensemble's member):
// runs `transformers` on a row, then `estimator`, checking each step's input
// as the top-level pipeline does. `in` describes the columns it receives.
std::unique_ptr<Estimator> makePipelineEstimator(const StepInput& in,
                                                 std::vector<std::unique_ptr<Transformer>> transformers,
                                                 std::unique_ptr<Estimator> estimator);
std::unique_ptr<Estimator> makeVotingClassifier(const StepInput& in);
std::unique_ptr<Estimator> makeVotingRegressor(const StepInput& in);
std::unique_ptr<Estimator> makeStackingClassifier(const StepInput& in);
std::unique_ptr<Estimator> makeStackingRegressor(const StepInput& in);
std::unique_ptr<Estimator> makeOneVsRestClassifier(const StepInput& in);
std::unique_ptr<Estimator> makeCalibratedClassifierCV(const StepInput& in);
// FixedThresholdClassifier, TunedThresholdClassifierCV: a binary classifier
// with its own decision threshold.
std::unique_ptr<Estimator> makeThresholdClassifier(const StepInput& in);
// RandomTreesEmbedding (cpp/Trees.cpp): leaves one-hot encoded, sparse.
std::unique_ptr<Transformer> makeRandomTreesEmbedding(const StepInput& in);
// IsotonicRegression on its own (predict, transform).
std::unique_ptr<Estimator> makeIsotonicRegression(const StepInput& in);
// NearestCentroid (cpp/Neighbors.cpp).
std::unique_ptr<Estimator> makeNearestCentroid(const StepInput& in);
// CategoricalNB (cpp/NaiveBayes.cpp).
std::unique_ptr<Estimator> makeCategoricalNB(const StepInput& in);
// AdaBoostClassifier (SAMME) and AdaBoostRegressor, with staged methods.
std::unique_ptr<Estimator> makeAdaBoostClassifier(const StepInput& in);
std::unique_ptr<Estimator> makeAdaBoostRegressor(const StepInput& in);
// BaggingClassifier, BaggingRegressor: members on column subsets.
std::unique_ptr<Estimator> makeBaggingClassifier(const StepInput& in);
std::unique_ptr<Estimator> makeBaggingRegressor(const StepInput& in);
std::unique_ptr<Estimator> makeTransformedTargetRegressor(const StepInput& in);
std::unique_ptr<Estimator> makeMultiOutputRegressor(const StepInput& in);
// MultiOutputClassifier: one classifier per output (in.outputClasses).
std::unique_ptr<Estimator> makeMultiOutputClassifier(const StepInput& in);
// ClassifierChain, RegressorChain: each estimator also reads the earlier ones' values.
std::unique_ptr<Estimator> makeClassifierChain(const StepInput& in);
// OutputCodeClassifier: the class whose code-book row is nearest the members' scores.
std::unique_ptr<Estimator> makeOutputCodeClassifier(const StepInput& in);
std::unique_ptr<Estimator> makeRegressorChain(const StepInput& in);
std::unique_ptr<Estimator> makeOneVsOneClassifier(const StepInput& in);

// Clustering.cpp: KMeans, MiniBatchKMeans.
std::unique_ptr<Estimator> makeKMeans(const StepInput& in);
std::unique_ptr<Estimator> makeNearestCentre(const StepInput& in);  // AffinityPropagation, MeanShift
std::unique_ptr<Estimator> makeBirch(const StepInput& in);
std::unique_ptr<Estimator> makeBisectingKMeans(const StepInput& in);

// Nearest neighbours (Neighbors.cpp).
std::unique_ptr<Estimator> makeKNeighborsClassifier(const StepInput& in);
std::unique_ptr<Estimator> makeKNeighborsRegressor(const StepInput& in);
std::unique_ptr<Estimator> makeRadiusNeighborsClassifier(const StepInput& in);
std::unique_ptr<Estimator> makeRadiusNeighborsRegressor(const StepInput& in);
// LocalOutlierFactor with novelty=True: anomaly detection.
std::unique_ptr<Estimator> makeLocalOutlierFactor(const StepInput& in);
// NearestNeighbors: kneighbors only (task "neighbors").
std::unique_ptr<Estimator> makeNearestNeighbors(const StepInput& in);

// A search over stored points (Neighbors.cpp) for the steps that start
// from one: the neighbour graphs, Isomap, LocallyLinearEmbedding. Reads
// "points", "metric" ("p" for minkowski) and "n_neighbors", or, when that is
// null, "radius".
class NeighbourSearch {
 public:
  virtual ~NeighbourSearch() = default;
  virtual size_t points() const = 0;
  virtual const double* point(size_t i) const = 0;
  // The neighbours of x as (distance, index), nearest first and ties by
  // index: the k nearest, or every point within the radius.
  virtual void search(const double* x, std::vector<std::pair<double, size_t>>& out) const = 0;
  // Whether scikit-learn's own distances may settle x differently: a tie at
  // the k-th place, a point on the radius, or (Euclidean and cosine, which
  // it takes through BLAS) a neighbour so near that its distance's error
  // shows.
  virtual bool unsettled(const double* x) const = 0;
  // The tolerance scale of x's distances.
  virtual double distanceScale(const double* x) const = 0;
};
std::unique_ptr<NeighbourSearch> makeNeighbourSearch(const StepInput& in);
// scikit-learn's pairwise kernels between a row and stored points
// (Projections.cpp; KernelPCA's): the fields "kernel" (linear, poly, rbf,
// sigmoid, cosine, laplacian), "gamma", "degree", "coef0" and "points".
class PairwiseKernel {
 public:
  virtual ~PairwiseKernel() = default;
  virtual size_t points() const = 0;
  // K[i] = k(x, points[i]); E[i], when E is given, the size of the terms
  // behind it.
  virtual void values(const double* x, double* K, double* E) const = 0;
};
std::unique_ptr<PairwiseKernel> makePairwiseKernel(const Value& json, const std::string& path, size_t width);
// KNeighborsTransformer, RadiusNeighborsTransformer: the neighbour graph,
// a column per stored point.
std::unique_ptr<Transformer> makeNeighborsTransformer(const StepInput& in);
// Isomap, LocallyLinearEmbedding (Projections.cpp): their transform of new
// rows.
std::unique_ptr<Transformer> makeIsomap(const StepInput& in);
std::unique_ptr<Transformer> makeLocallyLinearEmbedding(const StepInput& in);

// Probabilistic.cpp (0.19): GaussianMixture and BayesianGaussianMixture,
// QuadraticDiscriminantAnalysis, EllipticEnvelope, KernelRidge,
// KernelDensity, LabelPropagation and LabelSpreading.
std::unique_ptr<Estimator> makeGaussianMixture(const StepInput& in);
std::unique_ptr<Estimator> makeQuadraticDiscriminantAnalysis(const StepInput& in);
std::unique_ptr<Estimator> makeEllipticEnvelope(const StepInput& in);
std::unique_ptr<Estimator> makeKernelRidge(const StepInput& in);
std::unique_ptr<Estimator> makeKernelDensity(const StepInput& in);
std::unique_ptr<Estimator> makeLabelPropagation(const StepInput& in);
// The covariance estimators (task covariance): mahalanobis.
std::unique_ptr<Estimator> makeCovarianceEstimator(const StepInput& in);
// GaussianProcess.cpp (0.19): GaussianProcessRegressor (predict, and
// PredictStd and PredictCov), GaussianProcessClassifier (Laplace).
std::unique_ptr<Estimator> makeGaussianProcessRegressor(const StepInput& in);
std::unique_ptr<Estimator> makeGaussianProcessClassifier(const StepInput& in);

// Transforms that run a solver on each row (Solvers.cpp): NMF and
// MiniBatchNMF; SparseCoder and the dictionary learners; and
// LatentDirichletAllocation.
std::unique_ptr<Transformer> makeNmf(const StepInput& in);
std::unique_ptr<Transformer> makeSparseCoder(const StepInput& in);
std::unique_ptr<Transformer> makeLatentDirichletAllocation(const StepInput& in);

// Kernel SVMs (Svm.cpp): SVC and NuSVC; SVR and NuSVR; OneClassSVM.
std::unique_ptr<Estimator> makeSvmClassifier(const StepInput& in);
std::unique_ptr<Estimator> makeSvmRegressor(const StepInput& in);
std::unique_ptr<Estimator> makeOneClassSvm(const StepInput& in);

// Multi-layer perceptrons (Mlp.cpp).
std::unique_ptr<Estimator> makeMlpClassifier(const StepInput& in);
std::unique_ptr<Estimator> makeMlpRegressor(const StepInput& in);

// Naive Bayes (NaiveBayes.cpp).
std::unique_ptr<Estimator> makeGaussianNB(const StepInput& in);
// MultinomialNB, BernoulliNB, ComplementNB: linear in x.
std::unique_ptr<Estimator> makeDiscreteNB(const StepInput& in);

// numpy's sum of n contiguous doubles (np.sum's pairwise summation), for
// results bit-identical to sklearn's.
double numpySum(const double* a, size_t n);
// scipy.special.expit: 1 / (1 + exp(-x)).
double expit(double x);
// scipy.special.logit: log(x / (1 - x)), and near 0.5 log1p(2(x - 0.5)) -
// log1p(-2(x - 0.5)), which keeps its precision there.
double logit(double x);

}  // namespace learnkit

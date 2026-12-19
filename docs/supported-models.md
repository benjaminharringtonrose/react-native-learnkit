---
title: Supported models
group: Reference
---

# Supported models

Every component in the table runs on the device and matches scikit-learn on
every parity fixture, for models fitted with scikit-learn 1.6 to 1.10.
Exporting anything else raises `UnsupportedStepError` naming the step, and
loading a file with an unknown step fails with `step N (...) is not
supported`.

Parameters and formulas for each step are in
[Model file format](model-format.md#steps). `predict_log_proba` is offered
wherever scikit-learn has it (the classifiers below with `predict_proba`,
except the neighbour, histogram gradient boosting, calibrated, voting,
stacking, one-vs-rest and XGBoost/LightGBM models, which scikit-learn and the
libraries give none); see [Predicting](predicting.md#predictlogproba).
`score` (from v0.20) is offered wherever scikit-learn's model has one: every
classifier and regressor, k-means, the Gaussian mixtures, `KernelDensity`,
`EllipticEnvelope` and the covariance estimators; see
[Predicting](predicting.md#score).
`inverse_transform` is offered for a pipeline of the transformers marked
with it, as in scikit-learn; see [Predicting](predicting.md#inversetransform).
`decision_path` is offered for the decision trees and forests below; see
[Predicting](predicting.md#decisionpath).
From v0.22, a model fitted on float32 data runs too: k-means, the linear
models, the MLPs, the decompositions and the mixtures, which scikit-learn
then computes in float32, match within float32's precision (see
[Parity](model-format.md#parity)); the others, which scikit-learn computes
in float64 anyway (the neighbour models), within the usual tolerance. Not
`PowerTransformer` (float32 `lambdas_`), `IsotonicRegression`, a neighbour
regressor with float32 targets, or a vectorizer or encoder writing float32.

| Component | Methods |
| --- | --- |
| `StandardScaler`, `MinMaxScaler`, `RobustScaler`, `MaxAbsScaler` | `transform`, `inverse_transform` |
| `SimpleImputer` (numeric and string columns; `add_indicator`, `keep_empty_features`) | `transform`, `inverse_transform` (with `add_indicator`) |
| `MissingIndicator` (numeric columns, and from v0.22 string columns with NaN or a string as `missing_values`; `features`, `error_on_new`) | `transform` |
| `IterativeImputer` (any supported regressor as `estimator`, `BayesianRidge` by default; every `imputation_order`, `n_nearest_features`, `skip_complete`, `min_value`/`max_value`, `initial_strategy`, `add_indicator`, `keep_empty_features`; not `sample_posterior`) | `transform` |
| `KNNImputer` (`nan_euclidean`; `weights` `"uniform"` or `"distance"`; `add_indicator`, `keep_empty_features`) | `transform` |
| `Pipeline`, including nested pipelines | all |
| `LinearRegression`, `Ridge`, `Lasso`, `ElasticNet` (single target) | `predict` |
| `LogisticRegression` (binary, multinomial, one-vs-rest) | `predict`, `predict_proba`, `decision_function` |
| `SGDClassifier`, `SGDRegressor`, `LinearSVC` | `predict`, `decision_function`, `predict_proba` where scikit-learn has it |
| The rest of the linear regressors: `RidgeCV`, `LassoCV`, `ElasticNetCV`, `Lars`, `LarsCV`, `LassoLars`, `LassoLarsCV`, `LassoLarsIC`, `OrthogonalMatchingPursuit`, `OrthogonalMatchingPursuitCV`, `HuberRegressor`, `QuantileRegressor`, `TheilSenRegressor`, `ARDRegression`, `BayesianRidge` (with `predict(rows, { returnStd: true })` from v0.19), `LinearSVR`, `PassiveAggressiveRegressor` (scikit-learn 1.6 to 1.9) | `predict` |
| `MultiTaskLasso`, `MultiTaskElasticNet`, `MultiTaskLassoCV`, `MultiTaskElasticNetCV` | `predict` (an array per row) |
| `PoissonRegressor`, `GammaRegressor`, `TweedieRegressor` (`link` `"auto"`, `"identity"` or `"log"`) | `predict` |
| `RANSACRegressor` (exported as its fitted `estimator_`, a model or a pipeline from this table) | `predict` |
| `LogisticRegressionCV` | `predict`, `predict_proba`, `decision_function` |
| `RidgeClassifier`, `RidgeClassifierCV` (multilabel below), `Perceptron`, `PassiveAggressiveClassifier` (scikit-learn 1.6 to 1.9) | `predict`, `decision_function` |
| `SGDOneClassSVM` | `predict`, `decision_function`, `score_samples` |
| `DummyClassifier` (`"most_frequent"`, `"prior"`, `"constant"`; one target) | `predict`, `predict_proba` |
| `DummyRegressor` (every strategy; one target or several) | `predict` |
| `DecisionTreeClassifier`, `DecisionTreeRegressor`, with categorical features from scikit-learn 1.10 (also in the forests); `ExtraTreeClassifier`, `ExtraTreeRegressor` (v0.13) | `predict`, `predict_proba`, `apply`, `decision_path` |
| `RandomForestClassifier`, `RandomForestRegressor`, `ExtraTreesClassifier`, `ExtraTreesRegressor` | `predict`, `predict_proba`, `apply`, `decision_path` |
| `GradientBoostingClassifier`, `GradientBoostingRegressor` (default or `"zero"` init, or from v0.22 a supported estimator as `init`, not a `Pipeline`) | `predict`, `predict_proba`, `decision_function`, `apply`, `staged_predict`, `staged_predict_proba`, `staged_decision_function` |
| `HistGradientBoostingClassifier`, `HistGradientBoostingRegressor`, including categorical features | `predict`, `predict_proba`, `decision_function`, `staged_predict`, `staged_predict_proba`, `staged_decision_function` |
| `IsolationForest` | `predict`, `score_samples`, `decision_function` |
| `RandomTreesEmbedding` (`sparse_output` either way) | `transform` (alone, or into a model); `apply` when it is the last step (from 0.16) |
| `LocalOutlierFactor` with `novelty=True` (the neighbours' metrics; fitted on dense data) | `predict`, `score_samples`, `decision_function`, `kneighbors` |
| `KMeans`, `MiniBatchKMeans` (task `clustering`) | `predict` (the cluster number), `transform` (the distance to each centre) |
| `BisectingKMeans` (task `clustering`; both `bisecting_strategy` values; from v0.20) | `predict` (down its bisection tree), `transform` (the distance to each centre) |
| `Birch` (task `clustering`; `n_clusters` a number, `None` or a clusterer; from v0.20) | `predict` (the nearest subcluster's cluster), `transform` (the distance to each subcluster) |
| `AffinityPropagation` (not `affinity='precomputed'`), `MeanShift` (task `clustering`; from v0.20) | `predict` (the nearest centre) |
| `GaussianMixture`, `BayesianGaussianMixture` (task `clustering`; every `covariance_type` and `weight_concentration_prior_type`; from v0.19) | `predict` (the component), `predict_proba`, `score_samples` |
| `EllipticEnvelope` (from v0.19) | `predict`, `score_samples`, `decision_function`, `mahalanobis` |
| `EmpiricalCovariance`, `ShrunkCovariance`, `LedoitWolf`, `OAS`, `MinCovDet`, `GraphicalLasso`, `GraphicalLassoCV` (task `covariance`; from v0.19) | `mahalanobis` |
| `GaussianProcessRegressor` (kernels `RBF`, `Matern` with `nu` 0.5, 1.5, 2.5 or inf, and from v0.22 any `nu` up to 100, `RationalQuadratic`, `ExpSineSquared`, `DotProduct`, `ConstantKernel`, `WhiteKernel`, and their sums, products and powers; several targets; from v0.19) | `predict`, `predict(rows, { returnStd: true })`, `predict(rows, { returnCov: true })` |
| `KernelDensity` (task `density`; every kernel; metrics `euclidean`, `manhattan`, `chebyshev`, `minkowski`, and from v0.22 `seuclidean`, `mahalanobis`, `haversine`; `sample_weight`; `rtol` and `atol` 0, the defaults; from v0.19) | `score_samples` |
| `VotingClassifier` (soft and hard, with weights) | `predict`, `predict_proba` (soft), `transform` |
| `VotingRegressor` | `predict`, `transform` |
| `StackingClassifier` (any `stack_method`, `passthrough`) | `predict`, `predict_proba`, `decision_function` (as the final estimator has them), `transform` |
| `StackingRegressor` | `predict`, `transform` |
| `OneVsRestClassifier` (single-label; multilabel below) | `predict`, `predict_proba`, `decision_function` (as the members have them) |
| `OneVsOneClassifier` (not with a precomputed kernel) | `predict`, `decision_function` |
| `CalibratedClassifierCV` (`sigmoid`, `isotonic`, and from v0.13 `temperature` (scikit-learn 1.8 and later); with `FrozenEstimator` too) | `predict`, `predict_proba` |
| `FixedThresholdClassifier`, `TunedThresholdClassifierCV` (binary; `response_method` `predict_proba` or `decision_function`; any `pos_label`) | `predict` (the threshold's), `predict_proba`, `decision_function`, `predict_log_proba` (as the estimator has them) |
| `GridSearchCV`, `RandomizedSearchCV`, `HalvingGridSearchCV`, `HalvingRandomSearchCV` (exported as their `best_estimator_`; not with `refit=False`), `FrozenEstimator` and `SelfTrainingClassifier` (as the estimator they wrap), anywhere in a pipeline | as the estimator has them |
| `AdaBoostClassifier` (SAMME) | `predict`, `predict_proba`, `decision_function`, `predict_log_proba`, `staged_predict`, `staged_predict_proba`, `staged_decision_function` |
| `AdaBoostRegressor` | `predict`, `staged_predict` |
| `BaggingClassifier`, `BaggingRegressor` (any supported member, `max_samples`, `max_features`, `bootstrap_features`) | `predict`, `predict_proba`, `predict_log_proba`, `decision_function` (as the members have them) |
| `NearestCentroid` (`euclidean` or `manhattan`, `shrink_threshold`, any `priors`) | `predict`, and for `euclidean` `predict_proba`, `predict_log_proba`, `decision_function` |
| `IsotonicRegression` (one column; every `out_of_bounds`; fitted on float64 values) | `predict`, `transform` |
| `MultiOutputClassifier`, and decision trees, random forests, extra trees and k-neighbours classifiers fitted on several class columns | `predict` (a label per output per row), `predict_proba` (each output's probabilities, side by side) |
| `ClassifierChain` (any `chain_method`), `RegressorChain`, over numeric input | `predict` (a label or value per output per row); a classifier also `predict_proba`, `predict_log_proba` and `decision_function` (a value per output, as scikit-learn gives them) |
| Multilabel `OneVsRestClassifier` and `MLPClassifier` (fitted on a 0/1 indicator per label) | `predict` (0 or 1 per label), `predict_proba` (each label's probability), `decision_function` (one-vs-rest, when its members have it); `MLPClassifier` also `predict_log_proba` |
| Multilabel `RidgeClassifier`, `RidgeClassifierCV` | `predict` (0 or 1 per label), `decision_function` (one per label) |
| `OutputCodeClassifier` | `predict` |
| `LabelEncoder`, `LabelBinarizer`, `MultiLabelBinarizer` as the export's `target_encoder` (not pipeline steps) | the original labels in `classes` and `predict`, or each output's name in `outputNames` |
| `MultiOutputRegressor`, and `LinearRegression`, `Ridge`, `Lasso`, `ElasticNet`, decision trees, random forests and extra trees fitted on several targets | `predict` (an array per row) |
| `TransformedTargetRegressor` (one target, or from v0.22 several; `func`/`inverse_func` numpy functions such as `np.log1p`/`np.expm1`, or a `StandardScaler`, `MinMaxScaler`, `MaxAbsScaler` or `RobustScaler` on the target) | `predict` |
| `OneHotEncoder`, `OrdinalEncoder` (string and number categories; `drop`, infrequent categories, every `handle_unknown`) | `transform`, `inverse_transform` (without infrequent categories) |
| `ColumnTransformer` (`remainder` `"drop"`, `"passthrough"` or a transformer; `transformer_weights`) | all |
| `FeatureUnion` (`"drop"`, `"passthrough"`, `transformer_weights`) | all |
| `CountVectorizer` (`analyzer="word"` with the default token pattern or `r"(?u)\b\w+\b"`; from v0.22 any token pattern in a subset of `re` (`\b`, sets, greedy repeats, `|`), `"char"` and `"char_wb"`, and `strip_accents` `"unicode"` or `"ascii"`; `lowercase`, `ngram_range`, `stop_words`, `binary`; alone, first in a `Pipeline`, or on one text column of a `ColumnTransformer`) | `transform` |
| `TfidfVectorizer` (`CountVectorizer`'s settings, plus `norm="l1"`, `"l2"` or `None`, `use_idf`, `smooth_idf`, `sublinear_tf`) | `transform` |
| `TfidfTransformer` (`norm`, `use_idf`, `smooth_idf`, `sublinear_tf`; after a `CountVectorizer` or on numeric columns) | `transform` |
| `DictVectorizer` (rows as dicts, keys a row may leave out; string and number values, and from v0.22 lists of strings; float64) | `transform` |
| `HashingVectorizer` (`CountVectorizer`'s analyzer settings, `n_features` up to 2²⁰, `alternate_sign`, `binary`, `norm`; float64) | `transform` (up to 65,536 columns; wider ones only into a model) |
| `FeatureHasher` (from v0.20; `input_type` `"dict"`, `"pair"` or `"string"`, `n_features` up to 2²⁰, `alternate_sign`; float64): rows hold each sample, with names the model never saw ([Hashed features](model-format.md#hashed-features)) | `transform` (up to 65,536 columns; wider ones only into a model) |
| `SVC`, `NuSVC` (`kernel` `linear`, `poly`, `rbf` or `sigmoid`; `decision_function_shape` `"ovr"` or `"ovo"`; `break_ties`; `probability=True`; fitted on dense data, or from v0.22 on a sparse matrix, as after a text vectorizer) | `predict`, `decision_function`, `predict_proba` (with `probability=True`) |
| `SVR`, `NuSVR` (the same kernels) | `predict` |
| `OneClassSVM` (the same kernels) | `predict`, `decision_function`, `score_samples` |
| `MLPClassifier` (binary and multiclass, and multilabel below; any `activation`) | `predict`, `predict_proba` |
| `MLPRegressor` (one target or several) | `predict` (an array per row for several targets) |
| `GaussianNB`, `BernoulliNB`, `MultinomialNB`, `ComplementNB` | `predict`, `predict_proba`, `predict_log_proba`, and from v0.14 `predict_joint_log_proba` |
| `CategoricalNB` (category codes from 0; after an `OrdinalEncoder` for strings) | `predict`, `predict_proba`, `predict_log_proba`, `predict_joint_log_proba` |
| `XGBClassifier`, `XGBRegressor`, `XGBRFClassifier`, `XGBRFRegressor` (`gbtree`, `dart` and from v0.22 `gblinear`; objectives `binary:logistic` and `multi:softprob` for classifiers, and from v0.22 `binary:logitraw`, `binary:hinge`, `multi:softmax`; `reg:squarederror`, `reg:squaredlogerror`, `reg:pseudohubererror`, `reg:absoluteerror`, `reg:logistic`, `count:poisson`, `reg:gamma`, `reg:tweedie` for regressors, and from v0.22 `reg:quantileerror` (several quantiles) and `survival:cox`; several targets, with a tree per target or multi-output trees; multilabel classifiers; pandas categorical columns (`enable_categorical`); NaN as the missing value) | `predict`, `predict_proba`, `decision_function` (the raw scores, `output_margin=True`), `apply` (each tree's leaf, as `apply`) |
| `LGBMClassifier`, `LGBMRegressor` (`gbdt`, `dart`, `goss`, `rf`; `binary`, `multiclass`, `multiclassova`; the regression objectives, `poisson`, `gamma`, `tweedie`, `cross_entropy`, `cross_entropy_lambda`, `reg_sqrt`; numeric categorical features and pandas categorical columns; linear trees (`linear_tree=True`); `zero_as_missing`, `use_missing`) | `predict`, `predict_proba`, `decision_function` (the raw scores, `raw_score=True`), `apply` (each tree's leaf, `pred_leaf=True`) |
| `XGBRanker` (`rank:ndcg`, `rank:pairwise`, `rank:map`), `LGBMRanker` (`lambdarank`, `rank_xendcg`), `CatBoostRanker` (`YetiRank`, `YetiRankPairwise`, `PairLogit`, `PairLogitPairwise`, `QueryRMSE`, `QuerySoftMax`, `LambdaMart`, `StochasticRank`); the options of their regressors; from v0.22 | `predict` (the raw score, a number per row), `decision_function` (the same), `apply`; no `score` (theirs is a ranking metric over query groups) |
| `CatBoostClassifier`, `CatBoostRegressor` (symmetric, `Depthwise` and `Lossguide` trees; `Logloss`, `CrossEntropy`, `MultiClass`, `MultiClassOneVsAll`; `RMSE`, `MAE`, `Quantile`, `LogLinQuantile`, `MAPE`, `Lq`, `Huber`, `Expectile`, `LogCosh`, `Poisson`, `Tweedie`, `MultiRMSE`, `MultiQuantile`, and from v0.22 `RMSEWithUncertainty` (the mean and the variance); from v0.22 a probability threshold (`set_probability_threshold`); categorical features as strings, one-hot and with CTRs, feature combinations included; NaN as the missing value, `nan_mode` `Min` and `Max`; not text or embedding features, which CatBoost saves only in its binary format; from v0.21) | `predict`, `predict_proba`, `predict_log_proba`, `decision_function` (the raw scores, `prediction_type="RawFormulaVal"`), `apply` (each tree's leaf, `calc_leaf_indexes`; symmetric trees only) |
| `KNeighborsClassifier`, `KNeighborsRegressor`, `RadiusNeighborsClassifier`, `RadiusNeighborsRegressor` (single output; `weights` `"uniform"` or `"distance"`; `metric` `euclidean`, `manhattan`, `chebyshev`, `minkowski` with any `p >= 1`, or `cosine`, and from v0.22 `seuclidean`, `mahalanobis`, `haversine`; a `RadiusNeighborsClassifier`'s `outlier_label` outside its classes from v0.22; fitted on dense data or from v0.22 a sparse matrix) | `predict`, `predict_proba` (classifiers), `kneighbors` (the `KNeighbors*` models), `radius_neighbors` (the `RadiusNeighbors*` models) |
| `NearestNeighbors` (task `neighbors`; the same metrics; fitted on dense data or from v0.22 a sparse matrix) | `kneighbors`, `radius_neighbors` |
| `Binarizer`, `Normalizer` (`"l1"`, `"l2"`, `"max"`) | `transform` |
| `KBinsDiscretizer` (every strategy; `"ordinal"`, `"onehot"`, `"onehot-dense"`; `dtype` float64 or float32) | `transform`, `inverse_transform` |
| `PolynomialFeatures` (`degree` a number or `(min, max)`, `interaction_only`, `include_bias`) | `transform` |
| `PowerTransformer` (`"yeo-johnson"`, `"box-cox"`, with or without `standardize`) | `transform`, `inverse_transform` |
| `QuantileTransformer` (`"uniform"` and `"normal"`) | `transform`, `inverse_transform` |
| `SplineTransformer` (every `extrapolation`, `knots`, `degree`, `include_bias`, `handle_missing`; `sparse_output` written out in full) | `transform` |
| `FunctionTransformer` with an element-wise numpy function each way (`np.log1p`, `np.exp`, `np.sqrt`, ...; from v0.22 also scipy's `expit` and `logit`; the list is in the model format), or none | `transform`, `inverse_transform` |
| `PCA`, `IncrementalPCA` (with or without `whiten`), `TruncatedSVD` | `transform`, `inverse_transform` (`PCA` files from 0.11), `score_samples` and `score` (a `PCA` ending the model, from v0.22) |
| `FastICA` (whitened or not), `GaussianRandomProjection`, `SparseRandomProjection` (from v0.17) | `transform`, `inverse_transform` |
| `FactorAnalysis` (any `rotation`), `NeighborhoodComponentsAnalysis`, `PLSSVD` (from v0.17) | `transform`; `score_samples` and `score` (a `FactorAnalysis` ending the model, from v0.22) |
| `QuadraticDiscriminantAnalysis` (`priors`, `reg_param`; from v0.19) | `predict`, `predict_proba`, `predict_log_proba`, `decision_function` |
| `GaussianProcessClassifier` (the kernels `GaussianProcessRegressor` takes; two classes, or `multi_class="one_vs_rest"`; not `one_vs_one`, which has no `predict_proba`; from v0.19) | `predict`, `predict_proba` |
| `KernelRidge` (kernels `linear`, `poly`, `rbf`, `sigmoid`, `cosine`, `laplacian`; one target or several; from v0.19) | `predict` |
| `LabelPropagation`, `LabelSpreading` (kernels `rbf` and `knn`; from v0.19) | `predict`, `predict_proba` |
| `LinearDiscriminantAnalysis` (every `solver` and `shrinkage`; from v0.17) | `predict`, `predict_proba`, `predict_log_proba`, `decision_function`, `transform` (not with `"lsqr"`); before the final step, `transform` |
| `PLSRegression`, `PLSCanonical`, `CCA` (one target or several; from v0.17) | `predict`, `transform` (one target) |
| `KernelPCA` (kernels `linear`, `poly`, `rbf`, `sigmoid`, `cosine`; from v0.17) | `transform`, `inverse_transform` (with `fit_inverse_transform=True`) |
| `Nystroem` (kernels `linear`, `poly`, `rbf`, `sigmoid`, `cosine`, `laplacian`), `RBFSampler`, `SkewedChi2Sampler`, `AdditiveChi2Sampler`, `PolynomialCountSketch`, `BernoulliRBM` (from v0.17) | `transform` |
| `FeatureAgglomeration` (`pooling_func` `np.mean`, `np.max`, `np.min` or `np.median`; from v0.17) | `transform`, `inverse_transform` |
| `SparsePCA`, `MiniBatchSparsePCA` (from v0.18) | `transform`, `inverse_transform` |
| `NMF` (solvers `cd`, with `shuffle` when `random_state` is an integer, and `mu`, every `beta_loss`), `MiniBatchNMF` (from v0.18; scored one row at a time) | `transform`, `inverse_transform` |
| `SparseCoder`, `DictionaryLearning`, `MiniBatchDictionaryLearning` (`transform_algorithm` `threshold`, `omp`, `lars`, `lasso_lars`, not `lasso_cd`; `positive_code`, `split_sign`; from v0.18) | `transform`, `inverse_transform` |
| `LatentDirichletAllocation` (from v0.18; after `CountVectorizer` for topics of texts) | `transform` |
| `KNeighborsTransformer`, `RadiusNeighborsTransformer` (`mode` `distance` or `connectivity`; the neighbour metrics; from v0.18) | `transform` |
| `Isomap` (`n_neighbors` or `radius`), `LocallyLinearEmbedding` (every `method`; from v0.18) | `transform` |
| `TargetEncoder` (binary, multiclass and continuous targets; string and number categories) | `transform` |
| Feature selectors: `VarianceThreshold`, `SelectKBest`, `SelectPercentile`, `SelectFpr`, `SelectFdr`, `SelectFwe`, `GenericUnivariateSelect`, `SelectFromModel`, `RFE`, `RFECV`, `SequentialFeatureSelector` | `transform`, `inverse_transform` |

The XGBoost, LightGBM and CatBoost fixtures come from XGBoost 3.4, LightGBM
4.7 and CatBoost 1.2. Their own model files load too, without exporting: see
[Loading models](loading-models.md#xgboost-lightgbm-and-catboost-files).

A CatBoost model's categorical features are strings in the app (a category
that was a whole number in training is its digits, `"3"`), hashed as
CatBoost hashes them; one the model never saw is scored as CatBoost scores
an unseen category. Text and embedding features, uncertainty losses, and
`apply` on non-symmetric trees aren't supported.

In the app, each method is a camel-cased call with an `*Async` form:
`predict`, `predictProba`, `decisionFunction`, `transform`, `scoreSamples`
and `apply`, plus `selfTest`. As in scikit-learn, `transform` belongs to a
pipeline of transformers only; its output keeps category strings as strings
(a string the model never saw passes through as itself).

Tree models take missing values and infinities exactly where the fitted
scikit-learn model does: `HistGradientBoosting*` and `IsolationForest` take both,
`DecisionTree*` and the forests take NaN when the scikit-learn version supports it,
`GradientBoosting*` takes neither. XGBoost, LightGBM and CatBoost take both.

A feature selector is written as the columns it keeps. When it is the
pipeline's first step, the columns it drops are left out of the file, so
an app doesn't supply them.

Category features take strings in row objects; a `Float64Array` can't hold
them. A string the model never saw follows the encoder's `handle_unknown`.

An ensemble's members, and a stacking model's final estimator, can be
whole pipelines of supported steps, other ensembles included.

## What the exporter refuses

Every refusal is an `ExportError` with a `reason`
([Exporting models](exporting-models.md#what-it-refuses)). Most say the
model can't be reproduced from a file at all, and stay refused:

- Python code (`python_code`): `FunctionTransformer` with a function outside
  the list or with `kw_args`, custom kernels, metrics, analyzers, tokenizers
  and objectives, and other libraries' estimators.
- Random draws at predict time (`random`): `DummyClassifier`'s
  `stratified` and `uniform`, `IterativeImputer(sample_posterior=True)`.
- No prediction for new rows (`training_only`): the estimators under
  "Won't be supported" below, `LocalOutlierFactor(novelty=False)`.
- Results scikit-learn itself can't repeat (`unmatchable`): sparse coding
  with `transform_algorithm="lasso_cd"`, whose codes stop short of the lasso
  solution by rules that change with each scikit-learn version (use
  `"lasso_lars"`); `KernelDensity` with a nonzero `rtol` or `atol`;
  `seuclidean` and `mahalanobis` without `metric_params`, which take each
  call's batch.

## Not supported yet

These the runtime could run, and will:

- `CalibratedClassifierCV(method="temperature")` with a fold that lacked a class
- `DummyClassifier` with sparse output
- `kernel_params` (`Nystroem`, `KernelRidge`), kernels outside the list for Gaussian processes, and `GaussianProcessClassifier(multi_class="one_vs_one")`
- `TransformedTargetRegressor` with a transformer other than the scalers
- A `Pipeline` as gradient boosting's `init`
- A `RadiusNeighborsClassifier` `outlier_label` outside the classes inside an ensemble or with several outputs
- A float dtype other than float64 for the vectorizers, `DictVectorizer` and `FeatureHasher`
- Boolean class labels and boolean feature values (encode them as 0/1 or strings)
- CatBoost losses beyond those listed above
- Classifiers fitted on one class, and one-vs-rest or output-code members that were constant in training
- Other neighbour and `KernelDensity` metrics, `metric_params` beyond `V`/`VI`, and Minkowski `p` below 1
- Several targets for trees, neighbour regressors, `DummyClassifier` and `BaggingRegressor`; a multilabel `MLPClassifier`
- Token patterns outside the runtime's subset of `re` (groups, anchors, lookarounds)
- XGBoost with a `missing` value other than NaN

## Other notes

To use fewer boosting rounds than `predict` does, load with the
`iterationRange` option ([API reference](api-reference.md#loadmodel-source-options)).

The libraries' own model files ([Loading models](loading-models.md#xgboost-lightgbm-and-catboost-files))
also take every objective react-native-forest ran, `survival:aft` among
them (the scikit-learn wrapper can't fit it: it needs label bounds).
CatBoost's ranking losses load as a `CatBoostRanker`.

At run time, `supportedSteps()` returns what the installed runtime can run,
and `learnkit_export.supported_steps()` what the exporter can write.

## Every scikit-learn estimator

Every estimator scikit-learn lists (`sklearn.utils.all_estimators()`, 209
in scikit-learn 1.10, the experimental ones included) is in the table
above, or below with the reason it isn't. A test walks the list on every
scikit-learn version the exporter supports and fails on any estimator that
is neither, so a new one shows up there. Exporting one of these raises
`UnsupportedStepError` with its reason.

Won't be supported:

| Estimator | Why |
| --- | --- |
| `AgglomerativeClustering`, `ClassicalMDS`, `DBSCAN`, `HDBSCAN`, `MDS`, `OPTICS`, `SpectralBiclustering`, `SpectralClustering`, `SpectralCoclustering`, `SpectralEmbedding`, `TSNE` | it has no predict or transform for new rows: it labels or embeds only the data it was fitted on (its training labels can go in metadata) |
| `KernelCenterer` | it centres a precomputed kernel, which needs the training data's kernel matrix |
| `PatchExtractor` | it works on images, not rows |

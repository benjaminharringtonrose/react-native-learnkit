# Changelog

## 1.0.0

react-native-learnkit 1.0: scikit-learn, XGBoost, LightGBM and CatBoost models run in React
Native and on the web with scikit-learn's outputs, and the API, the file format and the
error codes are now stable under semantic versioning ("Versions and stability" says what
1.x promises). The same code as 1.0.0-rc.1; on npm under `latest`.

Upgrading from 0.23: `workletKNeighbors`, deprecated in 0.23, is gone (use
`workletKneighbors`); nothing else changes. "Migrating to 1.0" has the details.

- The quick start page's example outputs are the example app's model's (they showed a
  different prediction), its advice for large models matches "Loading models" (an asset or a
  binary file, not a string), and its component imports what it uses. A test now checks the
  page's numbers against the model.
- Checked on devices before this release: both example apps as Release builds on an iPhone
  17, a Pixel 7 and the iOS simulator, and the web checks in Chrome, Firefox and WebKit,
  every parity fixture matching; a fuzz run of 3.2 million inputs found nothing.

Files written for 0.23 and earlier load unchanged; the format is the same. learnkit-export
1.0.0 has no changes of its own: the two packages share a version.

## 1.0.0-rc.1

The release candidate for 1.0: 0.23 with its one deprecated name removed and its promises
written down. On npm under the `next` tag (`npm install react-native-learnkit@next`); the
exporter has no release candidate, since learnkit-export 0.23.0 writes the same files.

- **Removed `workletKNeighbors`**, deprecated in 0.23: use `workletKneighbors`. This is the
  only breaking change on the way to 1.0.
- Two new pages: "Versions and stability" (what 1.x promises: the API and error codes under
  semantic versioning, files that keep loading, parity, the support policy) and "Migrating
  to 1.0".
- Checked on devices before this release: both example apps as Release builds on a Pixel 7
  and the iOS simulator, and the web checks in Chrome, Firefox and WebKit, every parity
  fixture matching.

Files written for 0.23 and earlier load unchanged; the format is the same.

## 0.23.0

Ready for 1.0: the APIs and the file format reviewed and frozen, error codes, a tested
support policy, and hardening. Nothing is removed; one name is deprecated and goes in 1.0
(`workletKNeighbors`, renamed `workletKneighbors`).

- **Error codes.** Every error the library throws or rejects with is a `LearnkitError`: an
  `Error` with the same prefixed message as before and a stable `code` to branch on
  (`bad_input`, `value_error`, `no_method`, `bad_file`, `unsupported`, `hash_mismatch`,
  `io`, `disposed`, `self_test_failed`, `not_ready`, `not_installed`, `internal`), set alike
  by iOS, Android, the web build, the wrapper and the worklet functions. `instanceof
  LearnkitError` holds for errors made in native code too. Messages may be reworded from
  here on; the codes are API. `useModel`'s `error` is typed `LearnkitError`. The new
  "Errors" page lists what each code means and what an app can do about it.
- The TypeScript API, reviewed for 1.0 (the reference's new "Conventions" section states
  the rules it follows). Added the three single-row forms that were missing:
  `decisionFunctionOne`, `scoreSamplesOne`, `applyOne`. Renamed `workletKNeighbors` to
  `workletKneighbors`, after the method as every other worklet function is; the old name
  still works, is marked deprecated, and goes in 1.0. Nothing else changes name or shape.
  A test now checks that the reference names every export and every model member.
- The exporter's API, reviewed for 1.0: `learnkit_export.__all__` is the API (the reference
  says so, and a test checks the reference against the code). `REASONS` is importable from
  the package itself, the public functions are type-annotated and the package ships
  `py.typed`. Every refusal is an `ExportError`: `export()` given a class instead of a fitted
  instance, or an object that isn't an estimator, used to raise scikit-learn's own
  `TypeError` or `AttributeError`.
- The file format's spec, reviewed for 1.0: the header's rules that only the loader knew
  (a reader ignores unknown fields, the bounds on `output.targets`, what a sample may
  hold), what every step shares, and the rule for how the format may grow
  ("Compatibility"). Every step kind has a section naming each of its fields, which a test
  now checks against the parity fixtures. The supported-models page describes the current
  release, without per-option version notes (the changelog has them).
- **Fixed: two files that loaded and then wrote past a row.** A linear classifier or a
  gradient boosting classifier whose file listed one class loaded as a binary model and wrote
  two probabilities into a row of one. scikit-learn needs two classes to fit either, and the
  exporter never wrote such a file, so it took a crafted or damaged one; both are now refused
  (`needs at least two classes`). The fuzzer missed them because a file's sample refuses most
  changes to a model's shape before they run: it now drops the sample half the time and
  gives each row a buffer of exactly its width.
- **A "Security" page**, and `SECURITY.md`: what a model file can and can't do (no code, no
  paths, no network), what the loader checks, the limits in one table, what bounds memory
  (the file's size) and what doesn't bound time (a model can be slow by size or on purpose:
  load and call a downloaded model with the async methods and check its SHA-256), and how it
  is tested. The fuzz target now also feeds text and hashed-feature models hostile strings
  (damaged UTF-8, long repeats, deep JSON), and the JSI and web tests call every method with
  values no app should pass. A weekly workflow fuzzes for an hour from a kept corpus.
- **The support policy is tested.** CI now runs the exporter on the oldest of everything at
  once (Python 3.10, scikit-learn 1.6, pandas 2, XGBoost 3.2, LightGBM 4.6, CatBoost 1.2.8)
  and on Python 3.14, builds the Expo example natively on React Native 0.88, and runs the web
  checks in Firefox and WebKit as well as Chrome. "Installation" states the minimums: Hermes,
  the browsers, and the first XGBoost, LightGBM and CatBoost versions the exporter works with.
  Two fixes came out of it:
  - **`None` in a sample is a missing value on pandas 2 too.** In an object column pandas 2
    keeps `None` as `None`, which scikit-learn doesn't treat as missing (an imputer leaves it,
    an encoder calls it unknown), while the app's `null` always is. The exporter now scores
    the sample with `None` as NaN, so the outputs in the file are the ones the runtime gives.
    Before, such a file failed its own `selfTest()`; nothing changes on pandas 3.
  - **Several quantiles from XGBoost before 3.4.** XGBoost puts `reg:quantileerror`'s outputs
    in rising order only from 3.4; the runtime always did. A model exported with an older
    XGBoost now carries `"sorted_quantiles": false` and keeps the order its XGBoost gives
    (such a file is `schema_version` 6, which 0.22 and earlier refuse rather than sort), and
    XGBoost's own model file is read by its `version`. Models with one quantile, and any from
    XGBoost 3.4 or later, are unchanged.
- Faster nearest neighbours: the Euclidean distance has a loop of its own in the search
  over the stored points. 0.22's shared metric code had made that search 5 to 8% slower
  (found by rerunning the phone benchmarks); it is now about a quarter faster than 0.21:
  one row against 5,000 points takes 40 µs on a Pixel 7 (55 before 0.22) and 19 µs on an
  iPhone 17 (24). For the k-neighbours and radius models, `LocalOutlierFactor`,
  `NearestNeighbors`, the neighbour transformers, `Isomap` and `LocallyLinearEmbedding`;
  the same bits.
- The web build's size is stated as measured: 885 KB in the bundle, about 350 KB gzipped.
- The phone benchmarks, measured again on 0.22 (Pixel 7, iPhone 17, ONNX Runtime on both):
  the rest is unchanged within the runs' spread. The native library is 1.99 MB per Android
  ABI (1.7 MB before 0.22), just inside the 2 MB target.

Files written for 0.22 and earlier load in 0.23 unchanged. The format gains `schema_version`
6, written only for an XGBoost model with several quantiles exported with XGBoost before 3.4
(`sorted_quantiles`); every other file is written as before and loads in the runtimes it
did. learnkit-export 0.23.0 has changes of its own: typed and annotated API, `None` as a
missing value on pandas 2, and that field.

## 0.22.0

Every option: the settings of the models 0.21 ran that it refused now run too, and
no refusal is left that a later release would lift. Each refusal now gives a reason
(`ExportError.reason`), and none is `not_yet` (#123 to #139).

Files written for 0.21 load in 0.22.0. The schema version is now 5, but only a file that
uses one of 0.22's new options is written as version 5 (character n-grams, `strip_accents`,
`fit_dtype`, boolean labels, and the new optional fields named below); older runtimes
refuse those, as they would compute something else. Every other file keeps its version and
still loads in older runtimes. learnkit-export 0.22.0 exports everything below; its
`ExportError` now needs `reason=` when constructed.

### Exporting and API

- Every `ExportError` (and `UnsupportedStepError`) has a `reason`, one of
  `learnkit_export.errors.REASONS`: `python_code`, `random`, `training_only`,
  `not_recorded`, `unmatchable`, `limit`, `invalid` or `not_yet`, so a program
  can tell a refusal that will stay from one a later release lifts. The
  supported-models page lists what the exporter refuses for good and, from a
  list a test keeps in step with the exporter, what isn't supported yet.
  `ExportError` now needs `reason=` when constructed. By the end of 0.22 no
  refusal is `not_yet` (the reason stays, so code checking for it keeps
  working), and a test keeps it that way.
- Booleans. A classifier fitted on boolean labels exports: `classes` is
  `[false, true]` and `predict` gives `true` and `false` (`ClassLabel` now
  includes `boolean`). Such a file is `schema_version` 5, because older
  runtimes would read the labels as 0 and 1. Rows may hold `true` and `false`
  in number features, read as 1 and 0 as numpy reads them, so a boolean
  column, and an encoder fitted on one (its categories are written as 0 and
  1), takes either (`FeatureValue` now includes `boolean`).
- A classifier fitted on one class exports as the `DummyClassifier` it amounts
  to: `predict` gives the class, and `predict_proba` is 1 where scikit-learn's
  is one column of 1. `OneVsRestClassifier` and `OutputCodeClassifier` members
  whose column was constant in training export too, as a `DummyClassifier`
  with a new optional `decision` field (`schema_version` 5).
- `predict_log_proba` is derived only where the file lists `predict_proba`, as
  `inspectModel` already assumed.

### Text

- Text vectorizers (`CountVectorizer`, `TfidfVectorizer`, `HashingVectorizer`) with
  `analyzer="char"` or `"char_wb"`: character n-grams, after lowercasing and with runs of
  whitespace collapsed as scikit-learn does, by the Unicode version of the exporting Python.
  Such a file is `schema_version` 5, which older runtimes refuse (they would split it into
  words); every other file keeps its version.
- Text vectorizers with `strip_accents="unicode"` or `"ascii"`, with either analyzer, from
  Unicode decomposition tables per Unicode version (as for lowercasing). Also
  `schema_version` 5.
- Other `token_pattern`s: any in a subset of Python's `re` (literals, `.`, `\w` `\d` `\s`
  and their negations, sets with ranges, groups with at most one capturing, whose text is
  then the token as in `re.findall`, lookaheads and fixed-width lookbehinds, `\b` `\B` `^`
  `$` `\A` `\Z`, greedy and lazy repeats, alternatives), matched as `re.findall` does, by
  the Unicode version of the exporting Python (`\d` has a table of its own now). The
  runtime's matcher remembers the states that failed, so a pattern that backtracks a lot in
  Python stays quick. Backreferences, inline flags but a leading `(?u)`, atomic groups and
  possessive repeats are refused by name, on both sides (two capturing groups, which
  scikit-learn refuses, as `invalid`). Older runtimes refuse these patterns by name, so the
  file keeps its `schema_version`.
- Text and dictionary vectorizers with `dtype=np.float32`
  (`CountVectorizer`, `TfidfVectorizer`, `HashingVectorizer`,
  `FeatureHasher`, `DictVectorizer`), and `TfidfTransformer` fitted on
  float32 counts: the outputs are rounded to float32 where scikit-learn
  stores them (TF-IDF's norms sum in double and square in float32, as
  scikit-learn does), with `"fit_dtype": "float32"`. `float16` is refused as
  `unmatchable`.
- `DictVectorizer` values that are lists of strings, each string counted as
  scikit-learn counts it. A key the sample gives lists is a `"hashed"`
  feature, which takes a list in the app; an optional hashed feature is new,
  so older runtimes refuse such a file.

### XGBoost, LightGBM and CatBoost

- Rankers: `XGBRanker`, `LGBMRanker` and `CatBoostRanker` (every ranking objective and loss
  their libraries fit). `predict` is the raw score, one per row; the file's task is
  `regression`, without `score`, which for a ranker is a ranking metric over query groups.
  CatBoost's own JSON with a ranking loss loads as a `CatBoostRanker`.
- XGBoost through the wrapper: `booster="gblinear"` (XGBoost's float32 sum, feature by feature;
  no `apply`), `XGBClassifier` with `binary:logitraw`, `binary:hinge` and `multi:softmax`
  (their `predict_proba` as the wrapper gives it, behind a new optional `probabilities` field
  for the last two), and `XGBRegressor` with several quantiles (`reg:quantileerror`) and
  `survival:cox`. XGBoost's own `gblinear` files load too.
- XGBoost's `missing`: a model fitted with `missing=-999.0` or `0.0` treats
  that value in a row as missing, compared in float32 as XGBoost does (a new
  optional `missing` field, `schema_version` 5). An infinite `missing` is
  refused (`limit`): the file holds no infinities.
- CatBoost: a classifier's probability threshold (`set_probability_threshold`, a
  new optional `probability_threshold` field; such a file is `schema_version` 5,
  as an older runtime would predict at 0.5), also from CatBoost's own JSON, and
  `CatBoostRegressor` with `RMSEWithUncertainty` (`predict` gives the mean and
  the variance; no `score`). Text and embedding features stay refused: CatBoost
  saves those models only in its binary format, and the message now says so.
- More CatBoost losses: `Focal`, `MultiLogloss` and `MultiCrossEntropy`
  (multilabel: a probability per label, `predict` 1 where the raw score is
  positive), and the regressors' `Cox`, `SurvivalAft`, `RMSPE` and
  `MultiRMSEWithMissingValues`. A custom objective is refused as
  `python_code`.
- XGBoost and LightGBM models fitted on pandas categorical columns may come
  after other steps, such as a `ColumnTransformer` with pandas output that
  scales the numbers and passes the category columns through: the step that
  codes the categories goes right before the booster. The files use no new
  fields, so runtimes from 0.20 on run them too.

### Fitted on other data

- Models fitted on a sparse matrix export, such as an SVM or k-neighbours
  model after a `TfidfVectorizer`: the kernel SVMs, the k-neighbours and
  radius models, `LocalOutlierFactor`, `NearestNeighbors`, the neighbour
  transformers, `Isomap`, `KernelPCA` and `Nystroem`. Their stored points
  are written densely, and they match within the parity tolerance, as
  when fitted on dense data.
- Models fitted on float32 data export: k-means and the other clusterers,
  the linear models and GLMs, the MLPs, PCA and the other decompositions,
  the mixtures, LDA and QDA, the neighbour models. Where scikit-learn then
  computes in float32, the step carries `"fit_dtype": "float32"` and the
  sample (scored on the rows as float32) is held to float32's precision,
  `1e-5`, instead of `1e-9`; such a file is `schema_version` 5. The runtime
  still computes in float64. The neighbour models need no mark: scikit-learn
  measures their distances in float64. Still refused: `PowerTransformer`,
  `IsotonicRegression` and a neighbour regressor with float32 targets.

### More models and options

- `TransformedTargetRegressor` with several targets: the regressor predicts
  one value per target, and each inverse operation's value may be one per
  target (a new optional `targets` field; older runtimes refuse the file).
- `TransformedTargetRegressor` with any transformer that has an
  `inverse_transform` the runtime runs (`PowerTransformer`,
  `QuantileTransformer`, `PCA`, a `Pipeline` of them, ...): a new optional
  `transformer` field holds its steps, run backwards on the predictions
  (`schema_version` 5).
- `GradientBoostingClassifier` and `GradientBoostingRegressor` with an
  estimator or a `Pipeline` as `init`: the estimator is nested in the
  step as `init_estimator`, with the loss's link (`init_link`), and runs on
  float32 rows as in scikit-learn, so the file is held to float32's
  precision. Older runtimes refuse it.
- `CalibratedClassifierCV(method="temperature")` with a fold that lacked a
  class is refused as `invalid`, not `not_yet`: scikit-learn's own
  `predict_proba` then has fewer columns than classes.
- More models with several outputs: the k-neighbours and radius regressors
  fitted on several targets (a copy per target), `DummyClassifier` fitted on
  several columns or on a sparse `y` (a copy per output), and
  `BaggingRegressor` fitted on several targets (a new optional `targets`
  field, `schema_version` 5). A multiclass-multioutput `MLPClassifier`, which
  scikit-learn can't fit, is now refused as `invalid`.
- Every metric scikit-learn's neighbour searches take: `sqeuclidean`,
  `nan_euclidean` (missing values in the rows and the points), `correlation`,
  `braycurtis`, `canberra`, `hamming`, the boolean metrics (`jaccard`,
  `dice`, `rogerstanimoto`, `russellrao`, `sokalmichener`, `sokalsneath`,
  `yule`), `precomputed` (a row is its distances to the training points),
  Minkowski with weights (`metric_params={"w": ...}`, a new optional `w`
  field, `schema_version` 5) or `p` below 1, and a `DistanceMetric` object.
  For the k-neighbours and radius models, `LocalOutlierFactor`,
  `NearestNeighbors`, the neighbour transformers and Isomap; `KernelDensity`
  takes the ones its trees do. The formulas are shared (`cpp/Metrics.h`).
- Kernels: `chi2` and `additive_chi2` for `Nystroem` and `KernelRidge`,
  `Nystroem`'s `kernel_params` (a named kernel in `KernelRidge` ignores them,
  as in scikit-learn), `PairwiseKernel` in the Gaussian processes, and
  `GaussianProcessClassifier(multi_class="one_vs_one")`, written as a
  `OneVsOneClassifier` of its binary models (`predict` only, as in
  scikit-learn). A `CompoundKernel` (which no Gaussian process can be fitted
  on) is refused as `invalid`, and a kernel class of your own as
  `python_code`.
- A `RadiusNeighborsClassifier` whose `outlier_label` isn't one of its classes
  now also exports with several outputs (each output's classes end with its
  label) and inside the ensembles that read its `predict_proba`, which is a
  row of zeros for such a row as in scikit-learn (new optional
  `outlier_zeros` and, for a stacking member read through `predict`,
  `outlier_value`; `schema_version` 5). Hard voting on one is refused as
  `invalid`, since scikit-learn can't decode its label either.
- `RadiusNeighborsClassifier` with an `outlier_label` that isn't one of its
  classes: the label joins `output.classes`, and the file has no
  `predict_proba` (scikit-learn's gives that row zeros).
- Gaussian processes with `Matern` of any `nu` up to 100, through the
  runtime's own modified Bessel function (within 1e-11 of scipy's).
- The neighbour models, `LocalOutlierFactor`, `NearestNeighbors` and
  `KernelDensity` with the metrics `seuclidean` (`V`), `mahalanobis` (`VI`,
  or `V` inverted by the exporter) and `haversine`.
- `MissingIndicator` on string columns, with NaN or a string as
  `missing_values`.
- `PCA` and `FactorAnalysis` at the end of a model of transformers get
  `score_samples` and `score` (the Gaussian log-likelihood and its mean),
  from a new optional `score_samples` field (older runtimes ignore it).
- `FunctionTransformer` with `np.arcsin`, `np.arccos`, `np.arccosh`,
  `np.arctanh`, `np.reciprocal`, `np.positive`, `np.fabs`, `np.deg2rad` /
  `np.radians`, `np.rad2deg` / `np.degrees`, and scipy's `expit` and
  `logit`.
- Sparse coding with `transform_algorithm="lasso_cd"` stays refused, with a
  clearer reason: scikit-learn's coordinate descent stops well short of the
  lasso solution by rules that changed in each of 1.8, 1.9 and 1.10.

### Docs and tooling

- The file format's step reference is a page per family (`docs/format/`), each step with
  a heading and its fields (#122).
- Docs site: the search box fits on phones and keeps its colours when focused (#129).
- CI runs the sanitizers and the fuzzers side by side (#130); the C++ and exporter tests
  are a file per area (#119, #120); compatibility files from learnkit-export 0.21.0 (#121).

## 0.21.0

CatBoost models run on the phone (#110), tree models and calls are 2 to 4
times faster (#109), and the benchmarks are measured again on phones, with
ONNX Runtime on iOS as well as Android (#113).

The file format is unchanged: files written for 0.20 load in 0.21.0. Files
with a CatBoost step need 0.21.0; older runtimes refuse them by name.
learnkit-export 0.21.0 exports CatBoost models.

- CatBoost: `CatBoostClassifier` and `CatBoostRegressor` export and run,
  alone or as a pipeline's final step, with `predict`, `predict_proba`,
  `predict_log_proba`, `decision_function` (the raw scores) and `apply`
  (symmetric trees). Raw scores match CatBoost bit for bit. Symmetric,
  `Depthwise` and `Lossguide` trees; `Logloss`, `CrossEntropy`, `MultiClass`
  and `MultiClassOneVsAll`; the regression losses, `Poisson`, `Tweedie`,
  `MultiRMSE` and `MultiQuantile`; missing values with `nan_mode` `Min` and
  `Max`. Categorical features are strings in the app, hashed as CatBoost
  hashes them (CityHash64), with one-hot splits and the CTR types
  (`Borders`, `Buckets`, `BinarizedTargetMeanValue`, `Counter`; GPU
  training's `FloatTargetMeanValue` and `FeatureFreq` are read by the same
  formulas, but no fixture covers them), feature combinations included; a category the
  model never saw is scored as CatBoost scores it. Not supported, and
  refused by the exporter: text and embedding features, ranking and
  uncertainty losses, a probability threshold other than 0.5. The parity
  fixtures come from CatBoost 1.2.
- `loadModel` and the other loaders take CatBoost's own JSON model
  (`save_model(path, format="json")`), as they take XGBoost's and
  LightGBM's files; `inspectModel` reads it too.
- `iterationRange` works for CatBoost models, as CatBoost's `ntree_start`
  and `ntree_end`.
- The loader keeps the text of a parity sample's category strings that no
  step lists, so `selfTest` can pass them to a step that reads text.

Faster, with the same outputs bit for bit (measured on the iOS simulator, the
Android emulator and Chrome, then on a Pixel 7 and an iPhone 17; see
`benchmark/README.md`). On the phones, 10,000 rows through the churn
pipeline take 26 ms async on the Pixel 7 (52 ms in v0.8) and 6.6 ms on the
iPhone, now faster than ONNX Runtime on both (47 ms and 20 ms).

- Tree models are 2.5 to 4.5 times faster per row: random forests, extra
  trees, gradient boosting, histogram gradient boosting, isolation forests,
  LightGBM (about 3 times) and XGBoost. Trees with numeric splits are walked
  16 at a time with no branch on the value, so their memory reads overlap.
  10,000 rows through the churn pipeline: 53 ms to 16 ms sync, 16 ms to 5 ms
  async.
- A call costs about half what it did: 1.6 µs to 0.8 µs for one row object
  through a small model, 1.2 µs to 0.5 µs for a `Float64Array` row. The
  bindings look up a typed array's property names and the `Float64Array`
  constructor once per method, not on every call, and read a
  `Float64Array` input once; `LearnkitModel` keeps each native method it
  has used and no longer asks the native model whether it is disposed
  before every call.
- Small models and preprocessing chains are 1.3 to 1.8 times faster per row
  in a batch: the check every value passes (finite, in float32's range) is
  inline.
- Ensembles of small members (AdaBoost, voting, calibration) are 2 to 3
  times faster: a nested pipeline's row buffers are on the stack.
- Packed (base64) files load faster: the 50 MB neighbours model in 54 ms
  from 62 ms on the simulator, and 99 ms from 230 ms in Chrome.
- The benchmark app measures what it never had: one model from each family
  added since v0.8, what a call costs, JSON against packed JSON against
  binary files, and swapping a model in while the old one answers. A web
  benchmark (`benchmark/web/run.mjs`) runs the same measures in Chrome.
- Native code is 1.7 MB per Android ABI in the benchmark app (859 KB in
  v0.8; about 760 KB compressed): the steps added since v0.8 account for
  it. The size target set in v0.1, 500 KB, is restated as under 2 MB.
- The benchmark app runs ONNX Runtime on iOS as well as Android: it takes
  the `onnxruntime-c` framework from Microsoft's NuGet package, since the
  CocoaPod's own host fails its TLS check, and patches
  onnxruntime-react-native's iOS module for the New Architecture.

Docs:

- A support policy, on the installation page (#112): the two latest React
  Native minors (0.88 and 0.89 today), and scikit-learn releases of the
  last two years (1.6 to 1.10). A new scikit-learn release is added in a
  patch release; dropping one is a minor release. Files keep loading
  either way.
- When to export packed JSON and when a binary file (#111): packed JSON
  can still be imported as an object; a binary file is smaller and faster
  for a large model shipped as an asset.

## 0.20.0

Every model: every scikit-learn estimator that can work on new data now
runs on the device, and a test keeps it that way.

The file format is unchanged: files written for 0.19 load in 0.20.0. Files
with the new steps, a `"hashed"` feature, XGBoost several targets or
multilabel, or LightGBM linear trees need 0.20.0; older runtimes refuse
them by name. learnkit-export 0.20.0 exports the new models and writes the
fields `score` needs (below).

- `score(rows, y, { sampleWeight })` and `scoreAsync`, scikit-learn's
  `score` wherever it has one: accuracy for classifiers, R² for regressors,
  D² for `PoissonRegressor`, `GammaRegressor` and `TweedieRegressor`, minus
  the inertia for k-means, the mean log-likelihood for Gaussian mixtures,
  the total log-density for `KernelDensity`, the log-likelihood for the
  covariance estimators. `y` takes the labels `predict` gives. Also
  `workletScore`, and in the WebAssembly build. `methods` lists `score`;
  files don't, so every file gets it where its model has one, except a GLM
  file written before learnkit-export 0.20 (its new `power` field is
  needed).
- learnkit-export writes `power` for the GLMs, `scoring` for a
  `LogisticRegressionCV` with its own (which then has no `score`), and
  `"native": true` for a tree, forest or neighbours classifier fitted on
  several class columns (scikit-learn scores it as `accuracy_score`, which
  takes only 0/1 columns there).
- The other clusterers with a `predict`: `AffinityPropagation` and
  `MeanShift` (the nearest centre), `Birch` (the nearest subcluster's
  cluster; `transform`, the distance to each subcluster) and
  `BisectingKMeans` (down its bisection tree; `transform`).
- `FeatureHasher` (`input_type` `"dict"`, `"pair"` and `"string"`): a new
  feature type, `"hashed"`, takes its samples, names the model never saw
  included (`{ features: { city: "paris" } }`, or a list of names or
  pairs). learnkit-export's `hashed_feature` names the input of a pipeline
  that starts with one; inside a `ColumnTransformer` it reads a named
  column.
- XGBoost and LightGBM: pandas categorical columns (XGBoost's
  `enable_categorical`, LightGBM's `pandas_categorical`): the exporter puts
  an `OrdinalEncoder` per category column in front, so rows hold the
  category names; an unseen one is an error for XGBoost and missing for
  LightGBM, as each library does. XGBoost with several targets (a tree per
  target, and `multi_strategy="multi_output_tree"`) and multilabel
  `XGBClassifier`s. LightGBM linear trees (`linear_tree=True`).
- `model.numFeatures`: the number of input columns, without building
  `featureNames`. The worklet functions and `kneighbors`, `decisionPath` and
  the staged methods count a `Float64Array`'s rows with it, where they built
  every feature name on each call.
- Every scikit-learn estimator is accounted for: a test walks
  `all_estimators()` on scikit-learn 1.6 to 1.10 and fails on any that is
  neither supported nor listed, with its reason, as won't be supported (13:
  the clusterers and embeddings with no `predict` or `transform` for new
  rows, `KernelCenterer`, `PatchExtractor`). Supported models lists them,
  and exporting one raises `UnsupportedStepError` with the reason.
- A `Float64Array` whose `length` or `byteOffset` has been redefined can no
  longer pass the bounds check by overflowing it.
- The JavaScript engine is told each model's size, so a model dropped
  without `dispose()` is collected as native memory adds up.
- Async calls run on a fixed set of threads (as many as the worker pool's,
  at most 4) and queue for them in order. Each call used to start a thread
  of its own, so many `loadModelAsync` calls at once parsed at once.
- `selfTest` allows XGBoost the float32 steps by which XGBoost's own
  builds differ (the platform's `logf` and `expf`, and the Linux build's
  sums for multi-output trees): two at the row's scale for margins, that
  error carried through the transform for probabilities.

## 0.19.0

Probabilistic models, and binary model files.

The file format is unchanged for JSON files: files written for 0.18 load in
0.19.0. Files with the new steps or the `mahalanobis` method need 0.19.0;
older runtimes refuse them by name. Binary files (`.lkb`) are new and need
0.19.0. learnkit-export 0.19.0 exports the new models, writes binary files,
and fixes the issues listed at the end.

- `GaussianMixture` and `BayesianGaussianMixture` (every
  `covariance_type`): `predict` (the component), `predict_proba` and
  `score_samples`.
- `QuadraticDiscriminantAnalysis`: `predict`, `predict_proba`,
  `predict_log_proba` and `decision_function`.
- `EllipticEnvelope`: `predict`, `decision_function` and `score_samples`.
- `KernelRidge` with the pairwise kernels, one target or several.
- `KernelDensity`, a new task `density`: `score_samples` with every kernel,
  the Euclidean, Manhattan, Chebyshev and Minkowski metrics, and sample
  weights.
- `LabelPropagation` and `LabelSpreading` (`rbf` and `knn` kernels):
  `predict` and `predict_proba`.
- `predict(rows, { returnStd: true })` and `predict(rows, { returnCov:
  true })`, as scikit-learn's `predict(X, return_std=True)` and
  `return_cov=True`: `{ mean, std }` or `{ mean, cov }`, sync, async and in
  worklets (`workletPredict(model, rows, options)`).
- `GaussianProcessRegressor` (one target or several) with `returnStd` and
  `returnCov`, and `GaussianProcessClassifier` (the Laplace approximation;
  two classes or one-vs-rest): `predict` and `predict_proba`. Kernels
  `RBF`, `Matern` (`nu` 0.5, 1.5, 2.5 or infinity), `RationalQuadratic`,
  `ExpSineSquared`, `DotProduct`, `ConstantKernel`, `WhiteKernel`, and
  their sums, products and powers.
- `BayesianRidge` and `ARDRegression`: `returnStd`.
- The covariance estimators, a new task `covariance`: `EmpiricalCovariance`,
  `ShrunkCovariance`, `LedoitWolf`, `OAS`, `MinCovDet`, `GraphicalLasso`
  and `GraphicalLassoCV`, with a new method `mahalanobis` (`EllipticEnvelope`
  has it too).
- With SciPy 1.18, scikit-learn's `GaussianProcessClassifier.predict_proba`
  is wrong from 33 training points up (often NaN): it solves with the whole
  of `L_`, and SciPy's `cholesky(lower=True)` leaves values above the
  diagonal. The runtime uses the lower triangle, and the exporter scores a
  sample on a copy with `L_` cleaned.
- Binary model files (`.lkb`): the document as a JSON header, its lists of
  numbers stored raw after it, each in the narrowest type that holds it
  exactly (int8 to float64). `export(model, "forest.lkb")` or
  `binary=True` writes one, and `to_binary(document)` gives the bytes. They
  load from a file or bytes like any model, with the same bits. A 400-tree
  forest of 2.2 million nodes loads in 69 ms instead of 283 ms (Mac), from a
  file 13% smaller. `inspectModel*` reads their header. Runtimes before 0.19
  refuse them. JSON files are unchanged. A file's raw arrays can't share
  the buffer's bytes (together they take at most its size), so a file can't
  unpack to more than it holds.
- `StandardScaler(with_mean=False)`, `MaxAbsScaler` and
  `RobustScaler(with_centering=False)` after a text vectorizer or a
  `DictVectorizer` are bit-identical again: scikit-learn multiplies a sparse
  matrix's values by `1 / scale_`, where it divides a dense array, and the
  runtime now does the same. `DictVectorizer` files say whether scikit-learn
  gave a sparse matrix (`sparse`); files without it behave as before.
- `selfTest()` allows for an inexact transformer's rounding in the steps
  after it: `Nystroem` with a nearly singular kernel matrix in front of a
  classifier or a scaler no longer fails by a few parts in a billion.
- `KernelDensity`: `selfTest()` leaves out rows far from the data, where
  scikit-learn's tree loses precision (its `score_samples` there is off by
  up to whole units; the runtime gives the exact sum). Files name the tree
  (`tree`).
- learnkit-export:
  - a `GaussianProcessClassifier` inside a wrapper (`OneVsRestClassifier`,
    bagging, stacking, voting, calibration) has its sample scored on the
    cleaned `L_` too, so `selfTest()` passes with SciPy 1.18;
  - `KNNImputer` with more `n_neighbors` than training rows exports a file
    that loads (it takes every row, as scikit-learn does);
  - `IterativeImputer(max_iter=0)` exports;
  - a sample of whole numbers (an integer DataFrame or array) is scored as
    the doubles the app passes: `AdditiveChi2Sampler` and the Gaussian
    mixtures' `score_samples` truncate an integer input in scikit-learn;
  - a pipeline whose steps after a `PolynomialCountSketch` read the rounding
    noise in its always-zero columns (a scaler fitted on it) is refused with
    the reason, where it used to export a file that failed `selfTest()`.

## 0.18.0

Solver-based transforms.

The file format is unchanged: files written for 0.17 load in 0.18.0. Files
with the new steps need 0.18.0; older runtimes refuse them by the step's
name. learnkit-export 0.18.0 exports the new steps, and scores NMF samples
one row at a time.

- `NMF` (`cd` and `mu`, every `beta_loss`) and `MiniBatchNMF`: `transform`
  repeats scikit-learn's solver on each row, and `inverse_transform`.
  scikit-learn's batched NMF transform depends a little on the rows beside
  each one; the runtime gives each row's answer alone, as scikit-learn does
  for a call with that row.
- Sparse coding: `SparseCoder`, `DictionaryLearning` and
  `MiniBatchDictionaryLearning` with `threshold`, `omp`, `lars` and
  `lasso_lars` (`lasso_cd` is refused: its early stop differs between
  scikit-learn versions), `positive_code`, `split_sign`, and
  `inverse_transform`. `SparsePCA` and `MiniBatchSparsePCA`.
- `LatentDirichletAllocation`: topics of new documents (its E-step), after
  a `CountVectorizer` or on counts.
- `Isomap`, `LocallyLinearEmbedding`, `KNeighborsTransformer` and
  `RadiusNeighborsTransformer` embed or connect new rows through their
  training points.
- The solver-based transforms match within a new solver tolerance, 1e-6 of
  the row's largest output (docs/model-format.md, "Parity").

## 0.17.0

Closed-form projections.

The file format is unchanged: files written for 0.16 load in 0.17.0. Files
with the new steps need 0.17.0; older runtimes refuse them by the step's
name. learnkit-export 0.17.0 exports the new steps.

- `FastICA`, `FactorAnalysis`, `GaussianRandomProjection`,
  `SparseRandomProjection`, `NeighborhoodComponentsAnalysis` and `PLSSVD`:
  `transform`, and `inverse_transform` for FastICA and the random
  projections. Like `PCA`, they match scikit-learn within the parity
  tolerance (it multiplies through BLAS).
- `LinearDiscriminantAnalysis` (every solver): `predict`, `predict_proba`,
  `predict_log_proba`, `decision_function` and `transform`. Before the final
  step of a pipeline, or in a `ColumnTransformer`, it runs as its
  `transform`.
- `PLSRegression`, `PLSCanonical` and `CCA`: `predict` (one target or
  several) and `transform`.
- `KernelPCA` (`inverse_transform` too, when fitted with
  `fit_inverse_transform`) and `Nystroem`, with the linear, poly, rbf,
  sigmoid, cosine and (`Nystroem`) laplacian kernels.
- The kernel approximations `RBFSampler`, `SkewedChi2Sampler`,
  `AdditiveChi2Sampler` and `PolynomialCountSketch` (its FFT product
  computed as the convolution it is), and `BernoulliRBM`.
- `FeatureAgglomeration` (`transform`, exact, and `inverse_transform`).

## 0.16.0

The rest of preprocessing.

The file format adds `schema_version` 4, used only for a `ColumnTransformer`
with `transformer_weights` (its branches carry a `weight`): apps that load
those files need react-native-learnkit 0.16.0, and a 0.15 runtime refuses
them with a message to upgrade. Every other file is written as before, and
files written for 0.15 load in 0.16.0. Files with the new steps
(`DictVectorizer`, `KNNImputer`, ...) need 0.16.0 too; older runtimes refuse
them by the step's name. learnkit-export 0.16.0 exports the new steps.

- `MissingIndicator` on its own (numeric columns; `features`, `error_on_new`).
- `FunctionTransformer` with an element-wise numpy function each way
  (`np.log1p`, `np.exp`, `np.sqrt` and 22 more), `inverse_transform`
  included. Other functions stay refused: they are Python code.
- Multilabel `RidgeClassifier` and `RidgeClassifierCV`: a 0/1 prediction
  and a decision per label.
- `QuantileTransformer` (`"uniform"` and `"normal"`), `inverse_transform`
  included.
- `SplineTransformer`: every `extrapolation`, uniform and quantile knots,
  `include_bias`, `handle_missing`.
- `IterativeImputer`, with any supported regressor as its estimator
  (`BayesianRidge` by default) and every option but `sample_posterior`,
  which draws at random.
- `KNNImputer` (`weights` `"uniform"` or `"distance"`, `add_indicator`,
  `keep_empty_features`).
- `FeatureUnion`, with `transformer_weights`.
- `apply` on a model whose last step is a `RandomTreesEmbedding` (carried
  over from 0.14): each tree's leaf. The runtime adds the method, so files
  already exported have it too.
- `DictVectorizer`: a model fitted on dicts takes row objects that leave
  keys out (a left-out number is 0, a left-out category sets nothing), as
  scikit-learn's `transform` does. Its keys are the model's new
  `optionalFeatures`. `FeatureHasher` isn't supported yet.
- Fix: a regressor wrapper (`BaggingRegressor`, `AdaBoostRegressor`,
  `VotingRegressor`, `TransformedTargetRegressor`) whose member predicted
  several values wrote past a buffer. The loader now refuses such a member,
  and the exporter refuses a `BaggingRegressor` fitted on several targets.
- Fix: `ClassifierChain(chain_method="predict_log_proba")` loads with
  members whose `predict_log_proba` is `np.log(predict_proba)`
  (`LogisticRegression`, `SVC`, ...), not only those with their own.
- Fix: `RFE` or `RFECV` as the last step is exported as its kept columns and
  its fitted estimator; the file didn't load before.
- Fix: a `MultiOutputClassifier` or `ClassifierChain` fitted on one target
  column loads.
- Fix: `PowerTransformer` and the neighbours regressors fitted on float32
  data (or a float32 target) are refused, as other float32 fits are:
  scikit-learn computes them in float32. `MultiOutputRegressor` of
  `IsotonicRegression` gets an error message rather than a crash.
- Fix: a `ColumnTransformer` with `transformer_weights` was exported without
  its weights, so the app's outputs were unweighted. Its branches now carry
  a `weight`, in a file of `schema_version` 4, which needs
  react-native-learnkit 0.16 (a 0.15 runtime refuses it with a message to
  upgrade). Other files are written as before.

## 0.15.0

Multi-output and multilabel classification.

The file format adds `schema_version` 3, used only for the new
multi-output classifiers (`output.classes` a list per output): apps that
load those files need react-native-learnkit 0.15.0, and a 0.14 runtime
refuses them with a message to upgrade. Every other file is written as
before, and files written for 0.14 load in 0.15.0. learnkit-export 0.15.0
exports the new models and takes a `target_encoder`.

- Classifiers with several outputs: `MultiOutputClassifier` with any
  supported classifier, and decision trees, random forests, extra trees and
  k-neighbours classifiers fitted on several class columns. `predict` gives
  a label per output (`model.predict<string[]>(rows)`), `predictProba` each
  output's probabilities side by side, and `outputClasses` (native, web and
  worklets) each output's classes; `targets` is the number of outputs.
- `ClassifierChain` (every `chain_method`; `predict`, `predict_proba`,
  `predict_log_proba`, `decision_function`) and `RegressorChain`: each
  estimator also reads the earlier ones' values, in the chain's order.
- Multilabel `OneVsRestClassifier` and `MLPClassifier` (fitted on a 0/1
  indicator per label): `predict` gives 0 or 1 per label, `predict_proba`
  each label's probability.
- `OutputCodeClassifier`: `predict`, the class whose code is nearest the
  members' scores.
- learnkit-export: `export(..., target_encoder=...)` takes the
  `LabelEncoder`, `LabelBinarizer` or `MultiLabelBinarizer` that encoded
  `y`, so the app gets the original labels. A label indicator's names go
  in the new `output.names`, read as `outputNames` (native, web, worklets).

## 0.14.0

The remaining ensembles and classic classifiers.

Files written for 0.13 load in 0.14.0: the format is unchanged, with new
step kinds only. learnkit-export 0.14.0 exports the new models.

- AdaBoost: `AdaBoostClassifier` (SAMME; `predict`, `predict_proba`,
  `decision_function`, `predict_log_proba`, and `staged_predict`,
  `staged_predict_proba`, `staged_decision_function`) and
  `AdaBoostRegressor` (the weighted median; `predict`, `staged_predict`).
- Bagging: `BaggingClassifier` and `BaggingRegressor` with any supported
  member, `max_samples`, `max_features` and `bootstrap_features`. Members
  read their own column subsets, and a classifier member that missed a
  class in its draw is combined as scikit-learn combines it
  (`predict_proba`, `predict_log_proba` through `logaddexp`,
  `decision_function`).
- `RandomTreesEmbedding`: `transform`, each tree's leaf one-hot encoded,
  written as a sparse row into the next step (a linear model or naive
  Bayes reads it as it is). Not `apply` yet.
- `CategoricalNB` (`predict`, `predict_proba`, `predict_log_proba`), and
  `predict_joint_log_proba` (`predictJointLogProba`, with `One`, `Async` and
  a worklet form) for every naive Bayes model, after any other steps.
  Like `predict_log_proba`, files don't list it, so files from earlier
  exporters get it too.
- `NearestCentroid`: `predict` for both metrics, and `predict_proba`,
  `predict_log_proba` and `decision_function` for the Euclidean one,
  with `shrink_threshold` and any `priors`.
- `IsotonicRegression` on its own: `predict` and `transform`, with every
  `out_of_bounds`.
- An error a model's final step raises for a row now names the row
  (`row 3: ...`), as the other steps' errors do.

## 0.13.1

A fix to the exporter; the runtime is unchanged. Files written for 0.13.0
load in 0.13.1, and learnkit-export 0.13.1 is needed only for the models
below.

- Fix: `FixedThresholdClassifier` and `TunedThresholdClassifierCV` around a
  pipeline that reads string columns (an encoder or a `ColumnTransformer`)
  exported only with an error saying the column must be a number. The
  exporter now reads those columns through the threshold step, as it does
  for the other wrappers.

## 0.13.0

What training code hands you: export the object `fit` gave you (a
search, a frozen or self-trained model, a threshold classifier) as it is,
without digging out the model inside.

Upgrading:

- The file format is unchanged: files written for 0.12 load in 0.13.
  Files with the threshold classifiers, temperature calibration or the
  single `ExtraTree*` models need this runtime.
- learnkit-export 0.13.0 has changes of its own: the models above.

- **What training code hands you.** The exporter takes these as they are:
  - `GridSearchCV`, `RandomizedSearchCV`, `HalvingGridSearchCV` and
    `HalvingRandomSearchCV`, written as their `best_estimator_`;
  - `FrozenEstimator` and `SelfTrainingClassifier`, written as the model
    they wrap, anywhere in a pipeline.
- `FixedThresholdClassifier` and `TunedThresholdClassifierCV`: a binary
  classifier with its own decision threshold, on `predict_proba` or
  `decision_function`, with any `pos_label`.
- `CalibratedClassifierCV(method="temperature")` (scikit-learn 1.8 and
  later).
- `ExtraTreeClassifier` and `ExtraTreeRegressor`, the single trees, with
  `apply` and `decision_path`.

## 0.12.0

The whole linear family: every linear model in scikit-learn now exports
and runs, along with the GLMs, `SGDOneClassSVM`, `RANSACRegressor` and the
Dummy baselines. It is the first release on the road to 0.20, which aims
to run every scikit-learn estimator that works on new data.

Upgrading:

- The file format is unchanged: files written for 0.11 load in 0.12.
  Files with the new steps need this runtime; earlier runtimes refuse
  them by name.
- learnkit-export 0.12.0 has changes of its own: the new models, and the
  two refusals at the end of this list.

- **The whole linear family.** Every linear model in scikit-learn exports
  and runs:
  - the cross-validated forms (`RidgeCV`, `LassoCV`, `ElasticNetCV`,
    `LogisticRegressionCV`, `RidgeClassifierCV`, `LarsCV`, `LassoLarsCV`,
    `LassoLarsIC`, `OrthogonalMatchingPursuitCV`);
  - the other solvers (`Lars`, `LassoLars`, `OrthogonalMatchingPursuit`,
    `HuberRegressor`, `QuantileRegressor`, `TheilSenRegressor`,
    `ARDRegression`, `BayesianRidge`);
  - `RidgeClassifier`, `Perceptron`, `LinearSVR` and the multi-task models
    (`MultiTaskLasso`, `MultiTaskElasticNet` and their CV forms);
  - `PassiveAggressiveClassifier` and `PassiveAggressiveRegressor`, from
    scikit-learn 1.6 to 1.9 (1.10 removed them).
- The GLMs, `PoissonRegressor`, `GammaRegressor` and `TweedieRegressor`:
  a linear step with a `link` (`"log"` or `"identity"`).
- `SGDOneClassSVM` for anomaly detection: `predict`, `decision_function`,
  `score_samples`.
- `RANSACRegressor`, written as its fitted `estimator_`.
- `DummyClassifier` (`"most_frequent"`, `"prior"`, `"constant"`) and
  `DummyRegressor`, for baselines. The exporter refuses the random
  strategies.
- The exporter refuses two more models the runtime can't load, where it
  wrote a file that failed in the app: a classifier fitted on one class, and
  a `sample` with a string in a column the model reads as a number
  (number-like strings, or the string columns of a Dummy model).

## 0.11.0

Every method: models now offer the rest of what scikit-learn offers on
the supported models, so code ported from Python finds the method it
calls. The runtime adds the new methods from a model's final step, so
files written by any earlier exporter get them too.

Upgrading:

- The file format is unchanged: files written for 0.10 load in 0.11, and
  CI now loads files from every released exporter. A `NearestNeighbors`
  file (a new step) needs this runtime.
- **Re-export `OneVsRestClassifier` models fitted with scikit-learn 1.6
  or 1.7** to get the fix for tied classes (below): the exporter writes
  the fields the runtime needs to follow those versions.
- learnkit-export 0.11.0 has changes of its own: `NearestNeighbors`,
  `PCA`'s `mean` for `inverse_transform`, and the exporter fixes below.

- `predictLogProba` (and `predictLogProbaOne`, `predictLogProbaAsync`,
  `workletPredictLogProba`): scikit-learn's `predict_log_proba`, on every
  model where scikit-learn has it, with scikit-learn's formula: the log of
  `predict_proba` (`-Infinity` for a probability of 0), or for naive Bayes
  the joint log likelihood minus its log-sum-exp. Files don't list it (the
  runtime adds it from the final step, so files from any exporter get it,
  and files stay readable by older runtimes); `model.methods` and
  `inspectModel` do. CI checks it against scikit-learn on the 61 fixtures
  that have it (`test/fixtures/*.expected.json`), on iOS, Android, the web
  and in a worklet.
- `inverseTransform` (and `inverseTransformOne`, `inverseTransformAsync`,
  `workletInverseTransform`): scikit-learn's `inverse_transform`, for a
  pipeline of transformers that all have one: the scalers,
  `PowerTransformer`, `KBinsDiscretizer`, `PCA`, `IncrementalPCA`,
  `TruncatedSVD`, the feature selectors, `OneHotEncoder` and
  `OrdinalEncoder` (without infrequent categories) and `SimpleImputer` (with
  `add_indicator`). It takes rows of `transform` output and gives row
  objects keyed by feature name, category strings included, or a
  `Float64Array` for a `Float64Array`. Each step's inverse is
  scikit-learn's, refusing what scikit-learn's refuses. The runtime adds it
  as it adds `predict_log_proba`, so older files get it, except a `PCA`
  exported before 0.11: the exporter now writes `PCA`'s `mean` (and
  `inverse_scale` when whitened), fields older runtimes ignore.
  `inspectModel` leaves it out of `methods`, since it depends on the
  steps' settings. CI checks it against scikit-learn on 27 fixtures.
- `decisionPath` (and `decisionPathOne`, `decisionPathAsync`,
  `workletDecisionPath`): scikit-learn's `decision_path`, for a model whose
  final step is a decision tree, a random forest or extra trees. Per row,
  one array per tree of the node ids the row visits, from the root to its
  leaf, in scikit-learn's numbering, rather than scikit-learn's sparse
  indicator matrix. The runtime adds it as it adds `predict_log_proba`, so
  files from any exporter get it. CI checks it against scikit-learn on 16
  fixtures.
- `kneighbors` (and `kneighborsOne`, `kneighborsAsync`,
  `workletKNeighbors`): scikit-learn's `kneighbors` for
  `KNeighborsClassifier`, `KNeighborsRegressor` and `LocalOutlierFactor`
  (added by the runtime, so files from any exporter get it), as
  `{ distances, indices }`: per row, the `n_neighbors` nearest training
  points, nearest first. CI checks it against scikit-learn on 12 fixtures.
- `NearestNeighbors`, a new step (task `'neighbors'`), whose one method is
  `kneighbors`: similar items, nearest examples. Its files need this
  runtime. Checked on 8 fixtures, every metric, trees and brute force.
- The parity rule for neighbour distances allows for scikit-learn's BLAS
  (Euclidean and cosine distances with brute force), and for points at
  the same distance listed in another order.
- `radiusNeighbors` (and `radiusNeighborsOne`, `radiusNeighborsAsync`,
  `workletRadiusNeighbors`): scikit-learn's `radius_neighbors`, for
  `RadiusNeighborsClassifier`, `RadiusNeighborsRegressor` and
  `NearestNeighbors`, after any preprocessing. Per row, every training
  point within the model's radius, nearest first (as
  `radius_neighbors(X, sort_results=True)`), as `{ distances, indices }`;
  a row may have none. The runtime adds it, so files from any exporter get
  it. Its rows have lengths of their own: natively each is
  `[count, distances, indices]`, packed one after another, so a batch
  costs only its neighbours' memory. CI checks it against scikit-learn on
  12 fixtures.
- `stagedPredict`, `stagedPredictProba` and `stagedDecisionFunction`
  (with `*One`, `*Async` and `worklet*` forms): scikit-learn's
  `staged_predict`, `staged_predict_proba` and `staged_decision_function`
  for `GradientBoosting*` and `HistGradientBoosting*` (the regressors have
  `stagedPredict`), after any preprocessing. Per row, the answer after each
  boosting stage, the last equal to `predict`'s (`predictProba`'s,
  `decisionFunction`'s) to the bit. The runtime adds them, so files from
  any exporter get them. CI checks them against scikit-learn on 15
  fixtures.
- Compatibility in CI: `test/compat` holds model files written by every
  released learnkit-export, 0.1.0 to 0.10.0 (92 models: pipelines with
  category strings, trees, boosting, naive Bayes, anomaly detection,
  ensembles, text, neighbours, SVMs, MLPs, XGBoost and LightGBM, packed
  arrays), and the C++ tests load and parity-check every one
  (`scripts/generate_compat_files.py` writes them, one exporter version at
  a time).

Fixes (from a review of the whole library; each has a test that failed
before):

- Wrong outputs:
  - `TransformedTargetRegressor` with `StandardScaler(with_mean=False)`
    added the target's mean back.
  - `OneVsRestClassifier` from scikit-learn 1.6 or 1.7 picks the last of
    tied classes, and 1.6 gives NaN probabilities for a row summing to 0.
    The exporter now writes `ties` and `zero_sum` for those versions, and
    the runtime follows them. Re-export such a model to get the fix.
  - Sparse rows (the TF-IDF steps) could read stale values left by an
    earlier dense step of a different width.
  - A `SimpleImputer` with a numeric `missing_values` matched a string
    column's values (an unseen category became the most frequent one).
  - Unknown values of numeric categories above 2^53 were encoded as the
    largest category.
  - Under a locale with a decimal comma (an app that calls `setlocale`),
    `metadata` was invalid JSON, and XGBoost and LightGBM model files read
    numbers wrongly.
- Async calls:
  - `dispose()` during a call now waits for the call to finish instead of
    breaking it (class indices instead of labels, or a rejection).
  - `predictAsync(row)` with a single row object rejects as the sync call
    throws, instead of resolving to `[]`.
  - On the web, a Content Security Policy that blocks the worker made
    async calls fail, then hang; they now run on the page.
  - `ready()` now rejects when the WebAssembly module fails to
    instantiate, instead of never settling.
  - Changing `useModel`'s `selfTest` option no longer disposes the model
    that render returns.
  - A call still running when the app reloads no longer destroys its
    promise off the JS thread.
- Checks:
  - `selfTest()` no longer fails good ensembles with k-NN members (they
    pass on their members' tied rows).
  - `sha256: ''` is refused instead of skipping the check.
  - `featureCategories` keys work for feature names outside ASCII.
  - `inspectModel` accepts a file with a UTF-8 byte order mark, as the
    loader does.
- Exporter:
  - It refuses what computes in float32 (a float32 `TfidfVectorizer` or
    `CountVectorizer`, a linear model fitted on float32 data).
  - A float32 sample is read as float64.
  - Boolean columns go in the sample as 0 and 1.
  - A `DataFrame` sample for a model fitted on an array is taken by
    position.
  - It refuses an estimator in the middle of a pipeline, and a column
    read both as text and as categories.
  - A string column a `ColumnTransformer` passes through to an encoder is
    typed as categories, so the file loads.

## 0.10.0

Every platform: the same models, with the same results, on the web.
react-native-web apps (an Expo app's web target, or your own bundler
setup) run the C++ core as WebAssembly behind the same API, with async
calls in a Web Worker.

- The web: on react-native-web (an Expo app's web target, or your own
  bundler setup) the package runs the same C++ core built as WebAssembly
  (about 400 KB, embedded in JavaScript, so bundlers need no `.wasm` setup),
  through the package's `.web.js` files. The API is the same, and
  so are the results: CI runs every parity fixture through the web entry in
  Node and in headless Chrome. `ready()` resolves when the module has
  loaded; the async loaders and the hooks wait for it. On the web there are
  no files (`loadModelFromFile` throws: fetch the model and pass its bytes).
- On the web, `loadModelAsync` (and the hooks) parse the model in a Web
  Worker and the `*Async` methods compute there, so the page stays
  responsive. The page compiles the module once and shares it with the
  worker; a model is loaded on the page too only when a sync method needs
  it.
- The Expo example runs on react-native-web (`npm run web`), with every
  parity fixture checked in the Web Worker and the Messages tab's text
  classifier (about 6 µs a message in Chrome). CI runs it in headless
  Chrome.

Files written for 0.9 load in 0.10 (the format is unchanged:
`schema_version` 2). Nothing changes on iOS or Android. learnkit-export
0.10.0 has no changes of its own: the two packages share a version.

## 0.9.0

Gradient boosting libraries: XGBoost and LightGBM models run on the phone
and match the libraries, exported from a scikit-learn pipeline or loaded
from the files the libraries save. This takes over from
react-native-forest, which won't get new versions; see the
[migration guide](docs/migrating-from-forest.md).

- XGBoost and LightGBM: `XGBClassifier`, `XGBRegressor`, `XGBRFClassifier`,
  `XGBRFRegressor`, `LGBMClassifier` and `LGBMRegressor` run on the phone,
  alone or last in a scikit-learn pipeline, and match the libraries exactly:
  XGBoost's float32 arithmetic is repeated as XGBoost does it. (XGBoost's
  own builds differ by a float32 rounding on DART models, so those match
  within one rounding per tree.) The step
  carries the library's own model (XGBoost's JSON, LightGBM's model text),
  trimmed to what the runtime reads. The evaluator comes from
  react-native-forest. Missing
  values and infinities are taken as the libraries take them, categorical
  splits included; a model trained with early stopping is exported with
  the trees its `predict` uses. The parity fixtures come from XGBoost 3.4
  and LightGBM 4.7.
- `loadModel`, `loadModelFromFile` and the other loaders also take XGBoost
  and LightGBM models as the libraries save them: XGBoost's JSON and UBJSON
  (`.ubj`) and LightGBM's model text, told apart by their first bytes. They
  load as the scikit-learn wrappers would run them, with the libraries' own
  feature names and no parity sample. `inspectModelFile` describes them too.
- XGBoost and LightGBM models also offer `decisionFunction`, the raw scores
  (XGBoost's `output_margin=True`, LightGBM's `raw_score=True`), and `apply`,
  the leaf each tree reaches (XGBoost's `apply`, LightGBM's
  `pred_leaf=True`), exported files and the libraries' own alike.
- The libraries' own files cover every objective react-native-forest ran:
  `reg:linear` (XGBoost 1.x), ranking (`rank:pairwise`, `rank:ndcg`,
  `rank:map`, `lambdarank`, `rank_xendcg`), `survival:cox` and
  `survival:aft` as regressors,
  `binary:logitraw` as a regressor giving the margin, `binary:hinge` and
  `multi:softmax` as classifiers without `predictProba`, several targets
  (multi-quantile regression, sorted as XGBoost sorts them), and XGBoost
  JSON from before 3.0, which writes booleans for `default_left`. Forest's
  51 test models, and one for `survival:aft`, are in `test/library` and
  checked by the C++ tests.
- [Migrating from react-native-forest](docs/migrating-from-forest.md): forest's
  API, method by method, in learnkit's terms. The loaders also take a
  `Uint8Array` of the file's bytes, as forest's did.
- `iterationRange: [begin, end]`, a load option (and a `useModel` /
  `useModelFromFile` option): an XGBoost or LightGBM model keeps only those
  boosting rounds, as XGBoost's `iteration_range`. The parity sample is
  dropped, since it was computed with every round.

Files written for 0.8 load in 0.9 (the format is unchanged:
`schema_version` 1, or 2 with `packed=True`). learnkit-export 0.9.0 adds
the XGBoost and LightGBM steps; its samples for them include the raw
scores and leaves.

## 0.8.0

The rest of the classic models: nearest neighbours, `LocalOutlierFactor`,
kernel SVMs and multi-layer perceptrons run on the phone and match
scikit-learn, and packed arrays keep their large files small and quick to
load. A 50 MB neighbours model loads in 255 ms on a Pixel 7.

- Nearest neighbours: `KNeighborsClassifier`, `KNeighborsRegressor`,
  `RadiusNeighborsClassifier` and `RadiusNeighborsRegressor`, with
  `"uniform"` or `"distance"` weights and the `euclidean`, `manhattan`,
  `chebyshev`, `minkowski` (any `p >= 1`) or `cosine` metric
  (`predict`, and `predict_proba` for the classifiers). The file holds the
  training points and the runtime searches all of them for each row, so a
  call costs about one pass over the training set; export with
  `packed=True` to keep the file small. scikit-learn's own rounding decides
  some answers (two points tied at the k-th place, a point on the radius);
  `selfTest()` skips those rows ([Nearest neighbours](docs/model-format.md#nearest-neighbours)).
- `LocalOutlierFactor` fitted with `novelty=True`: `predict`,
  `score_samples` and `decision_function` for new rows, with the same
  metrics. The exporter refuses `novelty=False`, which scikit-learn can't
  apply to new rows either.
- Kernel SVMs: `SVC` and `NuSVC` (`predict`, `decision_function` in
  `"ovr"` or `"ovo"` shape, `break_ties`, and `predict_proba` with
  `probability=True`), `SVR`, `NuSVR` and `OneClassSVM`, with the
  `linear`, `poly`, `rbf` and `sigmoid` kernels, as scikit-learn's libsvm
  predicts. libsvm's dot products go through BLAS, so the outputs match
  within the parity tolerance rather than bit for bit. `SVC(probability=True)`
  is deprecated in scikit-learn 1.9; `CalibratedClassifierCV(SVC(), ensemble=False)`
  works too.
- Multi-layer perceptrons: `MLPClassifier` (binary and multiclass;
  `predict`, `predict_proba`) and `MLPRegressor` (one or several targets),
  with any hidden activation (`identity`, `logistic`, `tanh`, `relu`).
  Their products go through BLAS in scikit-learn, so they match within the
  parity tolerance. Export with `packed=True` for large networks.
- Packed arrays: `export(..., packed=True)` writes long lists of numbers as
  base64 of their binary values (float64 or int32), inside the JSON. Float
  arrays come out about 45% smaller and load faster: a 4.9 MB TF-IDF
  classifier becomes 2.7 MB and loads in 7.5 ms instead of 9.7 ms on a Mac.
  A list is packed only when that makes it shorter, so tree models change
  little. A file with packed arrays has `schema_version` 2 and needs this
  release; other files keep version 1 and still load in 0.7.
- Faster loading of large files: the JSON parser copies a string up to the
  next quote or backslash at once, and matrices are read without building
  a name for each row. A 50 MB nearest-neighbours model with packed arrays
  (150,000 points of 32 features) loads in 255 ms on a Pixel 7 instead of
  581 ms, and in 42 ms on an iPhone 17; a 9.9 MB forest from a file in
  95 ms.
- Async calls on row objects size their read chunks by how fast rows read,
  instead of reading 2,500 at a time. On a Pixel 7, where a 2,500-row chunk
  had come to take 20–30 ms, the longest JS-thread gap during a call on
  100,000 rows fell from 43 ms to 20 ms (12 ms when idle); the iPhone is
  unchanged at its idle 17 ms.
- Benchmarks: a k-NN classifier and an SVC against ONNX Runtime, and the
  50 MB load ([benchmark/README.md](benchmark/README.md)). On a Pixel 7
  learnkit scores one row 530× (k-NN) and 27× (SVC) faster, and matches
  scikit-learn where ONNX Runtime is off by up to 0.072 and 1.2e-6.
- Known: the native library is 859 KB per Android ABI in the benchmark app
  (with the app's own glue), over the 500 KB target that v0.3 met at
  486 KB. It grew with each release since v0.4.

Files written for 0.7 load in 0.8 (`schema_version` 1). Files exported
with `packed=True` have `schema_version` 2 and need 0.8; without it the
exporter still writes version 1. learnkit-export 0.8.0 adds the new steps
and `packed=True`.

## 0.7.0

Text features: a scikit-learn text classifier (a vectorizer and a linear
model) runs on the phone, splits text as Python does, and matches
scikit-learn. One message takes 23 µs on a Pixel 7 and 8 µs on an
iPhone 17.

- Text: `CountVectorizer` with the word analyzer (`lowercase`,
  `ngram_range`, `stop_words`, `binary`, the default token pattern or
  `r"(?u)\b\w+\b"`), first in a pipeline or on one column of a
  `ColumnTransformer`. A new `"text"` feature type takes a whole document
  as a string: `model.predict([{ text: "Where is my order?" }])`. The runtime
  splits text as Python does, `str.lower()` and `re`'s `\w` included,
  following the Unicode version of the Python that exported the model
  (Python 3.10 to 3.14). `export(..., text_feature=...)` names the input of
  a pipeline fitted on a list of strings.
- Text: `TfidfVectorizer` and `TfidfTransformer` (`norm` l1, l2 or none,
  `use_idf`, `smooth_idf`, `sublinear_tf`).
- Text: `HashingVectorizer` (`n_features` up to 2²⁰, `alternate_sign`,
  `binary`, `norm`), with scikit-learn's MurmurHash3 and its handling of
  colliding terms. A method may return at most 65,536 columns per row, so
  a wide hashing step runs only into a model.
- Sparse rows: a vectorizer's output stays as its nonzero values through
  TF-IDF, the linear models and the discrete naive Bayes models, so a
  message costs the work of its own words. A 50,000-term TF-IDF with
  bigrams and a 20-class logistic regression scores one message in 7 µs on
  an M-series Mac (627 µs written out in full), with the same bits.
- Examples: the Expo app's Messages tab routes support messages with a
  TF-IDF and logistic regression model as you type, and checks its parity
  and its time per message on launch. The benchmark app times a 20,000-term
  text classifier on 1,000 messages.
- Measured: one message through that classifier takes 23 µs on a Pixel 7
  and 8 µs on an iPhone 17 (the v0.7 target was 1 ms), matching
  scikit-learn on all 1,000 messages.
- Found: on the Pixel 7, an async call on 100,000 row objects now holds
  the JS thread for up to 29–44 ms (12 ms when measured for v0.3). v0.3's
  own code measures the same today, so this isn't a change in the library.

The file format is unchanged (`schema_version` 1): files written for 0.6
load in 0.7. A model with a text vectorizer needs 0.7: older runtimes
refuse it by name, and `inspectModelFile` reports the step they lack. The
exporter adds the four vectorizers, `export(..., text_feature=...)`, and
the Unicode version of the exporting Python in a vectorizer's fields.

## 0.6.0

Updating models in the field: an app can download a retrained model, check
that it is the published file and that this version can run it, and swap
it in without ever replacing a good model with a bad one.

- Checking downloaded models: the loaders take `{ sha256 }`, the file's
  expected SHA-256, and refuse a file with any other content before
  parsing it. `learnkit_export.file_sha256(path)` computes it.
- `inspectModelFile(path)` (and `inspectModelFileAsync`): a file's
  versions, task, methods, steps, metadata and size, and whether this
  runtime can run it (`supported`, `problems`, `unsupportedSteps`), without
  loading it. It skips the large arrays, so it is several times cheaper
  than loading (3.7 ms against 15.7 ms for a 4.7 MB forest on a Mac).
- Safe updates: when its path changes, `useModelFromFile` keeps the
  current model in use until the new file has loaded, matched `sha256`
  (a new option) and passed `selfTest()` (if it has a sample; on by
  default, `selfTest: false` to skip). If any of that fails, `error` says
  why and the current model stays.
- **Changed:** `useModel` also keeps the current model while a new
  `source` loads, and if it fails, instead of returning no model in the
  meantime. It takes `{ selfTest: true }` to check new models too.
- Metadata: `export(..., metadata={...})` writes your own fields (a model
  version, the training date, metrics); `model.metadata` reads them. The
  file gains an optional `metadata` object, which older runtimes ignore.
- The Expo example's Updates tab downloads model versions, checks each with
  `inspectModelFileAsync` and its SHA-256, and swaps it in with
  `useModelFromFile`, refusing a tampered file and one that needs a newer
  app.

The file format is unchanged (`schema_version` 1): files written for 0.5
load in 0.6, and files with the new `metadata` field load in 0.5, which
ignores it. The one change in behaviour is `useModel` keeping its current
model while a new source loads (see above).

## 0.5.0

Models built from other models: ensembles, one-vs-rest and one-vs-one,
calibration, target transforms and multi-output regression, with members
that are whole pipelines.

- Ensembles: `VotingClassifier` (soft and hard, with weights),
  `VotingRegressor`, `StackingClassifier` and `StackingRegressor` (any
  `stack_method`, with or without `passthrough`). Their members and a
  stacking model's final estimator can be whole pipelines, ensembles
  included; `transform` gives the members' outputs side by side.
- `OneVsRestClassifier` (single-label) and `CalibratedClassifierCV`
  (`sigmoid` and `isotonic`, one calibrated classifier per fold or one,
  `FrozenEstimator` members too). The exporter writes which member method
  feeds the calibrators, which changed in scikit-learn 1.10, so a file
  doesn't depend on the version that reads it.
- `TransformedTargetRegressor` with a numpy `inverse_func` (`np.expm1`,
  `np.exp`, ...) or a scaler on the target.
- `OneVsOneClassifier` (`predict` and `decision_function`).
- Multi-output regression: `MultiOutputRegressor`, and linear models,
  trees and forests fitted on several targets. `predict` gives an array per
  row (`model.predict<number[]>(rows)` in TypeScript), and the new
  `targets` property says how many. The file gains `output.targets`;
  files without it load as before.

The file format is unchanged (`schema_version` 1): files written for 0.4
load in 0.5. A file that uses one of the new steps needs the 0.5 runtime;
0.4 refuses it by name.

## 0.4.0

More of the pipelines people write: 22 more scikit-learn classes, from
feature selectors to PCA, and a new task, clustering.

- `Binarizer` and `Normalizer` (`"l1"`, `"l2"`, `"max"`).
- `KBinsDiscretizer` (every strategy, ordinal or one-hot), `PolynomialFeatures`
  (including `interaction_only` and a `(min, max)` degree), `PowerTransformer`
  (Yeo-Johnson and Box-Cox) and `TargetEncoder` (binary, multiclass and
  continuous targets, string or number categories).
- `PCA`, `IncrementalPCA` (with or without `whiten`) and `TruncatedSVD`,
  matching scikit-learn within the parity tolerance (it projects through
  BLAS). A pipeline of transformers is exported with `transform` only.
- Clustering: `KMeans` and `MiniBatchKMeans`, a new `clustering` task.
  `predict` gives the cluster number and `transform` the distance to each
  centre, within the parity tolerance (scikit-learn computes both through
  BLAS); a cluster that differs from scikit-learn's must be tied with it.
- Fitted feature selectors: `VarianceThreshold`, `SelectKBest`,
  `SelectPercentile`, `SelectFpr`, `SelectFdr`, `SelectFwe`,
  `GenericUnivariateSelect`, `SelectFromModel`, `RFE`, `RFECV` and
  `SequentialFeatureSelector`, each written as the columns it keeps. As a
  pipeline's first step, a selector's dropped columns are left out of the
  file, so the app doesn't supply them.
- The parity rule says which transforms are exact. `Normalizer` with
  `"l1"` or `"l2"`, `PowerTransformer` and the projections match
  scikit-learn within the tolerance rather than to the bit: numpy's and
  BLAS's order for those sums depends on the machine, and `log1p`/`expm1`
  differ between maths libraries. Every other transform is still
  bit-identical. A transform's tolerance now scales with the size of the
  terms behind it, as an estimator's does.
- `transform` also runs on a final estimator (a clusterer's distances), and
  `featureNamesOut` / `featureTypesOut` describe its columns.
- The loader checks a sample's cluster numbers, as it checks class labels
  (the fuzzer found an out-of-range one reaching the self-test).

The file format's schema version is unchanged (1): files written for 0.3
load in 0.4. A file that uses a step or task new in 0.4 is refused by 0.3
with its usual "not supported" or "must be one of" message, naming it.
learnkit-export 0.4.0 exports every new step, and writes `clustering` as
the task for a final clusterer.

## 0.3.0

Worklets and frame processors: score rows inside a Reanimated gesture
callback or a VisionCamera frame processor, on the worklet's own thread.

- Models in worklets: `model.worklet` is the native model, which a
  Reanimated gesture callback or a VisionCamera frame processor can
  capture, and `workletPredict`, `workletPredictProba`,
  `workletDecisionFunction`, `workletTransform`, `workletScoreSamples` and
  `workletApply` score with it on the worklet's thread, giving what the
  `LearnkitModel` methods give. `LearnkitModel` shapes its outputs with the
  same functions. New docs page: Worklets.
- Async calls on large batches no longer hold the JS thread on Android. On a
  Pixel 7, the longest JS-thread pause during an async call on 100,000 row
  objects fell from 49 ms to 12 ms, and on a 100,000-row `Float64Array`
  from 82 ms to 17 ms (an idle app shows 12 ms; medians of three runs).
  Row objects are read 2,500 at a time, and after about 8 ms of reading the
  call lets the event loop run; results are copied into JavaScript arrays
  with a loop rather than `Array.from`, which Hermes runs slowly on typed
  arrays. 10,000 rows got faster (Pixel 7 61 to 52 ms, iPhone 17 23 to
  18 ms), and one row too (7.3 to 6.1 µs, 4.7 to 4.4 µs); 100,000 row
  objects take longer in all on the Pixel 7 (about 450 ms rather than 320).
- The benchmark app notes where each JS-thread pause falls and counts
  Hermes's garbage collections.
- The Expo example checks the worklet functions on Reanimated's UI runtime
  and a worker runtime on launch, and has two demos: a swipe classifier in
  a gesture callback, and a frame processor that tells where the light is.

The file format is unchanged: files written for 0.2 load in 0.3.
learnkit-export 0.3.0 has no changes of its own: the two packages share a
version.

## 0.2.0

Models from anywhere: load a model from a file, including one the app
downloaded, and trust the loader with files you didn't write.

- `loadModelFromFile(path)`, `loadModelFromFileAsync(path)` and
  `useModelFromFile(path)` load a model from a path or `file://` URI. Native
  code reads and parses the file, so a large or downloaded model's text never
  passes through JavaScript. Other URIs (`content://`, web URLs) are refused
  with a message saying to copy the file first.
- The loader refuses a `schema_version` too large for an integer (it was
  undefined behaviour) and a `OneHotEncoder` block wider than its categories
  use (a few bytes could claim a million output columns).
- The loader is fuzzed in CI: `test/fuzz`, under ASan and UBSan with
  allocations capped at 64 MB.
- Loading is about 4× faster on Android and 3× on iOS. A 9.9 MB forest
  loads from a file in 97 ms on a Pixel 7 (was about 400 ms) and 30 ms on an
  iPhone 17. The JSON parser reads numbers itself, giving the same bits as
  `strtod`; Android's `strtod` was most of the load time. Building the model
  no longer formats a field name for every value it checks.
- Benchmarks on physical phones (Pixel 7, iPhone 17): see
  [`benchmark/README.md`](benchmark/README.md). On the Pixel 7, an async call
  on a very large batch still stalls the JS thread while it reads the input
  (40–120 ms for 100,000 rows).
- learnkit-export 0.2.0 has no changes of its own: the two packages share a
  version. The file format is unchanged (`schema_version` 1), so files
  written for 0.1 load in 0.2.

## 0.1.1

- A model passed into a worklet (react-native-worklets, as used by
  Reanimated and VisionCamera 5) is safe to call there: `dispose()` no
  longer races calls from another thread, and the `*Async` methods, which
  resolve on the JS runtime, throw a clear error in a worklet instead of
  crashing. The JSI tests call one model from two runtimes on two threads,
  also under ThreadSanitizer in CI.
- The minimum React Native version is now 0.88, the oldest version CI
  tests (Expo SDK 58). 0.1.0 declared 0.87 without testing it.
- The README, the docs and both package pages follow the scikit-learn brand
  guidelines: the name is used only to say what the library works with, and
  each carries a notice that the project is not officially associated with
  scikit-learn.

## 0.1.0

The first release of react-native-learnkit and learnkit-export.

- **Steps:** `StandardScaler`, `MinMaxScaler`, `RobustScaler`,
  `MaxAbsScaler`, `SimpleImputer`, `OneHotEncoder`, `OrdinalEncoder`,
  `ColumnTransformer` and `Pipeline`; the linear models
  (`LinearRegression`, `Ridge`, `Lasso`, `ElasticNet`, `LogisticRegression`,
  `SGDClassifier`, `SGDRegressor`, `LinearSVC`); decision trees, random
  forests, extra trees, `GradientBoosting*`, `HistGradientBoosting*` and
  `IsolationForest`, with categorical features; and `GaussianNB`,
  `BernoulliNB`, `MultinomialNB` and `ComplementNB`.
- **Methods:** `predict`, `predictProba`, `decisionFunction`, `transform`,
  `scoreSamples` and `apply`, sync and async, on row objects (strings for
  categories, `null` for missing values) or a `Float64Array`; `selfTest()`
  against the sample exported with the model.
- **Loading:** `loadModel`, `loadModelAsync` and the `useModel` hook, from an
  imported `.lk.json`, a string or an `ArrayBuffer`.
- **Async:** a shared worker pool splits large batches by rows, with results
  bit-identical to sync calls; large arrays of row objects are read in
  chunks.
- **Exporter:** `export` and `build_document` for scikit-learn 1.6 to 1.10,
  with a warning outside that range.
- New Architecture only, React Native 0.87 or later; works in Expo
  development builds.

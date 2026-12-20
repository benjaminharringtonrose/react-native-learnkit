// JSI binding tests, run inside Hermes by jsi_host (see CMakeLists.txt).
//
// Covers both the raw bindings (globalThis.__learnkit) and the TypeScript
// wrapper as compiled to lib/commonjs.
'use strict';

var failures = 0;
var checks = 0;
globalThis.__testFailures = 0;

function check(cond, msg) {
  checks++;
  if (!cond) {
    failures++;
    globalThis.__testFailures = failures;
    print('  FAIL: ' + msg);
  }
}

// The LearnkitError class, once the package is loaded: every error checked
// after that must be an instance.
var LearnkitErrorClass = null;
// The code an error with this message must carry (docs/errors.md), or
// undefined where the message alone doesn't settle it: then any of the three
// kinds a wrong call or a wrong file gives.
function expectedCode(message) {
  if (/model has been disposed/.test(message)) return 'disposed';
  if (/this model has no |is not available in a worklet|and the web has none/.test(message)) return 'no_method';
  if (/the file's SHA-256 is/.test(message)) return 'hash_mismatch';
  if (/cannot (open|read) model file/.test(message)) return 'io';
  if (/is not supported by this version|but this runtime reads up to|has unknown method/.test(message)) return 'unsupported';
  if (/still loading/.test(message)) return 'not_ready';
  if (/failed selfTest/.test(message)) return 'self_test_failed';
  if (/didn't see in fitting/.test(message)) return 'value_error';
  return undefined;
}
// '' when `e` is an error as the library promises them, or what is wrong.
function codeProblem(e, code) {
  var message = String(e && e.message);
  if (message.indexOf('[react-native-learnkit] ') !== 0) return '';  // not the library's (a TypeError from the engine)
  var want = code || expectedCode(message);
  if (typeof e.code !== 'string') return ' (the error has no code)';
  if (want ? e.code !== want : ['bad_input', 'bad_file', 'value_error'].indexOf(e.code) < 0) {
    return ' (code ' + e.code + ', expected ' + (want || 'bad_input, bad_file or value_error') + ')';
  }
  if (LearnkitErrorClass && !(e instanceof LearnkitErrorClass)) return ' (not instanceof LearnkitError)';
  return '';
}

// `code`: the error's code, where expectedCode() can't tell it from the message.
function throws(fn, pattern, msg, code) {
  try {
    fn();
  } catch (e) {
    check(pattern.test(String(e && e.message)), msg + ' (message was: ' + (e && e.message) + ')');
    var problem = codeProblem(e, code);
    if (problem) check(false, msg + problem);
    return;
  }
  check(false, msg + ' (did not throw)');
}

function rejects(promise, pattern, msg, code) {
  return promise.then(
    function () { check(false, msg + ' (did not reject)'); },
    function (e) {
      check(pattern.test(String(e && e.message)), msg + ' (message was: ' + (e && e.message) + ')');
      var problem = codeProblem(e, code);
      if (problem) check(false, msg + problem);
    }
  );
}

function same(a, b) {
  return JSON.stringify(a) === JSON.stringify(b);
}

// Element-wise identity (Object.is: NaN equals NaN, 0 differs from -0).
function sameBits(a, b) {
  if (a.length !== b.length) return false;
  for (var i = 0; i < a.length; i++) {
    if (!Object.is(a[i], b[i])) return false;
  }
  return true;
}

function flatten(rows) {
  var out = [];
  rows.forEach(function (r) { Array.isArray(r) ? out.push.apply(out, r) : out.push(r); });
  return out;
}

// Any nesting of arrays and typed arrays as one flat list; null as NaN.
function flat(x) {
  return Array.prototype.concat.apply([], Array.from(x, function (r) {
    return typeof r === 'number' || r === null ? [r === null ? NaN : r] : flat(r);
  }));
}

var asyncTests = [];
var regressionText = readText(FIXTURES + '/regression_minimal.lk.json');
var classifierText = readText(FIXTURES + '/classifier_with_sample.lk.json');
var classifierDoc = JSON.parse(classifierText);
var sampleRows = classifierDoc.sample.inputs;
var expected = classifierDoc.sample.outputs;
// Generated parity fixtures (scripts/generate_fixtures.py).
var multinomialText = readText(FIXTURES + '/../fixtures/logistic_multinomial.lk.json');
var pipelineText = readText(FIXTURES + '/../fixtures/pipeline_impute_scale_logistic.lk.json');

// The sample rows as a Float64Array in feature order (NaN for null).
function matrixOf(rows, names) {
  var m = new Float64Array(rows.length * names.length);
  rows.forEach(function (row, r) {
    names.forEach(function (n, j) { m[r * names.length + j] = row[n] === null ? NaN : row[n]; });
  });
  return m;
}

// --- Raw bindings -----------------------------------------------------------
(function () {
  print('raw bindings');
  var lk = globalThis.__learnkit;
  check(typeof lk === 'object', '__learnkit installed');
  check(/^\d+\.\d+\.\d+/.test(lk.version), 'version');
  check(lk.schemaVersion === 6, 'schemaVersion: the newest file version this runtime reads');
  check(Array.isArray(lk.supportedSteps), 'supportedSteps');

  var m = lk.loadModel(classifierText);
  check(m.task === 'classification', 'task');
  check(same(m.classes, ['stay', 'churn']), 'classes');
  check(same(m.featureNames, ['tenure_months', 'monthly_spend', 'support_calls']), 'featureNames');
  check(same(m.featureTypes, ['number', 'number', 'number']), 'featureTypes');
  check(same(m.methods, ['predict', 'predict_proba', 'decision_function', 'predict_log_proba', 'score']),
    'methods: the file\'s, then predict_log_proba and score, which scikit-learn has for this model');
  check(same(m.steps, ['SimpleImputer', 'LogisticRegression']), 'steps');
  check(lk.supportedSteps.indexOf('LogisticRegression') >= 0, 'supportedSteps lists the linear models');
  check(m.hasSample === true && m.sklearnVersion === '1.10.0', 'sample, sklearnVersion');
  var keys = Object.keys(m);
  check(m.numFeatures === 3 && m.numFeatures === m.featureNames.length, 'numFeatures');
  ['numFeatures', 'featureNames', 'outputClasses', 'outputNames', 'dispose', 'predict', 'predictProba', 'decisionFunction',
    'predictAsync', 'selfTest', 'selfTestAsync', 'score', 'scoreAsync'].forEach(function (k) { check(keys.indexOf(k) >= 0, 'getPropertyNames lists ' + k); });

  // Methods on row objects and on a Float64Array.
  var matrix = matrixOf(sampleRows, m.featureNames);
  var idx = m.predict(sampleRows);
  check(idx instanceof Float64Array && same(Array.from(idx), [1, 1, 0]), 'predict gives class indices');
  check(sameBits(m.predictProba(sampleRows), flatten(expected.predict_proba)), 'predictProba matches the sample');
  check(sameBits(m.decisionFunction(sampleRows), expected.decision_function), 'decisionFunction matches the sample');
  check(sameBits(m.predictProba(matrix), m.predictProba(sampleRows)), 'Float64Array and row objects: same bits');
  check(sameBits(m.predictProba(matrix.subarray(3)), m.predictProba([sampleRows[1], sampleRows[2]])),
    'Float64Array view with a byteOffset');
  check(m.predict([]).length === 0 && m.predict(new Float64Array(0)).length === 0, 'no rows');
  check(sameBits(m.predictLogProba(sampleRows), Array.from(m.predictProba(sampleRows)).map(Math.log)),
    'predictLogProba is np.log(predict_proba) for LogisticRegression');
  asyncTests.push(m.predictLogProbaAsync(matrix).then(function (p) {
    check(sameBits(p, m.predictLogProba(matrix)), 'predictLogProbaAsync: same bits as sync');
  }));
  var st = m.selfTest();
  check(st.passed === true && st.rows === 3 && st.values === 12 && st.failureCount === 0, 'selfTest');
  check(same(st.methods, ['predict', 'predict_proba', 'decision_function']), 'selfTest methods');

  throws(function () { m.predict([{ tenure_months: 1, monthly_spend: 2 }]); },
    /^\[react-native-learnkit\] row 0 has no 'support_calls' \(use null for a missing value\)/, 'missing key');
  throws(function () { m.predict([{ tenure_months: '1', monthly_spend: 2, support_calls: 0 }]); },
    /'tenure_months' must be a number or null \(got a string\)/, 'string value');
  throws(function () { m.predict(new Float64Array(4)); }, /length 4 is not a multiple of the model's 3 features/,
    'Float64Array length');
  throws(function () { m.predict(new Float32Array(3)); }, /use a Float64Array/, 'Float32Array');
  throws(function () { m.predict({ tenure_months: 1 }); }, /input must be an array of row objects or a Float64Array/,
    'single object');
  throws(function () { m.predict([[1, 2, 3]]); }, /row 0 must be an object keyed by feature name/, 'array row');
  throws(function () { m.predict(); }, /predict requires an input/, 'no input');

  var reg = lk.loadModel(regressionText);
  check(sameBits(reg.predict([{ tenure_months: 18, monthly_spend: 60 }]), [2.25]), 'regression predict');
  throws(function () { reg.predictProba([]); }, /this model has no predict_proba \(it supports: predict, score\)/,
    'unsupported method');
  throws(function () { reg.predict([{ tenure_months: null, monthly_spend: 1 }]); },
    /row 0: 'tenure_months' is missing \(null or NaN\), and step 1 \(LinearRegression\)/, 'missing value');
  throws(function () { reg.selfTest(); }, /has no parity sample/, 'selfTest without a sample');

  var multi = lk.loadModel(multinomialText);
  var multiSt = multi.selfTest();
  check(multiSt.passed && multiSt.rows > 30, 'generated fixture passes selfTest in Hermes');
  var multiRows = JSON.parse(multinomialText).sample.inputs;
  asyncTests.push(multi.predictProbaAsync(multiRows).then(function (p) {
    check(sameBits(p, multi.predictProba(multiRows)), 'predictProbaAsync: same bits as sync');
  }));
  asyncTests.push(multi.decisionFunctionAsync(matrixOf(multiRows, multi.featureNames)).then(function (d) {
    check(sameBits(d, multi.decisionFunction(multiRows)), 'decisionFunctionAsync on a Float64Array');
  }));
  asyncTests.push(m.predictAsync(sampleRows).then(function (p) {
    check(same(Array.from(p), [1, 1, 0]), 'predictAsync');
  }));
  asyncTests.push(lk.loadModel(pipelineText).selfTestAsync().then(function (r) {
    check(r.passed, 'selfTestAsync');
  }));
  asyncTests.push(rejects(m.predictAsync([{}]), /^\[react-native-learnkit\] row 0 has no/,
    'predictAsync rejects bad input instead of throwing'));
  asyncTests.push(rejects(reg.selfTestAsync(), /has no parity sample/, 'selfTestAsync rejects'));
  asyncTests.push(rejects(lk.loadModelAsync(42), /must be a string or an ArrayBuffer/, 'loadModelAsync rejects bad source'));
  throws(function () { m.task = 'x'; }, /^\[react-native-learnkit\] model is read-only/, 'read-only');

  // A Float64Array that lies about its length or offset is refused: the
  // check divides, so no product wraps past it.
  [Math.pow(2, 61) + 3, Math.pow(2, 64), 1e300, Infinity, NaN, -3, 4.5, 6].forEach(function (length) {
    var lying = new Float64Array(3);
    Object.defineProperty(lying, 'length', { value: length });
    throws(function () { m.predict(lying); }, /^\[react-native-learnkit\] Float64Array is out of bounds of its buffer/,
      'a Float64Array claiming length ' + length);
  });
  [Math.pow(2, 64), 32, -8, NaN, 0.5].forEach(function (offset) {
    var lying = new Float64Array(3);
    Object.defineProperty(lying, 'byteOffset', { value: offset });
    throws(function () { m.predict(lying); }, /Float64Array is out of bounds of its buffer/,
      'a Float64Array claiming byteOffset ' + offset);
  });
  var lyingY = new Float64Array(1);
  Object.defineProperty(lyingY, 'length', { value: Math.pow(2, 61) + 1 });
  throws(function () { m.score(matrix.subarray(0, 3), lyingY); }, /y is out of bounds of its buffer/, 'score: a lying y');
  check(m.predict(new Float64Array(new ArrayBuffer(64), 16, 3)).length === 1, 'a Float64Array at an offset in its buffer');

  // Many async calls at once: they queue on a fixed set of threads (a
  // thread each, before 0.20), and every one settles with the sync answer.
  var burstExpected = m.predictProba(matrix);
  var burst = [];
  for (var bi = 0; bi < 300; ++bi) {
    burst.push(bi % 10 === 0 ? lk.loadModelAsync(classifierText).then(function (loaded) { return loaded.predictProbaAsync(matrix); })
      : bi % 10 === 1 ? m.selfTestAsync().then(function (t) { return t.passed ? burstExpected : null; })
        : m.predictProbaAsync(matrix));
  }
  asyncTests.push(Promise.all(burst).then(function (all) {
    check(all.length === 300 && all.every(function (p) { return p !== null && sameBits(p, burstExpected); }),
      '300 async calls at once all settle with the sync bits');
  }));

  var r = lk.loadModel(readBytes(FIXTURES + '/regression_minimal.lk.json'));
  check(r.task === 'regression' && r.classes === undefined, 'ArrayBuffer source, no classes');
  r.dispose();
  check(r.isDisposed === true && r.task === undefined, 'dispose');

  // The collector is told a model's size (its file's), and gets it back on
  // dispose(): to it a host object is otherwise a few bytes.
  if (typeof externalBytes === 'function' && externalBytes() !== undefined) {
    var bigText = readText(FIXTURES + '/../fixtures/random_forest_classifier.lk.json');
    var before = externalBytes();
    var big = lk.loadModel(bigText);
    var held = externalBytes() - before;
    check(held >= bigText.length * 0.9 && held <= bigText.length * 4 + 1024, 'a loaded model counts as its file\'s size to the collector (' + held + ' for ' + bigText.length + ')');
    big.dispose();
    check(externalBytes() - before < bigText.length * 0.1, 'dispose() gives the size back');
  }

  // Packed arrays (schema_version 2) load from text and from a file.
  var packedPath = FIXTURES + '/../fixtures/packed_tfidf_logistic.lk.json';
  var packed = lk.loadModel(readBytes(packedPath));
  var packedTest = packed.selfTest();
  check(packedTest.passed && packedTest.values > 0, 'a packed model passes its selfTest');
  var packedRow = { text: 'where is my order' };
  var fromFile = lk.loadModelFromFile(packedPath);
  check(sameBits(fromFile.predictProba([packedRow]), packed.predictProba([packedRow])), 'a packed model from a file');
  check(lk.inspectModelFile(packedPath).schemaVersion === 2 && lk.inspectModelFile(packedPath).supported,
        'inspectModelFile reads a packed file');
  packed.dispose();
  fromFile.dispose();

  // Binary files (.lkb, 0.19): from bytes and from a file, each method's
  // bits as the JSON file's; inspectModelFile reads the header.
  ['random_forest_classifier', 'gaussian_process_regressor', 'tfidf_logistic'].forEach(function (name) {
    var lkb = FIXTURES + '/../fixtures/' + name + '.lkb';
    var json = lk.loadModel(readText(FIXTURES + '/../fixtures/' + name + '.lk.json'));
    var fromBytes = lk.loadModel(readBytes(lkb));
    var fromPath = lk.loadModelFromFile(lkb);
    var t = fromBytes.selfTest();
    var rows = JSON.parse(readText(FIXTURES + '/../fixtures/' + name + '.lk.json')).sample.inputs;
    var same = json.methods.every(function (method) {
      var fn = method.replace(/_(\w)/g, function (_, c) { return c.toUpperCase(); });
      if (fn === 'inverseTransform' || fn === 'score') return true;
      var a = fromBytes[fn](rows), b = json[fn](rows), c = fromPath[fn](rows);
      return sameBits(a, b) && sameBits(c, b);
    });
    var info = lk.inspectModelFile(lkb);
    check(t.passed && t.values > 0 && same && info.supported && info.task === json.task,
      name + '.lkb: loads from bytes and a file, every method as the JSON file');
  });
  asyncTests.push(lk.loadModelFromFileAsync(FIXTURES + '/../fixtures/kmeans.lkb').then(function (m) {
    check(m.selfTest().passed, 'loadModelFromFileAsync reads a binary file');
  }));
  throws(function () { lk.loadModel(new Uint8Array([76, 75, 66, 50, 0, 0, 0, 0]).buffer); },
    /^\[react-native-learnkit\] binary model file version '2' isn't one this runtime reads/,
    'a later binary version');

  // XGBoost's and LightGBM's own files: UBJSON bytes, LightGBM text, a JSON
  // file. Each predicts as its exported fixture.
  var fx = FIXTURES + '/../fixtures/';
  var iris = new Float64Array([5.1, 3.5, 1.4, 0.2, 6.7, 3.0, 5.2, 2.3]);
  var xgbRef = lk.loadModel(readText(fx + 'xgb_classifier_multiclass.lk.json'));
  var ubj = lk.loadModel(readBytes(fx + 'xgb_classifier_multiclass.model.ubj'));
  check(ubj.task === 'classification' && ubj.classes.length === 3 &&
        sameBits(ubj.predictProba(iris), xgbRef.predictProba(iris)), 'an XGBoost UBJSON model from an ArrayBuffer');
  check(sameBits(ubj.decisionFunction(iris), xgbRef.decisionFunction(iris)) &&
        sameBits(ubj.apply(iris), xgbRef.apply(iris)), 'raw scores and leaves from an XGBoost UBJSON model');
  var diabetes = new Float64Array(10).fill(0.01);
  var lgbmText = lk.loadModel(readText(fx + 'lgbm_regressor.model.txt'));
  check(lgbmText.task === 'regression' &&
        sameBits(lgbmText.predict(diabetes), lk.loadModel(readText(fx + 'lgbm_regressor.lk.json')).predict(diabetes)),
        'LightGBM model text from a string');
  var cancer = new Float64Array(30).fill(1);
  var xgbFile = lk.loadModelFromFile(fx + 'xgb_classifier_binary.model.json');
  check(sameBits(xgbFile.predictProba(cancer),
                 lk.loadModel(readText(fx + 'xgb_classifier_binary.lk.json')).predictProba(cancer)),
        'an XGBoost JSON model from a file');
  throws(function () { xgbFile.selfTest(); }, /has no parity sample/, 'a library model has no sample');

  // CatBoost's own JSON: categorical features are strings in the rows.
  var cbDoc = JSON.parse(readText(fx + 'catboost_categories.lk.json'));
  var cbRef = lk.loadModel(readText(fx + 'catboost_categories.lk.json'));
  var cbFile = lk.loadModel(readText(fx + 'catboost_categories.model.json'));
  var cbRows = cbDoc.sample.inputs;
  check(cbFile.task === 'classification' && same(cbFile.featureNames, cbRef.featureNames) &&
        sameBits(flat(cbFile.predictProba(cbRows)), flat(cbRef.predictProba(cbRows))) &&
        same(cbFile.predict(cbRows), cbRef.predict(cbRows)) &&
        sameBits(flat(cbFile.decisionFunction(cbRows)), flat(cbDoc.sample.outputs.decision_function)),
        'a CatBoost JSON model: string categories, CatBoost\'s raw scores');
  check(cbRef.selfTest().passed, 'an exported CatBoost model passes its self test');
  var cbPart = lk.loadModel(readText(fx + 'catboost_categories.model.json'), undefined, [0, 3]);
  check(!sameBits(flat(cbPart.decisionFunction(cbRows)), flat(cbFile.decisionFunction(cbRows))) && !cbPart.hasSample,
        'iterationRange on a CatBoost model');
  var cbBad = Object.assign({}, cbRows[0]);
  cbBad[cbFile.featureNames[0]] = null;
  throws(function () { cbFile.predict([cbBad]); }, /is missing: it is a categorical feature/,
         'a CatBoost model refuses a missing category');

  // iterationRange: react-native-forest's xgb_iteration_limit, with what
  // XGBoost gave for iteration_range=(0, 5).
  var lib = FIXTURES + '/../library/';
  var limit = JSON.parse(readText(lib + 'xgb_iteration_limit.expected.json'));
  var limitX = new Float64Array(flat(limit.input));
  var limitText = readText(lib + 'xgb_iteration_limit.json');
  var five = lk.loadModel(limitText, undefined, [0, 5]);
  check(sameBits(flat(five.decisionFunction(limitX)), flat(limit.raw)) && five.hasSample === false,
        'iterationRange keeps the rounds asked for');
  check(flat(five.apply(limitX)).length * 12 === flat(lk.loadModel(limitText).apply(limitX)).length * 5,
        'iterationRange: apply reports the rounds kept');
  throws(function () { lk.loadModel(limitText, undefined, [0, 99]); },
         /^\[react-native-learnkit\] iterationRange \[0, 99\] must be whole numbers/, 'iterationRange past the rounds');
  throws(function () { lk.loadModel(limitText, undefined, [1]); }, /takes iterationRange as \[begin, end\]/,
         'iterationRange not a pair');
  throws(function () { lk.loadModel(regressionText, undefined, [0, 1]); }, /is for a model whose final step is XGBoost/,
         'iterationRange on a linear model');
  asyncTests.push(lk.loadModelFromFileAsync(lib + 'xgb_iteration_limit.json', undefined, [0, 5]).then(function (m) {
    check(sameBits(flat(m.decisionFunction(limitX)), flat(limit.raw)), 'iterationRange, from a file in the background');
  }));
  asyncTests.push(rejects(lk.loadModelAsync(limitText, undefined, [3, 2]), /0 <= begin < end/,
                          'iterationRange checked in the background'));

  throws(function () { lk.loadModel(); }, /requires a model source/, 'no source');
  throws(function () { lk.loadModel(42); }, /must be a string or an ArrayBuffer/, 'bad source type');
  throws(function () { lk.loadModel('{"format": "onnx"}'); }, /^\[react-native-learnkit\] not a learnkit model file/,
    'error prefix and message');
  throws(function () { lk.loadModel('{'); }, /^\[react-native-learnkit\] /, 'malformed JSON');

  asyncTests.push(lk.loadModelAsync(regressionText).then(function (am) {
    check(am.task === 'regression', 'loadModelAsync');
  }));
  asyncTests.push(rejects(lk.loadModelAsync('{"format": "learnkit", "schema_version": 9}'),
    /^\[react-native-learnkit\] .*schema_version 9/, 'loadModelAsync rejects with prefix'));

  // Category inputs (M3).
  var churnText = readText(FIXTURES + '/../fixtures/column_transformer_logistic.lk.json');
  var churn = lk.loadModel(churnText);
  check(churn.selfTest().passed, 'ColumnTransformer pipeline passes selfTest in Hermes');
  var types = {};
  churn.featureNames.forEach(function (n, j) { types[n] = churn.featureTypes[j]; });
  check(types.plan === 'category' && types.age === 'number', 'featureTypes');
  check(churn.featureNames.indexOf('user_id') < 0, 'a column the ColumnTransformer drops is not a feature');
  var churnRow = { plan: 'pro', region: 'eu', device: 'ios', tier: 2, age: 40, spend: null, visits: 3 };
  var p1 = churn.predictProba([churnRow]);
  check(p1.length === 2 && Math.abs(p1[0] + p1[1] - 1) < 1e-12, 'string rows');
  var withId = Object.assign({ user_id: 'anything' }, churnRow);
  check(sameBits(churn.predictProba([withId]), p1), 'keys that are not features are ignored');
  var unknownRow = Object.assign({}, churnRow, { plan: 'platinum' });
  check(churn.predict([unknownRow]).length === 1, "an unknown category follows handle_unknown='ignore'");
  throws(function () { churn.predict([Object.assign({}, churnRow, { plan: 3 })]); },
    /row 0: 'plan' must be a string or null \(got a number\)/, 'number for a category feature');
  throws(function () { churn.predict([Object.assign({}, churnRow, { age: '40' })]); },
    /row 0: 'age' must be a number or null \(got a string\)/, 'string for a number feature');
  throws(function () { churn.predict(new Float64Array(churn.featureNames.length)); },
    /this model has category features \('plan'\), which a Float64Array can't hold/, 'Float64Array refused');
  var churnRows = JSON.parse(churnText).sample.inputs;
  asyncTests.push(churn.predictProbaAsync(churnRows).then(function (p) {
    check(sameBits(p, churn.predictProba(churnRows)), 'category rows: async gives the same bits');
  }));
  // Text: a vectorizer reads the string itself. Strings the model hasn't
  // seen get ids in the call's strings, which the vectorizer reads back, on
  // this thread (sync) and on the worker threads (async).
  var textModel = lk.loadModel(readText(FIXTURES + '/../fixtures/count_logistic.lk.json'));
  check(textModel.selfTest().passed, 'CountVectorizer pipeline passes selfTest in Hermes');
  check(same(textModel.featureNames, ['text']) && same(textModel.featureTypes, ['text']), "a 'text' feature");
  var fresh = [{ text: 'REFUND my Money back 😀' }, { text: 'refund MY money BACK 😀!' }, { text: 'Lieferung late ΣΑΣ' },
    { text: '' }, { text: 'zzz' }];
  var freshProba = textModel.predictProba(fresh);
  var k = textModel.classes.length;
  check(sameBits(freshProba.subarray(0, k), freshProba.subarray(k, 2 * k)),
    'new texts: case and punctuation give the same counts');
  check(sameBits(freshProba.subarray(3 * k, 4 * k), freshProba.subarray(4 * k, 5 * k)),
    'an empty text and one of unknown words both count nothing');
  check(!sameBits(freshProba.subarray(0, k), freshProba.subarray(2 * k, 3 * k)), 'different words, different scores');
  var manyTexts = [];
  for (var t = 0; t < 400; t++) manyTexts.push({ text: 'refund ' + t + ' package ' + (t % 7 === 0 ? 'login' : '') });
  asyncTests.push(textModel.predictProbaAsync(manyTexts).then(function (p) {
    check(sameBits(p, textModel.predictProba(manyTexts)), 'new texts: async (worker threads) gives the same bits');
  }));
  throws(function () { textModel.predict([{ text: null }]); },
    /row 0: 'text' is missing \(null or NaN\), and step 0 \(CountVectorizer\) doesn't accept missing values/,
    'a missing text');
  throws(function () { textModel.predict([{ text: 7 }]); }, /row 0: 'text' must be a string or null \(got a number\)/,
    'a number for a text feature');
  throws(function () { textModel.predict(new Float64Array(1)); },
    /this model has text features \('text'\), which a Float64Array can't hold/, 'Float64Array refused for text');
  var hashing = lk.loadModel(readText(FIXTURES + '/../fixtures/hashing_default_tree.lk.json'));
  check(hashing.selfTest().passed, 'HashingVectorizer (2^20 columns) into a tree passes selfTest in Hermes');
  asyncTests.push(hashing.predictProbaAsync(manyTexts).then(function (p) {
    check(sameBits(p, hashing.predictProba(manyTexts)), 'hashing: async gives the same bits as sync');
  }));
  var tfidf = lk.loadModel(readText(FIXTURES + '/../fixtures/tfidf_l1_sublinear_svc.lk.json'));
  check(tfidf.selfTest().passed, 'TfidfVectorizer pipeline passes selfTest in Hermes (sparse rows)');
  asyncTests.push(tfidf.decisionFunctionAsync(manyTexts).then(function (d) {
    check(sameBits(d, tfidf.decisionFunction(manyTexts)), 'TF-IDF: async gives the same bits as sync');
  }));
  var tfidfRows = tfidf.decisionFunction(fresh);
  check(sameBits(tfidfRows.subarray(0, k), tfidfRows.subarray(k, 2 * k)), 'TF-IDF: case and punctuation ignored');
  var counts = lk.loadModel(readText(FIXTURES + '/../fixtures/count_transform.lk.json'));
  var names = counts.featureNamesOut;
  var bigram = names.filter(function (n) { return n.indexOf(' ') > 0; })[0];
  var pair = bigram.split(' ');
  var row = counts.transform([{ text: 'Refund refund REFUND ' + pair[0].toUpperCase() + ' ' + pair[1] }]);
  check(row[names.indexOf('refund')] >= 3 && row[names.indexOf(bigram)] >= 1 && row[names.indexOf(pair[1])] >= 1,
    'transform gives the counts, n-grams included');
  var textCt = lk.loadModel(readText(FIXTURES + '/../fixtures/count_column_transformer.lk.json'));
  check(textCt.selfTest().passed && same(textCt.featureTypes, ['text', 'category', 'number']),
    'text beside other columns in a ColumnTransformer');
  var strict = lk.loadModel(readText(FIXTURES + '/../fixtures/one_hot_encoder_strict.lk.json'));
  check(strict.selfTest().passed, 'OneHotEncoder fixture passes selfTest in Hermes');
  var hgbCat = lk.loadModel(readText(FIXTURES + '/../fixtures/hist_gradient_boosting_categorical.lk.json'));
  check(hgbCat.selfTest().passed && same(hgbCat.steps, ['HistGradientBoostingClassifier']),
    'HistGradientBoosting with categorical features: one step, as in sklearn');
  var nb = lk.loadModel(readText(FIXTURES + '/../fixtures/gaussian_nb.lk.json'));
  check(nb.selfTest().passed, 'GaussianNB passes selfTest in Hermes');

  // Tree models (M2).
  ['hist_gradient_boosting_multiclass', 'gradient_boosting_binary', 'random_forest_missing', 'isolation_forest']
    .forEach(function (name) {
      var text = readText(FIXTURES + '/../fixtures/' + name + '.lk.json');
      var tm = lk.loadModel(text);
      var r = tm.selfTest();
      check(r.passed && r.failureCount === 0, name + ' passes selfTest in Hermes');
      var rows = JSON.parse(text).sample.inputs;
      var sync = tm.predict(rows);
      check(sameBits(tm.predict(matrixOf(rows, tm.featureNames)), sync), name + ': Float64Array, same bits');
      asyncTests.push(tm.predictAsync(rows).then(function (p) {
        check(sameBits(p, sync), name + ': predictAsync, same bits');
      }));
    });
  var iso = lk.loadModel(readText(FIXTURES + '/../fixtures/isolation_forest.lk.json'));
  check(iso.task === 'anomaly_detection' && iso.classes === undefined, 'IsolationForest task');
  var isoRow = {};
  iso.featureNames.forEach(function (n) { isoRow[n] = 0; });
  isoRow[iso.featureNames[0]] = Infinity;
  check(iso.predict([isoRow]).length === 1, 'IsolationForest takes an infinite value, as sklearn does');
  var gb = lk.loadModel(readText(FIXTURES + '/../fixtures/gradient_boosting_binary.lk.json'));
  var gbRow = {};
  gb.featureNames.forEach(function (n) { gbRow[n] = 0; });
  gbRow[gb.featureNames[2]] = null;
  throws(function () { gb.predict([gbRow]); },
    /row 0: '[^']+' is missing \(null or NaN\), and step 0 \(GradientBoostingClassifier\)/, 'GradientBoosting refuses NaN');
  gbRow[gb.featureNames[2]] = 1e39;
  throws(function () { gb.predict([gbRow]); }, /is too large for float32; step 0 \(GradientBoostingClassifier\)/,
    'float32 overflow');
})();

// --- TypeScript wrapper ----------------------------------------------------
(function () {
  print('wrapper');
  var cache = {};
  var stubs = {
    react: { useState: function () { throw new Error('not in a component'); }, useEffect: function () {} },
    'react-native': {
      TurboModuleRegistry: { getEnforcing: function () { throw new Error('native module not expected'); } },
    },
  };
  function req(name) {
    if (stubs[name]) return stubs[name];
    var path = LIB + '/' + name.replace(/^\.\//, '') + '.js';
    if (!cache[path]) cache[path] = evalModule(path, req);
    return cache[path];
  }
  var api = req('./index');
  LearnkitErrorClass = api.LearnkitError;
  // docs/quick-start.md quotes these outputs of the example app's churn model:
  // a retrained model fails here, so the page is updated with it.
  (function () {
    var quick = api.loadModel(readText(FIXTURES + '/../../example/src/models/churn.lk.json'));
    var row = { plan: 'pro', device: 'ios', tenure_months: 14, monthly_spend: null, support_tickets: 2 };
    var row2 = { plan: 'enterprise', device: 'ios', tenure_months: 30, monthly_spend: 80, support_tickets: 0 };
    var p = quick.predictProbaOne(row);
    check(same(quick.classes, ['churn', 'stay']) && quick.predictOne(row) === 'churn' &&
          p[0].toFixed(2) === '0.66' && p[1].toFixed(2) === '0.34' && same(quick.predict([row, row2]), ['churn', 'stay']) &&
          quick.selfTest().passed,
          'the quick start page\'s outputs are the example model\'s (' + JSON.stringify(p) + ')');
    quick.dispose();
  })();
  var hostileText = readText(FIXTURES + '/../fixtures/column_transformer_logistic.lk.json');
  var hostileRows = JSON.parse(hostileText).sample.inputs;
  // Hostile inputs: the native model's and the wrapper's sync methods with values no app should
  // pass. Each call returns or throws the library's own error (prefixed, with
  // a code); only an input's own getter may throw anything else.
  [globalThis.__learnkit.loadModel(hostileText), api.loadModel(hostileText)].forEach(function (target, which) {
    var wanted = JSON.stringify(target.predict(hostileRows));
    var own = new Error('from the input');
    var throwing = {};
    Object.defineProperty(throwing, 'length', { get: function () { throw own; } });
    var sparse = []; sparse[3] = {};
    var cyclic = {}; cyclic.self = cyclic;
    var hostile = [
      undefined, null, 0, -1, NaN, Infinity, true, '', 'rows', {}, [], [null], [undefined], [[]], [[[]]], [{}], [1], ['x'],
      [[1, 'x']], [[NaN]], [cyclic], cyclic, sparse, throwing, [throwing], function () {}, new Date(0), /x/,
      new Float64Array(0), new Float64Array(1), new Float64Array(7), new Float32Array(8), new Uint8Array(8), new ArrayBuffer(16),
      new DataView(new ArrayBuffer(16)), { length: 1 }, { length: 4294967295 }, { length: -1 }, { length: 1e300 }, { length: '2', 0: {}, 1: {} },
      [{ toString: function () { throw own; } }], [Object.create(null)], [new Array(100000)], new Array(100000),
      [{ __proto__: null, a: 1 }], [{ a: { valueOf: function () { throw own; } } }], [[1e308, -1e308, 5e-324]],
      [{ a: 'x'.repeat(100000) }], [{ a: '\ud800' }], [{ a: '\u0000' }], [{ a: [] }], [{ a: {} }], [{ a: function () {} }],
    ];
    if (typeof Symbol === 'function') hostile.push(Symbol('s'), [Symbol('s')]);
    if (typeof BigInt === 'function') hostile.push(BigInt(1), [BigInt(1)], [{ a: BigInt(1) }]);
    if (typeof Proxy === 'function') {
      hostile.push(new Proxy([], { get: function () { throw own; } }), [new Proxy({}, { ownKeys: function () { throw own; } })]);
    }
    var names = [];
    ['predict', 'predictOne', 'predictProba', 'predictProbaOne', 'predictLogProba', 'predictLogProbaOne', 'decisionFunction',
      'decisionFunctionOne', 'transform', 'transformOne', 'inverseTransform', 'inverseTransformOne', 'score', 'apply',
      'kneighbors', 'scoreSamples', 'stagedPredict', 'predictLabels', 'radiusNeighbors', 'predictCov'].forEach(function (n) {
      if (typeof target[n] === 'function') names.push(n);
    });
    var calls = 0, bad = [];
    names.forEach(function (name) {
      hostile.forEach(function (value, i) {
        calls++;
        try {
          target[name](value);
        } catch (e) {
          if (e === own) return;
          var message = String(e && e.message);
          if (message.indexOf('[react-native-learnkit] ') !== 0 || typeof e.code !== 'string') {
            if (bad.length < 8) bad.push(name + '(#' + i + '): ' + message + (e && e.code ? '' : ' (no code)'));
          }
        }
      });
    });
    check(bad.length === 0 && calls > 200, (which ? 'wrapper' : 'native') + ' hostile inputs: every call returns or throws a LearnkitError (' + calls + ' calls): ' + bad.join('; '));
    check(JSON.stringify(target.predict(hostileRows)) === wanted, (which ? 'wrapper' : 'native') + ' hostile inputs: the model still predicts the same afterwards');
  });

  var rangeX = new Float64Array(6).fill(0.5);
  var rangePath = FIXTURES + '/../library/xgb_iteration_limit.json';
  check(sameBits(flat(api.loadModelFromFile(rangePath, { iterationRange: [0, 5] }).decisionFunction(rangeX)),
                 flat(globalThis.__learnkit.loadModelFromFile(rangePath, undefined, [0, 5]).decisionFunction(rangeX))),
        'loadModelFromFile passes iterationRange');

  // A Uint8Array is read as its own bytes, even inside a larger buffer.
  var ubjBytes = new Uint8Array(readBytes(FIXTURES + '/../fixtures/xgb_classifier_multiclass.model.ubj'));
  var padded = new Uint8Array(ubjBytes.length + 16);
  padded.set(ubjBytes, 8);
  check(sameBits(api.loadModel(padded.subarray(8, 8 + ubjBytes.length)).predictProba(rangeX.subarray(0, 4)),
                 globalThis.__learnkit.loadModel(ubjBytes.buffer).predictProba(rangeX.subarray(0, 4))),
        'loadModel takes a Uint8Array view');

  check(api.nativeVersion() === globalThis.__learnkit.version, 'nativeVersion');
  check(Array.isArray(api.supportedSteps()), 'supportedSteps');

  // An imported .lk.json is an object; Metro hands it over already parsed.
  var model = api.loadModel(JSON.parse(classifierText));
  check(model instanceof api.LearnkitModel, 'LearnkitModel');
  check(same(model.classes, ['stay', 'churn']), 'object source');
  check(same(api.loadModel(regressionText).featureNames, ['tenure_months', 'monthly_spend']), 'string source');

  // Files: read and parsed in native code.
  var regPath = FIXTURES + '/regression_minimal.lk.json';
  var fromFile = api.loadModelFromFile(regPath);
  var fromText = api.loadModel(regressionText);
  var regRows = [{ tenure_months: 14, monthly_spend: 29.5 }, { tenure_months: 2, monthly_spend: 80 }];
  check(fromFile instanceof api.LearnkitModel && sameBits(fromFile.predict(regRows), fromText.predict(regRows)),
    'loadModelFromFile gives the same model as loadModel');
  check(same(api.loadModelFromFile('file://' + regPath.split('/').map(encodeURIComponent).join('/')).featureNames,
    fromText.featureNames), 'loadModelFromFile takes a percent-encoded file:// URI');
  throws(function () { api.loadModelFromFile(FIXTURES + '/no-such-model.lk.json'); },
    /^\[react-native-learnkit\] cannot open model file '.*no-such-model\.lk\.json': No such file or directory$/,
    'a missing file names the file');
  throws(function () { api.loadModelFromFile('content://com.android.providers/document/7'); },
    /^\[react-native-learnkit\] 'content:\/\/com\.android\.providers\/document\/7' is a content: URI, not a file path/,
    'a content:// URI says to copy the file first');
  throws(function () { api.loadModelFromFile(42); }, /^\[react-native-learnkit\] loadModelFromFile\(\) requires a file path$/,
    'loadModelFromFile needs a string');
  asyncTests.push(api.loadModelFromFileAsync(regPath).then(function (m) {
    check(sameBits(m.predict(regRows), fromText.predict(regRows)), 'loadModelFromFileAsync');
  }));
  asyncTests.push(rejects(api.loadModelFromFileAsync(FIXTURES + '/no-such-model.lk.json'),
    /^\[react-native-learnkit\] cannot open model file/, 'loadModelFromFileAsync rejects for a missing file'));
  asyncTests.push(rejects(api.loadModelFromFileAsync(FIXTURES),
    /^\[react-native-learnkit\] (cannot read model file|model file) '/, 'loadModelFromFileAsync rejects for a directory'));

  // Error codes. throws() and rejects() check the code of every error above
  // and below; these are the ones a message doesn't settle, and the class.
  var E = api.LearnkitError;
  function caught(fn) { try { fn(); } catch (e) { return e; } return null; }
  var badFile = caught(function () { api.loadModel('{"format": '); });
  var unknownStep = caught(function () {
    api.loadModel(regressionText.replace('"LinearRegression"', '"StepFromTheFuture"'));
  });
  var newerFile = caught(function () { api.loadModel(regressionText.replace(/"schema_version": \d+/, '"schema_version": 99')); });
  var badRow = caught(function () { api.loadModel(regressionText).predict([{}]); });
  check(badFile instanceof E && badFile instanceof Error && badFile.code === 'bad_file', 'code: a cut-short file is bad_file');
  check(unknownStep instanceof E && unknownStep.code === 'unsupported' && newerFile.code === 'unsupported',
    'code: an unknown step and a newer schema_version are unsupported (' + (unknownStep && unknownStep.code) + ', ' +
    (newerFile && newerFile.code) + ')');
  check(badRow instanceof E && badRow.code === 'bad_input', 'code: a row without a feature is bad_input');
  var made = new E('disposed', 'gone');
  check(made instanceof E && made instanceof Error && made.name === 'LearnkitError' && made.code === 'disposed' &&
        made.message === '[react-native-learnkit] gone' && !(new Error('[react-native-learnkit] x') instanceof E) &&
        !(new TypeError('x') instanceof E) && !(null instanceof E) && !('text' instanceof E),
    'LearnkitError: an Error with the prefix and a code, wherever it was made');
  var gone = api.loadModel(regressionText);
  gone.dispose();
  throws(function () { gone.predict([{}]); }, /model has been disposed$/, 'code: a disposed model', 'disposed');
  asyncTests.push(rejects(api.loadModelAsync('{"format": '), /^\[react-native-learnkit\] /, 'code: loadModelAsync on a bad file',
    'bad_file'));
  asyncTests.push(rejects(api.loadModelFromFileAsync(FIXTURES + '/no-such-model.lk.json'), /cannot open model file/,
    'code: a missing file', 'io'));

  // Integrity: the expected SHA-256 of test/format/regression_minimal.lk.json
  // (hand-written, so it never changes).
  var regHash = 'a1b8a2a604ddb6c45349d5e390cd9d8ddc6dcdfd14602d3ab70f0752c10325b1';
  var otherHash = '0'.repeat(64);
  check(api.loadModelFromFile(regPath, { sha256: regHash }) instanceof api.LearnkitModel &&
        api.loadModel(regressionText, { sha256: regHash.toUpperCase() }) instanceof api.LearnkitModel,
    'a file with the expected SHA-256 loads');
  throws(function () { api.loadModelFromFile(regPath, { sha256: otherHash }); },
    /^\[react-native-learnkit\] model file '.*regression_minimal\.lk\.json': the file's SHA-256 is a1b8a2a6\w+, not the expected 0{64}: it isn't the file the app expects/,
    'loadModelFromFile refuses another SHA-256');
  throws(function () { api.loadModel(regressionText, { sha256: 'abc' }); },
    /^\[react-native-learnkit\] the expected SHA-256 must be 64 hex digits/, 'a malformed SHA-256');
  // An empty hash (a server that sent none) is refused, not skipped.
  throws(function () { api.loadModel(regressionText, { sha256: '' }); },
    /^\[react-native-learnkit\] the expected SHA-256 must be 64 hex digits, not ''$/, 'an empty SHA-256');
  throws(function () { api.loadModelFromFile(regPath, { sha256: '' }); },
    /^\[react-native-learnkit\] the expected SHA-256 must be 64 hex digits, not ''$/, 'loadModelFromFile: an empty SHA-256');
  asyncTests.push(rejects(api.loadModelAsync(regressionText, { sha256: '' }),
    /^\[react-native-learnkit\] the expected SHA-256 must be 64 hex digits, not ''$/, 'loadModelAsync: an empty SHA-256'));
  throws(function () { api.loadModel(JSON.parse(regressionText), { sha256: regHash }); },
    /^\[react-native-learnkit\] sha256 checks a file's bytes/, 'sha256 with an imported object');
  throws(function () { globalThis.__learnkit.loadModel(regressionText, 42); },
    /^\[react-native-learnkit\] loadModel\(\) takes the expected SHA-256 as a string$/, 'native: the hash must be a string');
  asyncTests.push(api.loadModelFromFileAsync(regPath, { sha256: regHash }).then(function (m) {
    check(m.featureNames.length === 2, 'loadModelFromFileAsync with the expected SHA-256');
  }));
  asyncTests.push(rejects(api.loadModelFromFileAsync(regPath, { sha256: otherHash }),
    /^\[react-native-learnkit\] model file '.*': the file's SHA-256 is/, 'loadModelFromFileAsync refuses another SHA-256'));
  asyncTests.push(rejects(api.loadModelAsync(regressionText, { sha256: otherHash }),
    /^\[react-native-learnkit\] the file's SHA-256 is/, 'loadModelAsync refuses another SHA-256'));

  // inspectModelFile: what a file is, without loading it.
  var stackPath = FIXTURES + '/../fixtures/stacking_classifier.lk.json';
  var stackDoc = JSON.parse(readText(stackPath));
  var info = api.inspectModelFile(stackPath);
  check(info.supported === true && info.problems.length === 0 && same(info.steps, stackDoc.steps.map(function (s) { return s.type; })) &&
        info.task === 'classification' && same(info.methods, stackDoc.output.methods.concat(['score'])) && info.hasSample === true &&
        info.numFeatures === stackDoc.input.features.length && info.schemaVersion === 1 &&
        info.exporterVersion === stackDoc.exporter_version && info.bytes === readBytes(stackPath).byteLength &&
        info.unsupportedSteps.length === 0 && info.metadata === undefined,
    'inspectModelFile reads the header and steps (got ' + JSON.stringify(info) + ')');
  throws(function () { api.inspectModelFile(FIXTURES + '/no-such-model.lk.json'); },
    /^\[react-native-learnkit\] cannot open model file '.*no-such-model\.lk\.json'/, 'inspectModelFile: a missing file');
  throws(function () { api.inspectModelFile(7); }, /^\[react-native-learnkit\] inspectModelFile\(\) requires a file path$/,
    'inspectModelFile needs a string');
  asyncTests.push(api.inspectModelFileAsync(stackPath).then(function (i) {
    check(JSON.stringify(i) === JSON.stringify(info), 'inspectModelFileAsync gives the same');
  }));
  asyncTests.push(rejects(api.inspectModelFileAsync(FIXTURES + '/no-such-model.lk.json'),
    /^\[react-native-learnkit\] cannot open model file/, 'inspectModelFileAsync rejects for a missing file'));

  // ModelSlot (behind useModel and useModelFromFile): a new model replaces
  // the current one only once it has loaded and passed selfTest.
  (function () {
    var ModelSlot = req('./modelSlot').ModelSlot;
    var classifierDoc = JSON.parse(classifierText);
    var badDoc = JSON.parse(classifierText);
    // Loads, but its sample says scikit-learn gave other probabilities.
    badDoc.sample.outputs.predict_proba[0] = badDoc.sample.outputs.predict_proba[0].map(function (v) { return v + 0.25; });
    var made = [];
    function loadTracked(src) {
      return api.loadModelAsync(src).then(function (m) { made.push(m); return m; });
    }
    var states = [];
    var slot = new ModelSlot(loadTracked, true, function (st) { states.push(st); });
    asyncTests.push(slot.set(classifierDoc).then(function () {
      var first = slot.current.model;
      check(first && !slot.current.loading && !slot.current.error && states[0].loading === true && states[0].model === undefined,
        'slot: the first model loads (loading, then the model)');
      var p = slot.set(regressionText + '}');  // not JSON
      check(slot.current.loading === true && slot.current.model === first, 'slot: the current model stays while the next loads');
      return p.then(function () {
        check(slot.current.model === first && !first.isDisposed && /^\[react-native-learnkit\]/.test(slot.current.error.message),
          'slot: a file that fails to load leaves the current model in use (' + slot.current.error.message + ')');
        return slot.set(badDoc);
      }).then(function () {
        var failed = made[made.length - 1];
        check(slot.current.model === first && failed.isDisposed &&
              /^\[react-native-learnkit\] the new model failed selfTest \(\d+ of \d+ values differ from scikit-learn\), so the current model stays in use$/.test(slot.current.error.message),
          'slot: a model that fails selfTest is disposed and the current one stays (' + slot.current.error.message + ')');
        return slot.set(regressionText);
      }).then(function () {
        var second = slot.current.model;
        check(second !== first && !slot.current.error && !first.isDisposed, 'slot: a good model replaces the current one, which waits for commit');
        slot.commit();
        check(first.isDisposed && !second.isDisposed, 'slot: commit disposes the replaced model');
        // Two updates at once: the later one wins and the earlier is disposed.
        var a = slot.set(classifierDoc);
        var b = slot.set(regressionText);
        return Promise.all([a, b]).then(function () {
          var third = slot.current.model;
          slot.commit();
          var live = made.filter(function (m) { return !m.isDisposed; });
          check(live.length === 1 && live[0] === third && third.task === 'regression' && second.isDisposed,
            'slot: of two updates at once the later is used, and every other model is disposed');
          // close() while loading: everything is disposed, including the late arrival.
          var pending = slot.set(classifierDoc);
          slot.close();
          return pending.then(function () {
            check(made.every(function (m) { return m.isDisposed; }) && slot.current.model === undefined,
              'slot: close disposes the current model and a load that finishes after it');
          });
        });
      });
    }));
    // A new setting (useModel's selfTest option) takes over the model in use,
    // which stays usable until the new slot's load replaces it.
    var before = new ModelSlot(api.loadModelAsync, false, function () {});
    asyncTests.push(before.set(regressionText).then(function () {
      var kept = before.current.model;
      var after = new ModelSlot(api.loadModelAsync, true, function () {}, before);
      check(!kept.isDisposed && after.current.model === kept && before.current.model === undefined,
        'slot: a new setting takes over the model in use, not disposing it');
      return after.set(regressionText).then(function () {
        after.commit();
        check(kept.isDisposed && after.current.model !== kept && !after.current.model.isDisposed,
          'slot: and its next load replaces it');
        after.close();
      });
    }));
    var plain = new ModelSlot(api.loadModelAsync, false, function () {});
    asyncTests.push(plain.set(badDoc).then(function () {
      check(plain.current.model && !plain.current.error, 'slot without verify: no selfTest');
      var m = plain.current.model;
      return plain.set(null).then(function () {
        check(plain.current.model === undefined && !m.isDisposed, 'slot: null drops the model');
        plain.commit();
        check(m.isDisposed, 'slot: and commit disposes it');
      });
    }));
  })();

  // metadata: the app's own fields, as written.
  var withMeta = JSON.parse(regressionText);
  withMeta.metadata = { version: '2026.12.1', auc: 0.93, tags: ['a', null], nested: { ok: true }, note: 'é "q"\n' };
  var metaModel = api.loadModel(withMeta);
  check(JSON.stringify(metaModel.metadata) === JSON.stringify(withMeta.metadata), 'metadata reads back as written');
  check(metaModel.metadata === metaModel.metadata, 'the wrapper reads metadata once');
  check(fromText.metadata === undefined && globalThis.__learnkit.loadModel(regressionText).metadata === undefined, 'no metadata: undefined');

  check(same(model.predict(sampleRows), expected.predict), 'predict gives labels');
  check(model.predictOne(sampleRows[2]) === 'stay', 'predictOne');
  var churnDoc = JSON.parse(readText(FIXTURES + '/../fixtures/column_transformer_logistic.lk.json'));
  var churnModel = api.loadModel(churnDoc);
  check(same(churnModel.predict(churnDoc.sample.inputs), churnDoc.sample.outputs.predict),
    'category rows through the wrapper give sklearn labels');
  var proba = model.predictProba(sampleRows);
  check(Array.isArray(proba) && proba.length === 3 && sameBits(flatten(proba), flatten(expected.predict_proba)),
    'predictProba gives an array per row');
  check(sameBits(model.predictProbaOne(sampleRows[0]), expected.predict_proba[0]), 'predictProbaOne');
  var probaMatrix = model.predictProba(matrixOf(sampleRows, model.featureNames));
  check(probaMatrix instanceof Float64Array && sameBits(probaMatrix, flatten(proba)), 'Float64Array in, Float64Array out');
  var decision = model.decisionFunction(sampleRows);
  check(sameBits(decision, expected.decision_function) && typeof decision[0] === 'number',
    'binary decisionFunction: one number per row');
  check(same(model.predict([]), []) && same(model.predictProba([]), []), 'no rows');
  check(model.selfTest().passed, 'wrapper selfTest');

  var multiModel = api.loadModel(multinomialText);
  var multiInputs = JSON.parse(multinomialText).sample.inputs;
  var multiDecision = multiModel.decisionFunction(multiInputs);
  check(Array.isArray(multiDecision[0]) && multiDecision[0].length === 3, 'multiclass decisionFunction: array per row');
  check(same(multiModel.predict(multiInputs), JSON.parse(multinomialText).sample.outputs.predict),
    'numeric labels');
  check(sameBits(api.loadModel(regressionText).predict([{ tenure_months: 18, monthly_spend: 60 }]), [2.25]),
    'regression predict gives numbers');

  // predict_log_proba, which files don't carry: scikit-learn's outputs are
  // in the fixture's .expected.json (-Infinity where a probability is 0).
  function expectedLogProba(name) {
    var text = readText(FIXTURES + '/../fixtures/' + name + '.expected.json').replace(/-Infinity/g, '"-inf"');
    return flatten(JSON.parse(text).predict_log_proba).map(function (v) { return v === '-inf' ? -Infinity : v; });
  }
  function closeTo(want, got) {
    if (want.length !== got.length) return false;
    for (var i = 0; i < want.length; i++) {
      if (want[i] === got[i]) continue;
      if (!(Math.abs(want[i] - got[i]) <= 1e-9 * Math.max(Math.abs(want[i]), Math.abs(got[i])) + 1e-9)) return false;
    }
    return true;
  }
  ['decision_tree_classifier', 'gaussian_nb', 'multinomial_nb'].forEach(function (name) {
    var doc = JSON.parse(readText(FIXTURES + '/../fixtures/' + name + '.lk.json'));
    var lp = api.loadModel(doc).predictLogProba(doc.sample.inputs);
    check(Array.isArray(lp[0]) && closeTo(expectedLogProba(name), flatten(lp)),
      name + ': predictLogProba matches scikit-learn');
  });
  check(flatten(api.loadModel(readText(FIXTURES + '/../fixtures/decision_tree_classifier.lk.json'))
    .predictLogProba(JSON.parse(readText(FIXTURES + '/../fixtures/decision_tree_classifier.lk.json')).sample.inputs))
    .indexOf(-Infinity) >= 0, 'predictLogProba gives -Infinity for a probability of 0');
  throws(function () { api.loadModel(regressionText).predictLogProba([{ tenure_months: 18, monthly_spend: 60 }]); },
    /^\[react-native-learnkit\] this model has no predict_log_proba \(it supports: predict, score\)/,
    'a regressor has no predictLogProba');

  // predict_joint_log_proba (naive Bayes), from the .expected.json, in a
  // pipeline too; sync and async alike.
  ['gaussian_nb', 'categorical_nb_churn', 'hashing_unsigned_nb'].forEach(function (name) {
    var doc = JSON.parse(readText(FIXTURES + '/../fixtures/' + name + '.lk.json'));
    var want = flatten(JSON.parse(readText(FIXTURES + '/../fixtures/' + name + '.expected.json')).predict_joint_log_proba);
    var m = api.loadModel(doc);
    var jll = m.predictJointLogProba(doc.sample.inputs);
    check(m.methods.indexOf('predict_joint_log_proba') >= 0 && Array.isArray(jll[0]) &&
      jll[0].length === m.classes.length && closeTo(want, flatten(jll)),
      name + ': predictJointLogProba matches scikit-learn');
    asyncTests.push(m.predictJointLogProbaAsync(doc.sample.inputs).then(function (a) {
      check(sameBits(flatten(a), flatten(jll)), name + ': predictJointLogProbaAsync: same bits as sync');
    }));
  });
  throws(function () {
    api.loadModel(JSON.parse(readText(FIXTURES + '/../fixtures/decision_tree_classifier.lk.json')))
      .predictJointLogProba([{}]);
  }, /^\[react-native-learnkit\] this model has no predict_joint_log_proba/, 'a tree has no predictJointLogProba');

  // predict(rows, { returnStd }) and { returnCov } (0.19), from the
  // .expected.json: a Gaussian process (two targets too) and BayesianRidge.
  ['gaussian_process_regressor', 'gaussian_process_two_targets', 'bayesian_ridge'].forEach(function (name) {
    var doc = JSON.parse(readText(FIXTURES + '/../fixtures/' + name + '.lk.json'));
    var want = JSON.parse(readText(FIXTURES + '/../fixtures/' + name + '.expected.json'));
    var m = api.loadModel(doc);
    var withStd = m.predict(doc.sample.inputs, { returnStd: true });
    check(sameBits(flatten(withStd.mean), flatten(m.predict(doc.sample.inputs))) &&
      closeTo(flatten(want.predict_std), flatten(withStd.std)) &&
      Array.isArray(withStd.std[0]) === (m.targets > 1),
      name + ': predict({ returnStd }) gives the mean and scikit-learn\'s std, shaped as predict');
    asyncTests.push(m.predictAsync(doc.sample.inputs, { returnStd: true }).then(function (a) {
      check(sameBits(flatten(a.std), flatten(withStd.std)) && sameBits(flatten(a.mean), flatten(withStd.mean)),
        name + ': predictAsync({ returnStd }): same bits as sync');
    }));
    if (!want.predict_cov) {
      throws(function () { m.predict(doc.sample.inputs, { returnCov: true }); },
        /^\[react-native-learnkit\] this model has no predict_cov/, name + ': no returnCov');
      return;
    }
    var withCov = m.predict(doc.sample.inputs, { returnCov: true });
    var rows = doc.sample.inputs.length;
    check(withCov.cov.length === rows && withCov.cov[0].length === rows &&
      Array.isArray(withCov.cov[0][0]) === (m.targets > 1) &&
      closeTo(flatten(want.predict_cov), flatten(withCov.cov.map(function (r) { return flatten(r); }))),
      name + ': predict({ returnCov }) gives scikit-learn\'s rows x rows covariance');
    asyncTests.push(m.predictAsync(doc.sample.inputs, { returnCov: true }).then(function (a) {
      check(sameBits(flatten(a.cov.map(function (r) { return flatten(r); })),
        flatten(withCov.cov.map(function (r) { return flatten(r); }))),
        name + ': predictAsync({ returnCov }): same bits as sync, in one piece');
    }));
    var single = m.predict(doc.sample.inputs.slice(1, 2), { returnCov: true }).cov;
    check(sameBits(flatten(single[0]), flatten([withCov.cov[1][1]])),
      name + ': one row\'s covariance with itself is the same alone as in the batch');
  });
  throws(function () {
    api.loadModel(readText(FIXTURES + '/../fixtures/gaussian_process_regressor.lk.json'))
      .predict([{}], { returnStd: true, returnCov: true });
  }, /^\[react-native-learnkit\] predict: at most one of returnStd and returnCov can be requested$/,
  'predict refuses returnStd and returnCov together');
  throws(function () { api.loadModel(regressionText).predict([{ tenure_months: 18, monthly_spend: 60 }], { returnStd: true }); },
    /^\[react-native-learnkit\] this model has no predict_std \(it supports: predict, score\)/,
    'a linear regression has no returnStd');

  // mahalanobis: a covariance estimator and EllipticEnvelope, from the sample.
  ['ledoit_wolf', 'elliptic_envelope'].forEach(function (name) {
    var doc = JSON.parse(readText(FIXTURES + '/../fixtures/' + name + '.lk.json'));
    var m = api.loadModel(doc);
    var d = m.mahalanobis(doc.sample.inputs);
    check(closeTo(doc.sample.outputs.mahalanobis, d) && typeof m.mahalanobisOne(doc.sample.inputs[0]) === 'number',
      name + ': mahalanobis matches scikit-learn');
    asyncTests.push(m.mahalanobisAsync(doc.sample.inputs).then(function (a) {
      check(sameBits(a, d), name + ': mahalanobisAsync: same bits as sync');
    }));
  });
  // Boosters on pandas categories (0.20): a row's category by name; an
  // unseen one is an error for XGBoost (as its predict) and missing for
  // LightGBM.
  (function () {
    var xdoc = JSON.parse(readText(FIXTURES + '/../fixtures/xgb_pandas_categories.lk.json'));
    var xm = api.loadModel(xdoc);
    var row = Object.assign({}, xdoc.sample.inputs[0]);
    check(xm.featureCategories.plan.indexOf('pro') >= 0 && typeof xm.predictOne(row) === 'number',
      'XGBoost on pandas categories: rows by category name');
    row.plan = 'platinum';
    throws(function () { xm.predict([row]); }, /'plan' has a category that .* didn't see in fitting/, 'XGBoost on pandas categories refuses an unseen category');
    var ldoc = JSON.parse(readText(FIXTURES + '/../fixtures/lgbm_pandas_categories_regressor.lk.json'));
    var lm = api.loadModel(ldoc);
    var unseenRow = Object.assign({}, ldoc.sample.inputs[0], { plan: 'platinum' });
    var missingRow = Object.assign({}, ldoc.sample.inputs[0], { plan: null });
    check(sameBits(lm.predict([unseenRow]), lm.predict([missingRow])),
      'LightGBM on pandas categories reads an unseen category as missing');
  })();

  // FeatureHasher (0.20): a hashed feature's value read through the
  // bindings gives scikit-learn's bits; names the model never saw are
  // hashed; what isn't an object or array is refused.
  (function () {
    var ddoc = JSON.parse(readText(FIXTURES + '/../fixtures/feature_hasher_dict.lk.json'));
    var dm = api.loadModel(ddoc);
    check(dm.featureTypes[0] === 'hashed', 'a FeatureHasher model takes a hashed feature');
    check(sameBits(dm.decisionFunction(ddoc.sample.inputs), ddoc.sample.outputs.decision_function),
      'FeatureHasher dict rows: decision_function as scikit-learn');
    var sdoc = JSON.parse(readText(FIXTURES + '/../fixtures/feature_hasher_string.lk.json'));
    var sm = api.loadModel(sdoc);
    var gotP = flatten(sm.predictProba(sdoc.sample.inputs));
    var wantP = flatten(sdoc.sample.outputs.predict_proba);
    check(sameBits(sm.predict(sdoc.sample.inputs), sdoc.sample.outputs.predict) && gotP.length === wantP.length &&
      wantP.every(function (v, i) { return Math.abs(v - gotP[i]) <= 1e-12; }),
      'FeatureHasher lists of names (unicode, "=", spaces): predict and predict_proba as scikit-learn');
    var tdoc = JSON.parse(readText(FIXTURES + '/../fixtures/feature_hasher_transform.lk.json'));
    var tm = api.loadModel(tdoc);
    var out = flatten(tm.transform([{ features: { age: NaN, member: true } }, { features: { age: Infinity } }]));
    var want = flatten(tdoc.sample.outputs.transform.slice(-1)).map(function (v) { return v === null ? NaN : v; });
    check(sameBits(out.slice(0, want.length), want), 'FeatureHasher: NaN and booleans as scikit-learn');
    check(out.slice(want.length).some(function (v) { return v === Infinity || v === -Infinity; }),
      'FeatureHasher: an infinite value stays infinite');
    throws(function () { dm.predict([{ features: 'paris' }]); },
      /row 0: 'features' must be an object or an array or null \(got a string\)/, 'a hashed feature refuses a string');
    throws(function () { dm.predict([{ features: { f: function () {} } }]); }, /'features' holds a function/,
      'a hashed feature refuses a function');
    throws(function () { dm.predict([{ features: { city: ['a'] } }]); }, /whose value isn't a number or a string/,
      'a hashed feature refuses a list as a value');
    throws(function () { dm.predict(new Float64Array(1)); }, /this model has hashed features \('features'\)/,
      "a Float64Array can't hold hashed features");
  })();

  // score (0.20): scikit-learn's, from the .expected.json (y as labels or
  // values, the weights), for each kind; sync, async and in a worklet's
  // runtime alike.
  function scoreNear(want, got) {
    return Math.abs(want - got) <= 1e-7 * Math.max(1, Math.abs(want));
  }
  ['logistic_string_labels', 'random_forest_classifier', 'linear_regression', 'multi_output_ridge', 'poisson',
    'gamma', 'kmeans', 'gaussian_mixture_full', 'kernel_density_gaussian', 'ledoit_wolf', 'elliptic_envelope',
    'multi_output_classifier_churn'].forEach(function (name) {
    var doc = JSON.parse(readText(FIXTURES + '/../fixtures/' + name + '.lk.json'));
    var want = JSON.parse(readText(FIXTURES + '/../fixtures/' + name + '.expected.json').replace(/-Infinity/g, 'null')).score;
    var m = api.loadModel(doc);
    var y = want.y === null ? undefined : want.y;
    var got = m.score(doc.sample.inputs, y);
    var ok = m.methods.indexOf('score') >= 0 && scoreNear(want.value, got);
    if (want.weights) ok = ok && scoreNear(want.weighted, m.score(doc.sample.inputs, y, { sampleWeight: want.weights }));
    check(ok, name + ': score matches scikit-learn (' + got + ' for ' + want.value + ')');
    check(Object.is(api.workletScore(m.worklet, doc.sample.inputs, y), got), name + ': workletScore: same bits');
    asyncTests.push(m.scoreAsync(doc.sample.inputs, y).then(function (a) {
      check(Object.is(a, got), name + ': scoreAsync: same bits as sync');
    }));
  });
  (function () {
    var doc = JSON.parse(readText(FIXTURES + '/../fixtures/logistic_string_labels.lk.json'));
    var m = api.loadModel(doc);
    var labels = m.predict(doc.sample.inputs);
    check(m.score(doc.sample.inputs, labels) === 1, 'score of the model\'s own predictions is 1');
    var unknown = labels.map(function (l, i) { return i === 0 ? 'no such label' : l; });
    check(m.score(doc.sample.inputs, unknown) === (labels.length - 1) / labels.length,
      'score: a label the model doesn\'t know counts as wrong');
    throws(function () { m.score(doc.sample.inputs); },
      /^\[react-native-learnkit\] score needs y, the targets for each row$/, 'score without y');
    throws(function () { m.score(doc.sample.inputs, labels.slice(1)); },
      /^\[react-native-learnkit\] y has \d+ values; the \d+ rows need \d+$/, 'score with too few targets');
    throws(function () { m.score(doc.sample.inputs, labels, { sampleWeight: labels.map(function () { return 0; }) }); },
      /^\[react-native-learnkit\] sample weights sum to zero/, 'score with weights summing to zero');
    throws(function () { m.score(doc.sample.inputs, 'yes'); },
      /^\[react-native-learnkit\] score takes y as an array/, 'score with y not an array');
    var km = api.loadModel(readText(FIXTURES + '/../fixtures/mean_shift.lk.json'));
    throws(function () { km.score([{}]); },
      /^\[react-native-learnkit\] this model has no score \(it supports: predict\)$/, 'MeanShift has no score');
  })();
  check(api.loadModel(readText(FIXTURES + '/../fixtures/ledoit_wolf.lk.json')).task === 'covariance',
    'a covariance estimator\'s task is covariance');

  // inverse_transform, which files don't carry either: scikit-learn's
  // output for the sample's transform output is in the .expected.json, a
  // category feature's value as its string.
  function fixtureDoc(name) {
    return JSON.parse(readText(FIXTURES + '/../fixtures/' + name + '.lk.json'));
  }
  function sameInverse(m, want, got) {
    if (got.length !== want.length) return false;
    var ok = true;
    got.forEach(function (row, r) {
      m.featureNames.forEach(function (f, j) {
        var w = want[r][j], g = row[f];
        if (m.featureTypes[j] !== 'number') ok = ok && g === w;
        else if (w === null) ok = ok && Number.isNaN(g);
        else ok = ok && closeTo([w], [g]);
      });
    });
    return ok;
  }
  ['standard_scaler', 'pca', 'kbins_onehot_dense_uniform', 'one_hot_encoder', 'ordinal_encoder',
    'simple_imputer_mean_indicator', 'variance_threshold_scaler'].forEach(function (name) {
    var doc = fixtureDoc(name);
    var m = api.loadModel(doc);
    var want = JSON.parse(readText(FIXTURES + '/../fixtures/' + name + '.expected.json')).inverse_transform;
    check(m.methods.indexOf('inverse_transform') >= 0 &&
      sameInverse(m, want, m.inverseTransform(doc.sample.outputs.transform)),
      name + ': inverseTransform matches scikit-learn');
  });
  // Booleans (0.22): true and false in a row read as 1 and 0, as numpy reads
  // them, and boolean class labels come back as true and false.
  var flagsDoc = fixtureDoc('boolean_labels_logistic');
  var flags = api.loadModel(flagsDoc);
  var asBooleans = flagsDoc.sample.inputs.map(function (row) {
    var out = {};
    Object.keys(row).forEach(function (k) { out[k] = row[k]; });
    out.ios = row.ios === 1;
    out.trial = row.trial === 1;
    return out;
  });
  var flagLabels = flags.predict(asBooleans);
  check(JSON.stringify(flags.classes) === '[false,true]' && typeof flagLabels[0] === 'boolean',
    'boolean classes come back as true and false');
  check(JSON.stringify(flagLabels) === JSON.stringify(flagsDoc.sample.outputs.predict) &&
    JSON.stringify(flags.predict(flagsDoc.sample.inputs)) === JSON.stringify(flagLabels),
    'true and false in a row read as 1 and 0');
  check(flags.selfTest().passed, 'boolean labels: selfTest passes');
  var oneClass = api.loadModel(fixtureDoc('one_class_tree'));
  check(JSON.stringify(oneClass.classes) === '["stay"]' &&
    JSON.stringify(oneClass.predictProba(fixtureDoc('one_class_tree').sample.inputs.slice(0, 2))) === '[[1],[1]]',
    'a classifier fitted on one class predicts it, with probability 1');
  var scalerDoc = fixtureDoc('standard_scaler');
  var scalerModel = api.loadModel(scalerDoc);
  var scaled = scalerModel.transform(scalerDoc.sample.inputs);
  var restored = scalerModel.inverseTransform(scaled);
  check(Object.keys(restored[0]).join() === scalerModel.featureNames.join() &&
    closeTo(flatten(scalerDoc.sample.inputs.map(function (row) {
      return scalerModel.featureNames.map(function (f) { return row[f]; });
    })), flatten(restored.map(function (row) {
      return scalerModel.featureNames.map(function (f) { return row[f]; });
    }))), 'inverseTransform(transform(rows)) gives the rows back, keyed by feature');
  var scaledMatrix = new Float64Array(flatten(scaled));
  var restoredMatrix = scalerModel.inverseTransform(scaledMatrix);
  check(restoredMatrix instanceof Float64Array && sameBits(restoredMatrix, flatten(restored.map(function (row) {
    return scalerModel.featureNames.map(function (f) { return row[f]; });
  }))), 'inverseTransform: a Float64Array gives a Float64Array, the same bits');
  check(scalerModel.inverseTransformOne(scaled[0])[scalerModel.featureNames[0]] === restored[0][scalerModel.featureNames[0]],
    'inverseTransformOne');
  asyncTests.push(scalerModel.inverseTransformAsync(scaledMatrix).then(function (r) {
    check(sameBits(r, restoredMatrix), 'inverseTransformAsync: same bits as sync');
  }));
  var oheDoc = fixtureDoc('one_hot_encoder');
  var ohe = api.loadModel(oheDoc);
  asyncTests.push(ohe.inverseTransformAsync(oheDoc.sample.outputs.transform).then(function (rows) {
    check(JSON.stringify(rows) === JSON.stringify(ohe.inverseTransform(oheDoc.sample.outputs.transform)),
      'inverseTransformAsync: category strings as sync gives them');
  }));
  throws(function () { ohe.inverseTransform(new Float64Array(oheDoc.sample.outputs.transform[0])); },
    /^\[react-native-learnkit\] this model has category features \('[^']+'\), which a Float64Array can't hold/,
    'inverseTransform: a Float64Array for a model with category features');
  throws(function () { scalerModel.inverseTransform([[1]]); },
    /^\[react-native-learnkit\] row 0 must be an array of \d+ numbers \(transform's output columns\)/,
    'inverseTransform: a row of the wrong width');
  throws(function () { scalerModel.inverseTransform(new Float64Array(scalerModel.featureNamesOut.length + 1)); },
    /^\[react-native-learnkit\] Float64Array length \d+ is not a multiple of the model's \d+ transform output columns/,
    'inverseTransform: a Float64Array of the wrong length');
  throws(function () { scalerModel.worklet.inverseTransform([[1]]); },
    /^\[react-native-learnkit\] inverse_transform takes a Float64Array of rows \* \d+ values/,
    'native inverseTransform takes only a Float64Array');
  throws(function () { model.inverseTransform([[1]]); },
    /^\[react-native-learnkit\] this model has no inverse_transform \(it supports: predict, predict_proba/,
    'a classifier has no inverseTransform');
  throws(function () { model.worklet.inverseTransform(new Float64Array(1)); },
    /^\[react-native-learnkit\] this model has no inverse_transform/, 'native: a classifier has no inverseTransform');
  // decision_path: scikit-learn's, from the .expected.json, in the runtime's
  // layout (each tree's path in a slot padded with -1).
  function expectedPaths(name) {
    var text = readText(FIXTURES + '/../fixtures/' + name + '.expected.json').replace(/-Infinity/g, '"-inf"');
    return JSON.parse(text).decision_path.map(function (row) {
      var trees = [];
      row.forEach(function (v) {
        if (v === 0) trees.push([0]);
        else if (v > 0) trees[trees.length - 1].push(v);
      });
      return trees;
    });
  }
  ['decision_tree_classifier', 'decision_tree_missing', 'random_forest_regressor', 'column_transformer_ordinal_forest',
    'tfidf_forest'].forEach(function (name) {
    var doc = fixtureDoc(name);
    var m = api.loadModel(doc);
    check(m.methods.indexOf('decision_path') >= 0 &&
      JSON.stringify(m.decisionPath(doc.sample.inputs)) === JSON.stringify(expectedPaths(name)),
      name + ': decisionPath matches scikit-learn');
  });
  var forestDoc = fixtureDoc('random_forest_regressor');
  var forest = api.loadModel(forestDoc);
  var forestPaths = forest.decisionPath(forestDoc.sample.inputs);
  var forestMatrix = new Float64Array(forestDoc.sample.inputs.length * forest.featureNames.length);
  forestDoc.sample.inputs.forEach(function (row, r) {
    forest.featureNames.forEach(function (f, j) {
      forestMatrix[r * forest.featureNames.length + j] = row[f] === null ? NaN : row[f];
    });
  });
  check(JSON.stringify(forest.decisionPath(forestMatrix)) === JSON.stringify(forestPaths),
    'decisionPath: a Float64Array gives the same arrays');
  var leaves = forest.apply(forestDoc.sample.inputs);
  check(forestPaths.every(function (trees, r) {
    return trees.length === leaves[r].length && trees.every(function (p, t) {
      return p[0] === 0 && p[p.length - 1] === leaves[r][t];
    });
  }), 'decisionPath: each path runs from the root to the leaf apply gives');
  check(JSON.stringify(forest.decisionPathOne(forestDoc.sample.inputs[0])) === JSON.stringify(forestPaths[0]),
    'decisionPathOne');
  asyncTests.push(forest.decisionPathAsync(forestDoc.sample.inputs).then(function (p) {
    check(JSON.stringify(p) === JSON.stringify(forestPaths), 'decisionPathAsync: as sync');
  }));
  throws(function () { scalerModel.decisionPath(scalerDoc.sample.inputs); },
    /^\[react-native-learnkit\] this model has no decision_path \(it supports: transform, inverse_transform\)/,
    'a scaler has no decisionPath');

  // kneighbors: NearestNeighbors lists it (its sample is its parity check);
  // the other k-neighbours models get it from the runtime, checked against
  // scikit-learn's from the .expected.json. Exact parity, ties included, is
  // the C++ selfTest's; here distances within 1e-4 (scikit-learn's BLAS
  // distances can be off by that much near 0 on raw data) and indices equal
  // but among points at the same distance.
  function sameNeighbors(want, got) {
    return want.every(function (row, r) {
      var k = row.length / 2;
      var d = got.distances[r];
      var ix = got.indices[r];
      if (d.length !== k || ix.length !== k) return false;
      for (var j = 0; j < k; j++) {
        if (!(Math.abs(row[j] - d[j]) <= 1e-9 * Math.abs(row[j]) + 1e-4)) return false;
        if (row[k + j] === ix[j]) continue;
        var tied = j === k - 1 || d.some(function (v, jj) { return jj !== j && Math.abs(v - d[j]) <= 1e-4; });
        if (!tied) return false;
      }
      return true;
    });
  }
  ['knn_classifier', 'knn_regressor_brute_scaled', 'local_outlier_factor_scaled_manhattan'].forEach(function (name) {
    var doc = fixtureDoc(name);
    var m = api.loadModel(doc);
    var text = readText(FIXTURES + '/../fixtures/' + name + '.expected.json').replace(/-Infinity/g, '"-inf"');
    check(m.methods.indexOf('kneighbors') >= 0 &&
      sameNeighbors(JSON.parse(text).kneighbors, m.kneighbors(doc.sample.inputs)),
      name + ': kneighbors matches scikit-learn');
  });
  var nnDoc = fixtureDoc('nearest_neighbors_brute_scaled');
  var nn = api.loadModel(nnDoc);
  check(nn.task === 'neighbors' && nn.classes === undefined &&
    JSON.stringify(nn.methods) === '["kneighbors","radius_neighbors"]',
    'NearestNeighbors: task neighbors, kneighbors and radius_neighbors');
  check(nn.selfTest().passed, 'NearestNeighbors: selfTest');
  var nnOut = nn.kneighbors(nnDoc.sample.inputs);
  check(sameNeighbors(nnDoc.sample.outputs.kneighbors, nnOut), 'NearestNeighbors: kneighbors matches its sample');
  var nnRaw = nn.native.kneighbors(nnDoc.sample.inputs);
  check(nnOut.distances.length === nnDoc.sample.inputs.length && nnOut.distances[0].length === 8 &&
    nnOut.distances[1][7] === nnRaw[16 + 7] && nnOut.indices[1][0] === nnRaw[16 + 8],
    'kneighbors: the native row is the 8 distances, then the 8 indices');
  check(JSON.stringify(nn.kneighborsOne(nnDoc.sample.inputs[1])) ===
    JSON.stringify({ distances: nnOut.distances[1], indices: nnOut.indices[1] }), 'kneighborsOne');
  var nnMatrix = new Float64Array(nnDoc.sample.inputs.length * nn.featureNames.length);
  nnDoc.sample.inputs.forEach(function (row, r) {
    nn.featureNames.forEach(function (f, j) { nnMatrix[r * nn.featureNames.length + j] = row[f]; });
  });
  check(JSON.stringify(nn.kneighbors(nnMatrix)) === JSON.stringify(nnOut), 'kneighbors: a Float64Array gives the same');
  asyncTests.push(nn.kneighborsAsync(nnDoc.sample.inputs).then(function (o) {
    check(JSON.stringify(o) === JSON.stringify(nnOut), 'kneighborsAsync: as sync');
  }));
  throws(function () { nn.predict(nnDoc.sample.inputs); },
    /^\[react-native-learnkit\] this model has no predict \(it supports: kneighbors, radius_neighbors\)/,
    'NearestNeighbors has no predict');
  throws(function () { scalerModel.kneighbors(scalerDoc.sample.inputs); },
    /^\[react-native-learnkit\] this model has no kneighbors/, 'a scaler has no kneighbors');

  // radius_neighbors: the runtime adds it for the radius models and
  // NearestNeighbors, checked against scikit-learn's from the
  // .expected.json (nearest first, as sort_results=True), with
  // sameNeighbors' tolerance. A row's lists may be empty.
  function sameRadius(want, got) {
    return want.length === got.distances.length && want.every(function (row, r) {
      var n = row[0];
      if (got.distances[r].length !== n) return false;
      return sameNeighbors([row.slice(1)], { distances: [got.distances[r]], indices: [got.indices[r]] });
    });
  }
  ['nearest_neighbors_brute_scaled', 'radius_classifier_distance', 'radius_regressor'].forEach(function (name) {
    var doc = fixtureDoc(name);
    var m = api.loadModel(doc);
    var want = JSON.parse(readText(FIXTURES + '/../fixtures/' + name + '.expected.json')).radius_neighbors;
    var got = m.radiusNeighbors(doc.sample.inputs);
    check(m.methods.indexOf('radius_neighbors') >= 0 && sameRadius(want, got),
      name + ': radiusNeighbors matches scikit-learn');
  });
  var radiusOut = nn.radiusNeighbors(nnDoc.sample.inputs);
  var radiusRaw = nn.native.radiusNeighbors(nnDoc.sample.inputs);
  var sizes = radiusOut.distances.map(function (d) { return d.length; });
  check(sizes.some(function (n) { return n === 0; }) && sizes.some(function (n) { return n > 10; }) &&
    radiusRaw.length === sizes.reduce(function (a, n) { return a + 1 + 2 * n; }, 0) && radiusRaw[0] === sizes[0] &&
    radiusRaw[1 + sizes[0]] === radiusOut.indices[0][0],
    'radiusNeighbors: native rows are [count, distances, indices], each at its own length');
  check(radiusOut.distances.every(function (d) {
    return d.every(function (v, j) { return j === 0 || d[j - 1] <= v; });
  }), 'radiusNeighbors: nearest first');
  check(JSON.stringify(nn.radiusNeighborsOne(nnDoc.sample.inputs[2])) ===
    JSON.stringify({ distances: radiusOut.distances[2], indices: radiusOut.indices[2] }), 'radiusNeighborsOne');
  check(JSON.stringify(nn.radiusNeighbors(nnMatrix)) === JSON.stringify(radiusOut),
    'radiusNeighbors: a Float64Array gives the same');
  check(JSON.stringify(nn.radiusNeighbors([])) === JSON.stringify({ distances: [], indices: [] }),
    'radiusNeighbors: no rows');
  // Over 1,000 rows: chunked, and over the worker pool; the same rows.
  var manyRows = [];
  for (var mr = 0; mr < 2500; mr++) manyRows.push(nnDoc.sample.inputs[mr % nnDoc.sample.inputs.length]);
  var manySync = nn.radiusNeighbors(manyRows);
  asyncTests.push(nn.radiusNeighborsAsync(manyRows).then(function (o) {
    check(JSON.stringify(o) === JSON.stringify(manySync) && o.distances.length === 2500,
      'radiusNeighborsAsync: 2,500 rows as sync');
  }));
  // staged_predict, staged_predict_proba, staged_decision_function: the
  // runtime adds them for gradient boosting; checked against scikit-learn's
  // from the .expected.json (flattened per row, staged_predict's labels).
  function flatStages(row) {
    var flat = [];
    row.forEach(function (stage) { flat = flat.concat(Array.isArray(stage) ? stage : [stage]); });
    return flat;
  }
  function sameStages(want, got) {
    return want.length === got.length && want.every(function (row, r) {
      var g = flatStages(got[r]);
      return g.length === row.length && row.every(function (v, j) {
        return typeof v === 'string' ? v === g[j] : Math.abs(v - g[j]) <= 1e-9 * Math.abs(v) + 1e-12;
      });
    });
  }
  [['gradient_boosting_multiclass', 3], ['hist_gradient_boosting_binary', 3], ['gradient_boosting_regressor', 1],
    ['hist_gradient_boosting_poisson', 1]].forEach(function (c) {
    var name = c[0];
    var doc = fixtureDoc(name);
    var m = api.loadModel(doc);
    var want = JSON.parse(readText(FIXTURES + '/../fixtures/' + name + '.expected.json'));
    var staged = m.methods.filter(function (s) { return s.indexOf('staged_') === 0; });
    check(staged.length === c[1], name + ': ' + c[1] + ' staged methods (' + staged.join(', ') + ')');
    var sp = m.stagedPredict(doc.sample.inputs);
    var predicted = m.predict(doc.sample.inputs);
    check(sameStages(want.staged_predict, sp) && sp.every(function (row, r) {
      return row[row.length - 1] === predicted[r];
    }), name + ': stagedPredict matches scikit-learn, and its last stage is predict');
    if (c[1] === 3) {
      check(sameStages(want.staged_predict_proba, m.stagedPredictProba(doc.sample.inputs)),
        name + ': stagedPredictProba matches scikit-learn');
      var sd = m.stagedDecisionFunction(doc.sample.inputs);
      check(sameStages(want.staged_decision_function, sd) &&
        JSON.stringify(sd.map(function (row) { return row[row.length - 1]; })) ===
        JSON.stringify(m.decisionFunction(doc.sample.inputs)),
        name + ': stagedDecisionFunction matches scikit-learn, and its last stage is decisionFunction');
      check(JSON.stringify(m.stagedPredictProbaOne(doc.sample.inputs[1])) ===
        JSON.stringify(m.stagedPredictProba(doc.sample.inputs)[1]), name + ': stagedPredictProbaOne');
    } else {
      throws(function () { m.stagedPredictProba(doc.sample.inputs); },
        /^\[react-native-learnkit\] this model has no staged_predict_proba/, name + ': no stagedPredictProba');
    }
    var matrix = new Float64Array(doc.sample.inputs.length * m.featureNames.length);
    doc.sample.inputs.forEach(function (row, r) {
      m.featureNames.forEach(function (f, j) {
        var v = row[f];
        matrix[r * m.featureNames.length + j] = v === null || v === undefined ? NaN : v;
      });
    });
    if (m.featureTypes.every(function (t) { return t === 'number'; })) {
      check(JSON.stringify(m.stagedPredict(matrix)) === JSON.stringify(sp), name + ': stagedPredict of a Float64Array');
    }
    asyncTests.push(m.stagedPredictAsync(doc.sample.inputs).then(function (o) {
      check(JSON.stringify(o) === JSON.stringify(sp), name + ': stagedPredictAsync as sync');
    }));
  });
  throws(function () { api.loadModel(fixtureDoc('knn_classifier')).radiusNeighbors(nnDoc.sample.inputs); },
    /^\[react-native-learnkit\] this model has no radius_neighbors/, 'a KNeighborsClassifier has no radiusNeighbors');

  var kbinsDoc = fixtureDoc('kbins_ordinal_quantile');
  throws(function () {
    api.loadModel(kbinsDoc).inverseTransform([kbinsDoc.sample.outputs.transform[0].map(function () { return 99; })]);
  }, /^\[react-native-learnkit\] row 0: '[^']+' has bin 99 but step 0 \(KBinsDiscretizer\) has bins 0 to \d+/,
  'inverseTransform: a bin out of range names the row, column and step');

  asyncTests.push(model.predictAsync(sampleRows).then(function (labels) {
    check(same(labels, expected.predict), 'wrapper predictAsync');
  }));
  asyncTests.push(model.predictProbaAsync(sampleRows).then(function (p) {
    check(sameBits(flatten(p), flatten(proba)), 'wrapper predictProbaAsync: same bits as sync');
  }));
  asyncTests.push(multiModel.decisionFunctionAsync(multiInputs).then(function (d) {
    check(sameBits(flatten(d), flatten(multiDecision)), 'wrapper decisionFunctionAsync');
  }));
  asyncTests.push(model.selfTestAsync().then(function (r) { check(r.passed, 'wrapper selfTestAsync'); }));
  check(api.loadModel(readBytes(FIXTURES + '/regression_minimal.lk.json')).task === 'regression',
    'ArrayBuffer source');
  throws(function () { api.loadModel(7); }, /^\[react-native-learnkit\] model source must be/, 'bad source');

  model.dispose();
  check(model.isDisposed, 'isDisposed');
  throws(function () { return model.task; }, /^\[react-native-learnkit\] model has been disposed/, 'use after dispose');

  // dispose() during async calls: they finish normally (docs), and the native
  // model is freed when the last ends. A first predictAsync still gives
  // labels; a call split into chunks gets every chunk.
  var churnText = readText(FIXTURES + '/../fixtures/column_transformer_logistic.lk.json');
  var labelled = api.loadModel(churnText);
  var labelRows = JSON.parse(churnText).sample.inputs;
  var labelsWanted = labelled.predict(labelRows);
  var fresh = api.loadModel(churnText);
  var many = [];
  for (var mi = 0; mi < 1200; mi++) many.push(labelRows[mi % labelRows.length]);
  var pending = [fresh.predictAsync(labelRows), fresh.predictProbaAsync(many)];
  fresh.dispose();
  check(fresh.isDisposed, 'dispose during async calls: isDisposed at once');
  throws(function () { fresh.predict(labelRows); }, /model has been disposed/, 'dispose during async calls: new calls throw');
  asyncTests.push(Promise.all(pending).then(function (r) {
    check(JSON.stringify(r[0]) === JSON.stringify(labelsWanted), 'dispose during predictAsync: labels, not indices');
    check(r[1].length === 1200, 'dispose during a chunked call: every chunk');
  }, function (e) { check(false, 'dispose during async calls rejected: ' + e.message); }));
  var forestDoc2 = fixtureDoc('random_forest_regressor');
  var forest2 = api.loadModel(forestDoc2);
  var forestX = new Float64Array(forest2.featureNames.length * 2);
  var pathPending = forest2.decisionPathAsync(forestX);
  forest2.dispose();
  asyncTests.push(pathPending.then(function (p) {
    check(p.length === 2, 'dispose during decisionPathAsync(Float64Array) resolves');
  }, function (e) { check(false, 'dispose during decisionPathAsync rejected: ' + e.message); }));
  // One row object rather than an array: refused, as the sync call refuses it.
  var single = api.loadModel(churnText);
  throws(function () { single.predict(labelRows[0]); }, /input must be an array of row objects or a Float64Array/,
    'predict(row) throws');
  asyncTests.push(single.predictAsync(labelRows[0]).then(function (r) {
    check(false, 'predictAsync(row) resolved to ' + JSON.stringify(r));
  }, function (e) {
    check(/input must be an array of row objects or a Float64Array/.test(e.message), 'predictAsync(row) rejects');
  }));

  asyncTests.push(api.loadModelAsync(JSON.parse(regressionText)).then(function (m) {
    check(m.task === 'regression', 'wrapper loadModelAsync');
  }));

  // transform, scoreSamples and apply (M4) against scikit-learn's recorded
  // outputs, sync and async, through the wrapper.
  var fixtureDir = FIXTURES + '/../fixtures/';
  // sklearn's value as JS gives it: null is a missing number (NaN) or a
  // missing string.
  function sameValue(expected, actual, rel) {
    if (expected === null) return actual === null || Number.isNaN(actual);
    if (typeof expected === 'string' || rel === 0) return expected === actual;
    return Math.abs(expected - actual) <= rel * Math.max(Math.abs(expected), Math.abs(actual)) + 1e-12;
  }
  function compare(name, method, expected, actual, rel) {
    var e = flatten(expected.map(function (r) { return Array.isArray(r) ? flatten(r) : r; }));
    var a = flatten(actual);
    var ok = e.length === a.length;
    for (var i = 0; ok && i < e.length; i++) ok = sameValue(e[i], a[i], rel);
    check(ok, name + ': ' + method + ' matches scikit-learn');
  }
  var m4 = {
    simple_imputer_strings: 'transform', column_transformer_transform: 'transform', one_hot_encoder_infrequent: 'transform',
    simple_imputer_mean_indicator: 'transform', ordinal_encoder: 'transform', standard_scaler: 'transform',
    isolation_forest: 'score_samples', pipeline_scale_isolation_forest: 'score_samples',
    decision_tree_categorical: 'apply', random_forest_classifier: 'apply', gradient_boosting_multiclass: 'apply',
    extra_trees_regressor: 'apply'
  };
  Object.keys(m4).forEach(function (name) {
    var doc = JSON.parse(readText(fixtureDir + name + '.lk.json'));
    var fm = api.loadModel(doc);
    var rows = doc.sample.inputs;
    var expected = doc.sample.outputs[m4[name]];
    var call = { transform: 'transform', score_samples: 'scoreSamples', apply: 'apply' }[m4[name]];
    // Transforms and leaf ids are exact; anomaly scores within the parity rule.
    var rel = m4[name] === 'score_samples' ? 1e-9 : 0;
    var out = fm[call](rows);
    compare(name, call, expected, out, rel);
    asyncTests.push(fm[call + 'Async'](rows).then(function (o) {
      check(same(o, out), name + ': ' + call + 'Async gives the same result');
    }));
    if (fm.featureTypes.indexOf('category') < 0) {
      var matrix = new Float64Array(flatten(rows.map(function (r) {
        return fm.featureNames.map(function (n) { return r[n] === null ? NaN : r[n]; });
      })));
      var flat = fm[call](matrix);
      check(flat instanceof Float64Array && sameBits(flat, flatten(out)), name + ': Float64Array ' + call);
    }
  });

  var imputer = api.loadModel(JSON.parse(readText(fixtureDir + 'simple_imputer_strings.lk.json')));
  check(same(imputer.featureNamesOut, ['plan', 'region']) && same(imputer.featureTypesOut, ['category', 'category']),
    'featureNamesOut and featureTypesOut');
  check(same(imputer.transformOne({ plan: 'never-seen', region: null }), ['never-seen', imputer.transformOne({ plan: null, region: null })[1]]),
    'an unseen string passes through transform as itself');
  var ct = api.loadModel(JSON.parse(readText(fixtureDir + 'column_transformer_logistic.lk.json')));
  check(same(ct.featureCategories.device, ['android', 'ios', 'web']) && ct.featureCategories.age === undefined,
    'featureCategories');
  // A feature name outside ASCII keys featureCategories as it is.
  var named = api.loadModel(readText(fixtureDir + 'column_transformer_logistic.lk.json').split('"device"').join('"größe"'));
  check(named.featureNames.indexOf('größe') >= 0 && same(named.featureCategories['größe'], ['android', 'ios', 'web']),
    'featureCategories: a non-ASCII feature name');
  // A DictVectorizer's keys are optional features: a row may leave them out.
  var dvDoc = JSON.parse(readText(fixtureDir + 'dict_vectorizer.lk.json'));
  var dv = api.loadModel(dvDoc);
  check(same(dv.optionalFeatures, dvDoc.input.features.map(function (f) { return f.name; })) &&
    same(ct.optionalFeatures, []), 'optionalFeatures');
  check(JSON.stringify(dv.transform(dvDoc.sample.inputs)) === JSON.stringify(dvDoc.sample.outputs.transform),
    'rows that leave keys out transform as scikit-learn does');
  check(JSON.stringify(dv.transformOne({ city: 'paris' })) ===
    JSON.stringify(dv.transformOne({ city: 'paris', age: 0, spend: 0, visits: 0, plan: 'not-a-plan' })),
    'a left-out key is 0, or a string the model does not know');
  throws(function () { ct.predict([{}]); }, /row 0 has no '/, 'other models still need every feature');
  check(ct.featureNamesOut === undefined && ct.featureTypesOut === undefined, 'no featureNamesOut without transform');
  throws(function () { ct.transform([]); }, /this model has no transform \(it supports: predict/, 'transform on a classifier');
  throws(function () { ct.apply([]); }, /this model has no apply/, 'apply where sklearn has none');
  asyncTests.push(rejects(api.loadModelAsync('nope'), /^\[react-native-learnkit\] /, 'wrapper loadModelAsync rejects'));

  // Large batches: row objects are read in chunks sized by their reading time, the work is split
  // over threads, and the results are the sync call's bits.
  function repeatRows(rows, n) {
    var out = new Array(n);
    for (var i = 0; i < n; i++) out[i] = rows[i % rows.length];
    return out;
  }
  var ctRows = repeatRows(JSON.parse(readText(fixtureDir + 'column_transformer_logistic.lk.json')).sample.inputs, 25003);
  var ctSync = ct.predictProba(ctRows);
  asyncTests.push(ct.predictProbaAsync(ctRows).then(function (p) {
    check(p.length === 25003 && sameBits(flatten(p), flatten(ctSync)), 'predictProbaAsync on 25,003 row objects (in chunks)');
  }));
  asyncTests.push(ct.predictAsync(ctRows).then(function (p) {
    check(same(p, ct.predict(ctRows)), 'predictAsync labels across chunks');
  }));
  var badRows = ctRows.slice();
  badRows[23456] = {};
  badRows[15000] = {};
  asyncTests.push(rejects(ct.predictProbaAsync(badRows), /^\[react-native-learnkit\] row 15000 has no '/,
    'a chunked call rejects with the first bad row, numbered in the whole array'));
  badRows[7] = {};
  asyncTests.push(rejects(ct.predictProbaAsync(badRows), /^\[react-native-learnkit\] row 7 has no '/,
    'the first chunk\'s error wins'));

  // Unseen strings pass through transform; their indices are per chunk.
  var imputerRows = repeatRows([{ plan: 'free', region: null }, { plan: null, region: 'eu' }], 25000);
  imputerRows[3] = { plan: 'unseen-a', region: 'eu' };
  imputerRows[15000] = { plan: 'unseen-b', region: 'unseen-c' };
  imputerRows[24000] = { plan: 'unseen-a', region: null };
  var imputed = imputer.transform(imputerRows);
  asyncTests.push(imputer.transformAsync(imputerRows).then(function (t) {
    check(same(t, imputed) && t[15000][0] === 'unseen-b' && t[15000][1] === 'unseen-c' && t[24000][0] === 'unseen-a',
      'transformAsync joins string columns across chunks');
  }));

  // A Float64Array is split over threads: same bits as sync.
  var rf = api.loadModel(JSON.parse(readText(fixtureDir + 'random_forest_classifier.lk.json')));
  var rfRows = repeatRows(JSON.parse(readText(fixtureDir + 'random_forest_classifier.lk.json')).sample.inputs, 9001);
  var rfMatrix = new Float64Array(flatten(rfRows.map(function (r) {
    return rf.featureNames.map(function (n) { return r[n] === null ? NaN : r[n]; });
  })));
  var rfSync = rf.predictProba(rfMatrix);
  asyncTests.push(rf.predictProbaAsync(rfMatrix).then(function (p) {
    check(sameBits(p, rfSync), 'predictProbaAsync on 9,001 rows over threads is bit-identical');
  }));

  // predictAsync on a large Float64Array: class labels, and values with the
  // sync call's bits.
  function repeatMatrix(m, width, rows) {
    var out = new Float64Array(rows * width);
    for (var i = 0; i < out.length; i++) out[i] = m[i % m.length];
    return out;
  }
  var rfBig = repeatMatrix(rfMatrix, rf.featureNames.length, 45001);
  var rfBigLabels = rf.predict(rfBig);
  asyncTests.push(rf.predictAsync(rfBig).then(function (p) {
    check(p.length === 45001 && same(p, rfBigLabels), 'predictAsync labels 45,001 rows');
  }));
  var rfReg = api.loadModel(JSON.parse(readText(fixtureDir + 'random_forest_regressor.lk.json')));
  var rfRegRows = JSON.parse(readText(fixtureDir + 'random_forest_regressor.lk.json')).sample.inputs;
  var rfRegMatrix = new Float64Array(flatten(rfRegRows.map(function (r) {
    return rfReg.featureNames.map(function (n) { return r[n] === null ? NaN : r[n]; });
  })));
  var rfRegBig = repeatMatrix(rfRegMatrix, rfReg.featureNames.length, 45001);
  var rfRegBigValues = rfReg.predict(rfRegBig);
  asyncTests.push(rfReg.predictAsync(rfRegBig).then(function (p) {
    check(p.length === 45001 && sameBits(p, rfRegBigValues), 'predictAsync values for 45,001 rows, same bits');
  }));

  // A clusterer: predict gives cluster numbers, transform the distance to
  // each centre, and the model passes selfTest.
  var kmDoc = JSON.parse(readText(fixtureDir + 'kmeans.lk.json'));
  var km = api.loadModel(kmDoc);
  check(km.task === 'clustering' && km.classes === undefined, 'clustering task, no classes');
  check(same(km.methods, ['predict', 'transform', 'score']), 'clusterer methods');
  check(same(km.featureNamesOut, ['distance0', 'distance1', 'distance2']) &&
        same(km.featureTypesOut, ['number', 'number', 'number']), 'clusterer transform columns');
  check(same(km.predict(kmDoc.sample.inputs), kmDoc.sample.outputs.predict), 'cluster numbers match sklearn');
  var kmDist = km.transform(kmDoc.sample.inputs);
  check(kmDist.length === kmDoc.sample.inputs.length && kmDist[0].length === 3 && typeof kmDist[0][0] === 'number',
    'transform gives the distances to each centre');
  check(km.selfTest().passed, 'clusterer selfTest');
  // An ensemble: members are whole pipelines; transform is the row its
  // final estimator reads, with scikit-learn's column names.
  var stDoc = JSON.parse(readText(fixtureDir + 'stacking_binary_passthrough.lk.json'));
  var st = api.loadModel(stDoc);
  check(same(st.featureNamesOut.slice(0, 3), ['stackingclassifier_nb', 'stackingclassifier_tree', stDoc.input.features[0].name]),
    'stacking transform columns: members, then the passthrough input');
  check(same(st.predict(stDoc.sample.inputs), stDoc.sample.outputs.predict) && st.selfTest().passed, 'stacking selfTest');
  check(api.supportedSteps().indexOf('VotingClassifier') >= 0, 'VotingClassifier is a supported step');
  // Multi-output regression: an array of `targets` values per row.
  var moDoc = JSON.parse(readText(fixtureDir + 'multi_output_ridge.lk.json'));
  var mo = api.loadModel(moDoc);
  check(mo.targets === 2 && mo.native.targets === 2 && api.loadModel(JSON.parse(readText(fixtureDir + 'linear_regression.lk.json'))).targets === 1,
    'targets: 2 for a multi-output model, 1 otherwise');
  var moPred = mo.predict(moDoc.sample.inputs);
  check(moPred.length === moDoc.sample.inputs.length && moPred[0].length === 2 &&
        Math.abs(moPred[0][1] - moDoc.sample.outputs.predict[0][1]) < 1e-9 * Math.max(1, Math.abs(moPred[0][1])),
    'multi-output predict: one array per row');
  check(same(mo.predictOne(moDoc.sample.inputs[0]), moPred[0]), 'multi-output predictOne');
  check(mo.selfTest().passed, 'multi-output selfTest');
  asyncTests.push(mo.predictAsync(moDoc.sample.inputs).then(function (p) {
    check(JSON.stringify(p) === JSON.stringify(moPred), 'multi-output predictAsync');
  }));
  // Multi-output classification: a label per output, each output's classes.
  var mcDoc = JSON.parse(readText(fixtureDir + 'multi_output_classifier_churn.lk.json'));
  var mc = api.loadModel(mcDoc);
  check(mc.classes === undefined && same(mc.outputClasses, mcDoc.output.classes) && mc.targets === 2,
    'multi-output classifier: outputClasses, no classes, targets 2');
  check(api.loadModel(JSON.parse(readText(fixtureDir + 'multi_output_ridge.lk.json'))).outputClasses === undefined,
    'outputClasses: undefined for a regressor');
  var mcPred = mc.predict(mcDoc.sample.inputs);
  check(JSON.stringify(mcPred) === JSON.stringify(mcDoc.sample.outputs.predict), 'multi-output classifier predict: labels per row');
  check(same(mc.predictOne(mcDoc.sample.inputs[0]), mcPred[0]), 'multi-output classifier predictOne');
  var mcProba = mc.predictProba(mcDoc.sample.inputs);
  check(mcProba[0].length === 4 && Math.abs(mcProba[0][0] + mcProba[0][1] - 1) < 1e-12 &&
        Math.abs(mcProba[0][2] + mcProba[0][3] - 1) < 1e-12, 'multi-output predictProba: each output\'s, side by side');
  check(mc.selfTest().passed, 'multi-output classifier selfTest');
  asyncTests.push(mc.predictAsync(mcDoc.sample.inputs).then(function (p) {
    check(JSON.stringify(p) === JSON.stringify(mcPred), 'multi-output classifier predictAsync');
  }));
  // Target encoders: the original labels, and a multilabel model's outputs named.
  var leDoc = JSON.parse(readText(fixtureDir + 'label_encoder_logistic.lk.json'));
  var le = api.loadModel(leDoc);
  check(same(le.classes, ['setosa', 'versicolor', 'virginica']) && le.outputNames === undefined &&
        JSON.stringify(le.predict(leDoc.sample.inputs)) === JSON.stringify(leDoc.sample.outputs.predict),
    'label encoder: the original labels');
  var mlbDoc = JSON.parse(readText(fixtureDir + 'multilabel_binarizer_ovr.lk.json'));
  var mlb = api.loadModel(mlbDoc);
  check(same(mlb.outputNames, ['food', 'sport', 'tech', 'travel']) && same(mlb.native.outputNames, mlb.outputNames) &&
        same(mlb.outputClasses, [[0, 1], [0, 1], [0, 1], [0, 1]]) && mlb.selfTest().passed,
    'multilabel binarizer: outputNames');
  ['ovr_logistic', 'ovo_logistic', 'calibrated_sigmoid_logistic', 'calibrated_isotonic_forest'].forEach(function (name) {
    var d = JSON.parse(readText(fixtureDir + name + '.lk.json'));
    var model = api.loadModel(d);
    check(model.selfTest().passed && same(model.classes, d.output.classes), name + ': selfTest and classes');
  });
  asyncTests.push(km.transformAsync(kmDoc.sample.inputs).then(function (d) {
    check(JSON.stringify(d) === JSON.stringify(kmDist), 'transformAsync gives the same distances');
  }));
})();

// --- Worklets --------------------------------------------------------------
// runInWorklet does what react-native-worklets does with a captured host
// object: another runtime on another thread wraps the same C++ object.
(function () {
  var lk = globalThis.__learnkit;
  function inWorklet(model, source) {
    return new Promise(function (resolve, reject) {
      runInWorklet(model, source, function (result, error) {
        if (error !== null) reject(new Error(error)); else resolve(result);
      });
    });
  }

  var m = lk.loadModel(classifierText);
  var rowsJson = JSON.stringify(sampleRows);
  var mainProba = Array.from(m.predictProba(sampleRows));

  asyncTests.push(inWorklet(m, 'return JSON.stringify(Array.from(model.predictProba(' + rowsJson + ')));')
    .then(function (r) {
      check(sameBits(JSON.parse(r), mainProba), 'a worklet runtime gets the same bits as the JS runtime');
    }, function (e) { check(false, 'worklet predictProba threw: ' + e.message); }));

  // Both runtimes use the model at once.
  var loop = 'var last; for (var i = 0; i < 2000; i++) last = model.predictProba(' + rowsJson + ');' +
    ' return JSON.stringify(Array.from(last));';
  asyncTests.push(inWorklet(m, loop).then(function (r) {
    check(sameBits(JSON.parse(r), mainProba), 'concurrent worklet calls give the same bits');
  }, function (e) { check(false, 'concurrent worklet calls threw: ' + e.message); }));
  for (var i = 0; i < 2000; i++) m.predictProba(sampleRows);

  // The async methods resolve on the JS runtime, so a worklet can't use them.
  asyncTests.push(inWorklet(m, 'try { model.predictAsync(' + rowsJson + '); return "no error"; }' +
    ' catch (e) { return e.message; }').then(function (r) {
    check(/^\[react-native-learnkit\] predictAsync is not available in a worklet; call predict/.test(r),
      'predictAsync in a worklet throws a clear error (got: ' + r + ')');
  }, function (e) { check(false, 'worklet predictAsync check threw: ' + e.message); }));
  asyncTests.push(inWorklet(m, 'return JSON.stringify([typeof model.predict, typeof model.predictAsync,' +
    ' Object.keys(model).indexOf("predictAsync")]);').then(function (r) {
    check(r === '["function","function",-1]', 'a worklet lists no async methods (got: ' + r + ')');
  }));

  // Disposed on the JS thread while a worklet is using it: the worklet's
  // calls complete until it sees "disposed", and nothing crashes. It starts
  // once the worklets above are done; the JS thread keeps calling for 100 ms
  // so the two overlap, and the check requires calls on both sides.
  var d = lk.loadModel(classifierText);
  asyncTests.push(Promise.all(asyncTests.slice()).then(function () {
    var worklet = inWorklet(d, 'var ok = 0;' +
      ' for (var i = 0; i < 10000000; i++) { try { model.predictProba(' + rowsJson + '); ok++; }' +
      ' catch (e) { if (/disposed/.test(e.message)) return JSON.stringify([ok, true]); throw e; } }' +
      ' return JSON.stringify([ok, false]);');
    var until = performance.now() + 100;
    while (performance.now() < until) d.predictProba(sampleRows);
    d.dispose();
    return worklet;
  }).then(function (r) {
    var c = JSON.parse(r);
    check(c[0] > 0 && c[1] === true, 'dispose during worklet calls: ' + c[0] + ' ran first, then it saw dispose');
  }, function (e) { check(false, 'dispose during worklet calls threw: ' + e.message); }));
})();

// --- Worklet functions -----------------------------------------------------
// The worklet* functions run in the worklet's runtime: the worklets Babel
// plugin copies them there. Here the compiled module itself is evaluated in
// the second runtime, and each result must equal the LearnkitModel method's
// on the JS thread, for every output shape.
(function () {
  print('worklet functions');
  var stubs = {
    react: { useState: function () {}, useEffect: function () {} },
    'react-native': { TurboModuleRegistry: { getEnforcing: function () { throw new Error('no'); } } },
  };
  var cache = {};
  function req(name) {
    if (stubs[name]) return stubs[name];
    var path = LIB + '/' + name.replace(/^\.\//, '') + '.js';
    if (!cache[path]) cache[path] = evalModule(path, req);
    return cache[path];
  }
  var api = req('./index');
  var workletSource = readText(LIB + '/worklet.js');

  // Every function the module exports must be a worklet, or the plugin
  // won't copy it (and what it calls) into the worklet's runtime.
  var moduleSource = readText(LIB + '/../module/worklet.js');
  var declared = moduleSource.match(/export function \w+\([^)]*\)[^{]*\{/g) || [];
  var marked = moduleSource.match(/export function \w+\([^)]*\)[^{]*\{\s*'worklet';/g) || [];
  check(declared.length === 32 && marked.length === declared.length,
    'every worklet.ts function is a worklet (' + marked.length + ' of ' + declared.length + ')');
  // The plugin turns each worklet into a const that captures the worklets
  // it calls as it is defined, so a worklet may only call ones above it.
  var order = [];
  var bodies = {};
  moduleSource.split(/(?=^export function )/m).forEach(function (part) {
    var name = (part.match(/^export function (\w+)/) || [])[1];
    if (!name) return;
    if (order.indexOf(name) < 0) order.push(name);
    bodies[name] = (bodies[name] || '') + part;
  });
  var late = [];
  order.forEach(function (name, i) {
    order.slice(i + 1).forEach(function (later) {
      if (new RegExp('\\b' + later + '\\(').test(bodies[name].replace(/^export function \w+/, ''))) {
        late.push(name + ' calls ' + later);
      }
    });
  });
  check(late.length === 0, 'worklet.ts calls only worklets defined above the caller (' + late.join(', ') + ')');
  ['workletPredict', 'workletPredictProba', 'workletDecisionFunction', 'workletTransform', 'workletScoreSamples',
    'workletApply', 'workletPredictLogProba', 'workletInverseTransform', 'workletDecisionPath', 'workletKneighbors',
    'workletRadiusNeighbors', 'workletStagedPredict', 'workletStagedPredictProba',
    'workletStagedDecisionFunction', 'workletPredictJointLogProba'].forEach(function (name) {
    check(typeof api[name] === 'function', name + ' is exported');
  });

  function plain(v) {
    if (v instanceof Float64Array) return Array.from(v);
    if (Array.isArray(v)) return v.map(plain);
    return v;
  }
  // Runs `call` (an expression over W, the worklet module, and `model`, the
  // native model) in a worklet runtime and compares it with `expected`.
  function compare(name, lkModel, call, expected) {
    var src = 'var exports = {}; (function (module, exports) {\n' + workletSource + '\n})({ exports: exports }, exports);' +
      ' var W = exports; var v = ' + call + ';' +
      ' function plain(v) { if (v instanceof Float64Array) return Array.from(v);' +
      ' if (Array.isArray(v)) return v.map(plain); return v; }' +
      ' return JSON.stringify([plain(v), v instanceof Float64Array]);';
    asyncTests.push(new Promise(function (resolve) {
      runInWorklet(lkModel.worklet, src, function (result, error) {
        if (error !== null) {
          check(false, name + ' threw in a worklet: ' + error);
        } else {
          var want = JSON.stringify([plain(expected), expected instanceof Float64Array]);
          check(result === want, name + ' in a worklet matches the JS thread' +
            (result === want ? '' : ' (got ' + result.slice(0, 200) + ', want ' + want.slice(0, 200) + ')'));
        }
        resolve();
      });
    }));
  }
  function fixture(name) {
    var doc = JSON.parse(readText(FIXTURES + '/../fixtures/' + name + '.lk.json'));
    return { model: api.loadModel(doc), rows: doc.sample.inputs };
  }
  function matrix(model, rows) {
    var names = model.featureNames;
    var out = new Float64Array(rows.length * names.length);
    rows.forEach(function (row, r) {
      names.forEach(function (n, j) { out[r * names.length + j] = row[n] === null ? NaN : row[n]; });
    });
    return out;
  }

  // Binary classifier with string labels: labels, probabilities, one
  // decision score per row; Float64Array in, Float64Array out.
  var bin = fixture('logistic_string_labels');
  var binJson = JSON.stringify(bin.rows);
  var binMatrix = matrix(bin.model, bin.rows);
  compare('workletPredict (string labels)', bin.model, 'W.workletPredict(model, ' + binJson + ')',
    bin.model.predict(bin.rows));
  compare('workletPredictProba', bin.model, 'W.workletPredictProba(model, ' + binJson + ')',
    bin.model.predictProba(bin.rows));
  compare('workletPredictProba (Float64Array)', bin.model,
    'W.workletPredictProba(model, new Float64Array(' + JSON.stringify(Array.from(binMatrix)) + '))',
    bin.model.predictProba(binMatrix));
  compare('workletPredictLogProba', bin.model, 'W.workletPredictLogProba(model, ' + binJson + ')',
    bin.model.predictLogProba(bin.rows));
  compare('workletDecisionFunction (binary)', bin.model, 'W.workletDecisionFunction(model, ' + binJson + ')',
    bin.model.decisionFunction(bin.rows));
  var gp = fixture('gaussian_process_two_targets');
  compare('workletPredict (returnStd)', gp.model,
    'W.workletPredict(model, ' + JSON.stringify(gp.rows) + ', { returnStd: true })',
    gp.model.predict(gp.rows, { returnStd: true }));
  compare('workletPredict (returnCov)', gp.model,
    'W.workletPredict(model, ' + JSON.stringify(gp.rows) + ', { returnCov: true })',
    gp.model.predict(gp.rows, { returnCov: true }));
  var lw = fixture('ledoit_wolf');
  compare('workletMahalanobis', lw.model, 'W.workletMahalanobis(model, ' + JSON.stringify(lw.rows) + ')',
    lw.model.mahalanobis(lw.rows));
  var nb = fixture('gaussian_nb');
  compare('workletPredictJointLogProba', nb.model,
    'W.workletPredictJointLogProba(model, ' + JSON.stringify(nb.rows) + ')', nb.model.predictJointLogProba(nb.rows));

  // Multiclass: a decision score per class.
  var multi = fixture('logistic_multinomial');
  compare('workletDecisionFunction (multiclass)', multi.model,
    'W.workletDecisionFunction(model, ' + JSON.stringify(multi.rows) + ')', multi.model.decisionFunction(multi.rows));

  // Regressor: values, no labels.
  var reg = fixture('ridge');
  compare('workletPredict (regressor)', reg.model, 'W.workletPredict(model, ' + JSON.stringify(reg.rows) + ')',
    reg.model.predict(reg.rows));

  // Transform with category strings out, and a numeric transform.
  var strings = fixture('simple_imputer_strings');
  compare('workletTransform (strings)', strings.model,
    'W.workletTransform(model, ' + JSON.stringify(strings.rows) + ')', strings.model.transform(strings.rows));
  var scaler = fixture('standard_scaler');
  compare('workletTransform (numbers)', scaler.model,
    'W.workletTransform(model, ' + JSON.stringify(scaler.rows) + ')', scaler.model.transform(scaler.rows));

  // inverse_transform: row objects with category strings, and a Float64Array.
  var oheDocW = JSON.parse(readText(FIXTURES + '/../fixtures/one_hot_encoder.lk.json'));
  var oheW = api.loadModel(oheDocW);
  compare('workletInverseTransform (strings)', oheW,
    'W.workletInverseTransform(model, ' + JSON.stringify(oheDocW.sample.outputs.transform) + ')',
    oheW.inverseTransform(oheDocW.sample.outputs.transform));
  var scaledW = new Float64Array([].concat.apply([], scaler.model.transform(scaler.rows)));
  compare('workletInverseTransform (Float64Array)', scaler.model,
    'W.workletInverseTransform(model, new Float64Array(' + JSON.stringify(Array.from(scaledW)) + '))',
    scaler.model.inverseTransform(scaledW));

  var iso = fixture('isolation_forest');
  compare('workletScoreSamples', iso.model, 'W.workletScoreSamples(model, ' + JSON.stringify(iso.rows) + ')',
    iso.model.scoreSamples(iso.rows));
  var tree = fixture('decision_tree_classifier');
  compare('workletApply', tree.model, 'W.workletApply(model, ' + JSON.stringify(tree.rows) + ')',
    tree.model.apply(tree.rows));
  compare('workletDecisionPath', tree.model, 'W.workletDecisionPath(model, ' + JSON.stringify(tree.rows) + ')',
    tree.model.decisionPath(tree.rows));
  // The single-row forms added in 0.23 give the batch's first row.
  var forestOne = fixture('isolation_forest');
  var json = JSON.stringify;
  check(json(tree.model.applyOne(tree.rows[0])) === json(tree.model.apply(tree.rows)[0]) &&
        Array.isArray(tree.model.applyOne(tree.rows[0])), 'applyOne');
  check(forestOne.model.scoreSamplesOne(forestOne.rows[0]) === forestOne.model.scoreSamples(forestOne.rows)[0] &&
        typeof forestOne.model.scoreSamplesOne(forestOne.rows[0]) === 'number', 'scoreSamplesOne');
  check(forestOne.model.decisionFunctionOne(forestOne.rows[0]) === forestOne.model.decisionFunction(forestOne.rows)[0] &&
        typeof forestOne.model.decisionFunctionOne(forestOne.rows[0]) === 'number',
    'decisionFunctionOne: a number where each row has one score');
  var manyClasses = fixture('gradient_boosting_multiclass');
  check(json(manyClasses.model.decisionFunctionOne(manyClasses.rows[0])) ===
        json(manyClasses.model.decisionFunction(manyClasses.rows)[0]) &&
        manyClasses.model.decisionFunctionOne(manyClasses.rows[0]).length === manyClasses.model.classes.length,
    'decisionFunctionOne: a score per class beyond two');
  var near = fixture('nearest_neighbors_manhattan');
  compare('workletKneighbors', near.model, 'W.workletKneighbors(model, ' + JSON.stringify(near.rows) + ')',
    near.model.kneighbors(near.rows));
  var boosted = fixture('gradient_boosting_multiclass');
  compare('workletStagedPredict', boosted.model, 'W.workletStagedPredict(model, ' + JSON.stringify(boosted.rows) + ')',
    boosted.model.stagedPredict(boosted.rows));
  compare('workletStagedPredictProba', boosted.model,
    'W.workletStagedPredictProba(model, ' + JSON.stringify(boosted.rows) + ')',
    boosted.model.stagedPredictProba(boosted.rows));
  compare('workletStagedDecisionFunction', boosted.model,
    'W.workletStagedDecisionFunction(model, ' + JSON.stringify(boosted.rows) + ')',
    boosted.model.stagedDecisionFunction(boosted.rows));
  compare('workletRadiusNeighbors', near.model, 'W.workletRadiusNeighbors(model, ' + JSON.stringify(near.rows) + ')',
    near.model.radiusNeighbors(near.rows));
  var multi = fixture('multi_output_forest');
  compare('workletPredict (multi-output)', multi.model, 'W.workletPredict(model, ' + JSON.stringify(multi.rows) + ')',
    multi.model.predict(multi.rows));
  var labels = fixture('multi_output_classifier_tree');
  compare('workletPredict (multi-output classifier)', labels.model,
    'W.workletPredict(model, ' + JSON.stringify(labels.rows) + ')', labels.model.predict(labels.rows));

  // model.worklet is the native object, and a disposed model refuses it.
  var w = api.loadModel(classifierText);
  check(typeof w.worklet.predict === 'function' && w.worklet.predictAsync !== undefined, 'model.worklet is the native model');
  w.dispose();
  throws(function () { return w.worklet; }, /model has been disposed/, 'model.worklet after dispose');
})();

Promise.all(asyncTests).then(
  function () {
    print(checks + ' checks, ' + failures + ' failures');
    globalThis.__testsDone = true;
  },
  function (e) {
    failures++;
    globalThis.__testFailures = failures;
    print('  FAIL: unhandled rejection ' + (e && e.stack || e));
    globalThis.__testsDone = true;
  }
);

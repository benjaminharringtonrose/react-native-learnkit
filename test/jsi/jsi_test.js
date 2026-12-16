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

function throws(fn, pattern, msg) {
  try {
    fn();
  } catch (e) {
    check(pattern.test(String(e && e.message)), msg + ' (message was: ' + (e && e.message) + ')');
    return;
  }
  check(false, msg + ' (did not throw)');
}

function rejects(promise, pattern, msg) {
  return promise.then(
    function () { check(false, msg + ' (did not reject)'); },
    function (e) { check(pattern.test(String(e && e.message)), msg + ' (message was: ' + (e && e.message) + ')'); }
  );
}

function same(a, b) {
  return JSON.stringify(a) === JSON.stringify(b);
}

var asyncTests = [];
var regressionText = readText(FIXTURES + '/regression_minimal.lk.json');
var classifierText = readText(FIXTURES + '/classifier_with_sample.lk.json');

// --- Raw bindings -----------------------------------------------------------
(function () {
  print('raw bindings');
  var lk = globalThis.__learnkit;
  check(typeof lk === 'object', '__learnkit installed');
  check(/^\d+\.\d+\.\d+/.test(lk.version), 'version');
  check(lk.schemaVersion === 1, 'schemaVersion');
  check(Array.isArray(lk.supportedSteps), 'supportedSteps');

  var m = lk.loadModel(classifierText);
  check(m.task === 'classification', 'task');
  check(same(m.classes, ['stay', 'churn']), 'classes');
  check(same(m.featureNames, ['tenure_months', 'plan', 'monthly_spend']), 'featureNames');
  check(same(m.featureTypes, ['number', 'category', 'number']), 'featureTypes');
  check(same(m.methods, ['predict', 'predict_proba']), 'methods');
  check(same(m.steps, []), 'steps');
  check(m.hasSample === true && m.sklearnVersion === '1.10.0', 'sample, sklearnVersion');
  check(Object.keys(m).indexOf('featureNames') >= 0 && Object.keys(m).indexOf('dispose') >= 0,
    'getPropertyNames lists properties');
  throws(function () { m.task = 'x'; }, /^\[react-native-learnkit\] model is read-only/, 'read-only');

  var r = lk.loadModel(readBytes(FIXTURES + '/regression_minimal.lk.json'));
  check(r.task === 'regression' && r.classes === undefined, 'ArrayBuffer source, no classes');
  r.dispose();
  check(r.isDisposed === true && r.task === undefined, 'dispose');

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

  check(api.nativeVersion() === globalThis.__learnkit.version, 'nativeVersion');
  check(Array.isArray(api.supportedSteps()), 'supportedSteps');

  // An imported .lk.json is an object; Metro hands it over already parsed.
  var model = api.loadModel(JSON.parse(classifierText));
  check(model instanceof api.LearnkitModel, 'LearnkitModel');
  check(same(model.classes, ['stay', 'churn']), 'object source');
  check(same(api.loadModel(regressionText).featureNames, ['tenure_months', 'monthly_spend']), 'string source');
  check(api.loadModel(readBytes(FIXTURES + '/regression_minimal.lk.json')).task === 'regression',
    'ArrayBuffer source');
  throws(function () { api.loadModel(7); }, /^\[react-native-learnkit\] model source must be/, 'bad source');

  model.dispose();
  check(model.isDisposed, 'isDisposed');
  throws(function () { return model.task; }, /^\[react-native-learnkit\] model has been disposed/, 'use after dispose');

  asyncTests.push(api.loadModelAsync(JSON.parse(regressionText)).then(function (m) {
    check(m.task === 'regression', 'wrapper loadModelAsync');
  }));
  asyncTests.push(rejects(api.loadModelAsync('nope'), /^\[react-native-learnkit\] /, 'wrapper loadModelAsync rejects'));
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

// Checks for the web entry: the package's TypeScript (lib/commonjs) on the
// C++ core built as WebAssembly. One function, run by two hosts: Node
// (node_test.cjs) and a headless browser (browser_test.mjs). Plain ES2019, no
// imports: a host passes the package and a way to read the test files.
//
//   runChecks(api, files, cold) -> { checks, failures: string[] }
//   cold: the WebAssembly module can't have loaded yet (Node starts the
//   checks at once; a page has usually loaded it by then)
//   files.list() -> fixture file names; files.text(path), files.bytes(path)
//   (an ArrayBuffer); paths are relative to the repository's test/ folder.

/* eslint-disable no-var */
async function runChecks(api, files, cold) {
  var checks = 0;
  var failures = [];
  function check(ok, msg) {
    checks++;
    if (!ok) failures.push(msg);
  }
  var LearnkitErrorClass = api.LearnkitError;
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

  function throws(fn, pattern, msg, code) {
    try {
      fn();
      check(false, msg + ' (did not throw)');
    } catch (e) {
      check(pattern.test(String(e && e.message)), msg + ' (message was: ' + (e && e.message) + ')');
      var problem = codeProblem(e, code);
      if (problem) check(false, msg + problem);
    }
  }
  async function rejects(promise, pattern, msg, code) {
    try {
      await promise;
      check(false, msg + ' (did not reject)');
    } catch (e) {
      check(pattern.test(String(e && e.message)), msg + ' (message was: ' + (e && e.message) + ')');
      var problem = codeProblem(e, code);
      if (problem) check(false, msg + problem);
    }
  }
  // Element by element, arrays within (a row of several targets) too.
  function sameBits(a, b) {
    if (a.length !== b.length) return false;
    for (var i = 0; i < a.length; i++) {
      if (Array.isArray(a[i]) && Array.isArray(b[i]) ? !sameBits(a[i], b[i]) : !Object.is(a[i], b[i])) return false;
    }
    return true;
  }

  // Before the module is ready, a sync load says what to do.
  if (cold) throws(
    function () {
      api.loadModel(files.text('fixtures/linear_regression.lk.json'));
    },
    /^\[react-native-learnkit\] the WebAssembly runtime is still loading: await ready\(\)/,
    'a sync load before ready() explains itself',
  );
  await api.ready();
  check(api.nativeVersion() === api.nativeVersion() && /^\d+\.\d+\.\d+/.test(api.nativeVersion()), 'nativeVersion');
  check(api.supportedSteps().indexOf('XGBClassifier') >= 0, 'supportedSteps');

  // Parity: every fixture's sample, as on iOS and Android (selfTest compares
  // every method with scikit-learn's outputs by the format's parity rule).
  var names = files.list();
  var tested = 0;
  var expectedTested = 0;
  var jointTested = 0;
  var stdTested = 0;
  var covTested = 0;
  var scoreTested = 0;
  var inverseTested = 0;
  var pathsTested = 0;
  var neighborsTested = 0;
  var radiusTested = 0;
  var stagedTested = 0;
  for (var i = 0; i < names.length; i++) {
    var name = names[i];
    if (!/\.lk\.json$/.test(name)) continue;
    var model;
    try {
      model = api.loadModel(files.text('fixtures/' + name));
    } catch (e) {
      check(false, name + ': loads (' + e.message + ')');
      continue;
    }
    var r = model.selfTest();
    check(
      r.passed,
      name + ': selfTest (' + r.failureCount + ' failures, first ' + JSON.stringify(r.failures[0] || null) + ')',
    );
    tested++;

    // Methods a file doesn't carry (predict_log_proba, inverse_transform):
    // scikit-learn's outputs are in <name>.expected.json, with -Infinity for
    // log(0) and a category feature's value as its string.
    var expectedName = name.replace(/\.lk\.json$/, '.expected.json');
    // A step fitted on float32 data (0.22, "fit_dtype"): float32's precision,
    // as selfTest() holds it (docs/model-format.md, "Parity").
    var tol = /"fit_dtype":\s*"float32"/.test(files.text('fixtures/' + name)) ? 1e-5 : 1e-9;
    var expectedDoc = names.indexOf(expectedName) >= 0
      ? JSON.parse(files.text('fixtures/' + expectedName).replace(/-Infinity/g, '"-inf"'))
      : {};
    if (expectedDoc.inverse_transform) {
      var sample = JSON.parse(files.text('fixtures/' + name)).sample;
      var restored = model.inverseTransform(sample.outputs.transform);
      var restoredAsync = await model.inverseTransformAsync(sample.outputs.transform);
      var wrong = 0;
      expectedDoc.inverse_transform.forEach(function (row, r) {
        model.featureNames.forEach(function (f, j) {
          var want = row[j];
          var got = restored[r][f];
          var ok = model.featureTypes[j] !== 'number'
            ? got === want
            : want === null
              ? Number.isNaN(got)
              : want === got || Math.abs(want - got) <= tol * Math.max(Math.abs(want), Math.abs(got)) + tol;
          if (!ok) wrong++;
        });
      });
      check(wrong === 0 && JSON.stringify(restoredAsync) === JSON.stringify(restored),
        name + ': inverseTransform matches scikit-learn, sync and async (' + wrong + ' values differ)');
      inverseTested++;
    }
    if (expectedDoc.kneighbors) {
      // Exact parity, ties included, is selfTest's (C++); here distances
      // within 1e-4 (scikit-learn's BLAS distances, |x|^2 - 2 x.y + |y|^2,
      // can be off by that much near 0 on raw data), and indices equal but
      // among points at the same distance.
      var nInputs = JSON.parse(files.text('fixtures/' + name)).sample.inputs;
      var near = model.kneighbors(nInputs);
      var nearAsync = await model.kneighborsAsync(nInputs);
      var agrees = expectedDoc.kneighbors.every(function (row, r) {
        var k = row.length / 2;
        var d = near.distances[r];
        for (var j = 0; j < k; j++) {
          if (!(Math.abs(row[j] - d[j]) <= 1e-9 * Math.abs(row[j]) + 1e-4)) return false;
          if (row[k + j] === near.indices[r][j]) continue;
          var tied = j === k - 1 || d.some(function (v, jj) { return jj !== j && Math.abs(v - d[j]) <= 1e-4; });
          if (!tied) return false;
        }
        return true;
      });
      check(agrees && JSON.stringify(nearAsync) === JSON.stringify(near),
        name + ': kneighbors matches scikit-learn, sync and async');
      neighborsTested++;
    }
    if (expectedDoc.radius_neighbors) {
      // As kneighbors above; a row's count must match.
      var rInputs = JSON.parse(files.text('fixtures/' + name)).sample.inputs;
      var within = model.radiusNeighbors(rInputs);
      var withinAsync = await model.radiusNeighborsAsync(rInputs);
      var radiusAgrees = expectedDoc.radius_neighbors.every(function (row, r) {
        var n = row[0];
        var d = within.distances[r];
        if (d.length !== n) return false;
        for (var j = 0; j < n; j++) {
          if (!(Math.abs(row[1 + j] - d[j]) <= 1e-9 * Math.abs(row[1 + j]) + 1e-4)) return false;
          if (row[1 + n + j] === within.indices[r][j]) continue;
          var tied = d.some(function (v, jj) { return jj !== j && Math.abs(v - d[j]) <= 1e-4; });
          if (!tied) return false;
        }
        return true;
      });
      check(radiusAgrees && JSON.stringify(withinAsync) === JSON.stringify(within),
        name + ': radiusNeighbors matches scikit-learn, sync and async');
      radiusTested++;
    }
    var stagedNames = [['staged_predict', 'stagedPredict'], ['staged_predict_proba', 'stagedPredictProba'],
      ['staged_decision_function', 'stagedDecisionFunction']];
    for (var si = 0; si < stagedNames.length; si++) {
      var want = expectedDoc[stagedNames[si][0]];
      if (!want) continue;
      // Per row, each stage's values one after another (labels for a
      // classifier's staged_predict).
      var sInputs = JSON.parse(files.text('fixtures/' + name)).sample.inputs;
      var got = model[stagedNames[si][1]](sInputs);
      var gotAsync = await model[stagedNames[si][1] + 'Async'](sInputs);
      // A GradientBoosting init estimator (0.22) runs on float32 rows in
      // scikit-learn, so a probability near 0 or 1 is float32's rounding,
      // which its logit magnifies (or clips): selfTest()'s magnitude() and
      // unsettled() allow for it row by row, and learnkit_test compares
      // these values; here only their shape.
      var initEstimator = /"init_estimator"/.test(files.text('fixtures/' + name));
      var stagedAgrees = want.length === got.length && want.every(function (row, r) {
        var flat = [];
        got[r].forEach(function (stage) { flat = flat.concat(Array.isArray(stage) ? stage : [stage]); });
        return flat.length === row.length && row.every(function (v, j) {
          if (initEstimator && typeof v !== 'string') return Number.isFinite(flat[j]);
          return typeof v === 'string' ? v === flat[j] : Math.abs(v - flat[j]) <= tol * Math.abs(v) + Math.min(tol, 1e-12 * 1e3);
        });
      });
      check(stagedAgrees && JSON.stringify(gotAsync) === JSON.stringify(got),
        name + ': ' + stagedNames[si][1] + ' matches scikit-learn, sync and async');
      stagedTested++;
    }
    if (expectedDoc.decision_path) {
      // The runtime's layout: each tree's path in a slot padded with -1.
      var pathInputs = JSON.parse(files.text('fixtures/' + name)).sample.inputs;
      var want = expectedDoc.decision_path.map(function (row) {
        var trees = [];
        row.forEach(function (v) {
          if (v === 0) trees.push([0]);
          else if (v > 0) trees[trees.length - 1].push(v);
        });
        return trees;
      });
      var paths = model.decisionPath(pathInputs);
      var pathsAsync = await model.decisionPathAsync(pathInputs);
      check(JSON.stringify(paths) === JSON.stringify(want) && JSON.stringify(pathsAsync) === JSON.stringify(want),
        name + ': decisionPath matches scikit-learn, sync and async');
      pathsTested++;
    }
    if (expectedDoc.predict_log_proba) {
      var inputs = JSON.parse(files.text('fixtures/' + name)).sample.inputs;
      var logProba = model.predictLogProba(inputs);
      var bad = 0;
      expectedDoc.predict_log_proba.forEach(function (row, r) {
        row.forEach(function (e, k) {
          var want = e === '-inf' ? -Infinity : e;
          var got = logProba[r][k];
          // A float32 model's log-probability: its probability's tolerance.
          var abs = tol === 1e-9 ? 1e-9 : tol * Math.exp(Math.min(-Math.min(want, got), 700));
          var close = want === got || Math.abs(want - got) <= tol * Math.max(Math.abs(want), Math.abs(got)) + abs;
          if (!close) bad++;
        });
      });
      check(bad === 0, name + ': predictLogProba matches scikit-learn (' + bad + ' values differ)');
      expectedTested++;
    }
    if (expectedDoc.predict_joint_log_proba) {
      var jInputs = JSON.parse(files.text('fixtures/' + name)).sample.inputs;
      var jll = model.predictJointLogProba(jInputs);
      var jllAsync = await model.predictJointLogProbaAsync(jInputs);
      var jBad = 0;
      expectedDoc.predict_joint_log_proba.forEach(function (row, r) {
        row.forEach(function (want, k) {
          var got = jll[r][k];
          if (!(Math.abs(want - got) <= 1e-9 * Math.max(Math.abs(want), Math.abs(got)) + 1e-9)) jBad++;
        });
      });
      check(jBad === 0 && JSON.stringify(jllAsync) === JSON.stringify(jll),
        name + ': predictJointLogProba matches scikit-learn, sync and async (' + jBad + ' values differ)');
      jointTested++;
    }
    // predict(rows, { returnStd }) and { returnCov } (0.19), sync and async.
    var near = function (want, got) {
      return Math.abs(want - got) <= 1e-9 * Math.max(Math.abs(want), Math.abs(got)) + 1e-9;
    };
    var flat = function (v) { return Array.isArray(v) ? [].concat.apply([], v.map(flat)) : [v]; };
    if (expectedDoc.predict_std) {
      var sInputs = JSON.parse(files.text('fixtures/' + name)).sample.inputs;
      var withStd = model.predict(sInputs, { returnStd: true });
      var stdAsync = await model.predictAsync(sInputs, { returnStd: true });
      var wantStd = flat(expectedDoc.predict_std);
      var gotStd = flat(withStd.std);
      check(wantStd.length === gotStd.length && wantStd.every(function (w, k) { return near(w, gotStd[k]); }) &&
        JSON.stringify(stdAsync) === JSON.stringify(withStd),
        name + ': predict({ returnStd }) matches scikit-learn, sync and async');
      stdTested++;
    }
    if (expectedDoc.predict_cov) {
      var cInputs = JSON.parse(files.text('fixtures/' + name)).sample.inputs;
      var withCov = model.predict(cInputs, { returnCov: true });
      var covAsync = await model.predictAsync(cInputs, { returnCov: true });
      var wantCov = flat(expectedDoc.predict_cov);
      var gotCov = flat(withCov.cov);
      // The covariance subtracts k K^-1 k from the prior, so its error grows
      // with K^-1's entries (covarianceScale() in cpp/GaussianProcess.cpp,
      // which selfTest() uses): a smooth kernel (Matern nu=4) makes K
      // ill-conditioned, so a larger absolute term than near()'s.
      var nearCov = function (want, got) {
        return Math.abs(want - got) <= 1e-9 * Math.max(Math.abs(want), Math.abs(got)) + 1e-8;
      };
      check(withCov.cov.length === cInputs.length && wantCov.length === gotCov.length &&
        wantCov.every(function (w, k) { return nearCov(w, gotCov[k]); }) &&
        JSON.stringify(covAsync) === JSON.stringify(withCov),
        name + ': predict({ returnCov }) matches scikit-learn, sync and async');
      covTested++;
    }

    // score (0.20): scikit-learn's score on the sample, with the targets
    // (labels) and weights in the .expected.json; sync and async alike.
    var scSample = expectedDoc.score ? JSON.parse(files.text('fixtures/' + name)).sample : null;
    // A row a tie decides (which selfTest skips) may be predicted the
    // other way: then accuracy can't be compared.
    var tied = scSample && model.task === 'classification' &&
      JSON.stringify(model.predict(scSample.inputs)) !== JSON.stringify(scSample.outputs.predict);
    if (expectedDoc.score && !tied) {
      var sc = expectedDoc.score;
      var scInputs = scSample.inputs;
      var scoreNear = function (want, got) {
        if (want === null) return Number.isNaN(got); // NaN is null
        return Math.abs(want - got) <= 1e-7 * Math.max(1, Math.abs(want));
      };
      var plain = model.score(scInputs, sc.y === null ? undefined : sc.y);
      var plainAsync = await model.scoreAsync(scInputs, sc.y === null ? undefined : sc.y);
      var scoreOk = model.methods.indexOf('score') >= 0 && scoreNear(sc.value, plain) && Object.is(plainAsync, plain);
      if (sc.weights) {
        var weighted = model.score(scInputs, sc.y === null ? undefined : sc.y, { sampleWeight: sc.weights });
        scoreOk = scoreOk && scoreNear(sc.weighted, weighted);
      }
      check(scoreOk, name + ': score matches scikit-learn, sync and async (' + plain + ' for ' + sc.value + ')');
      scoreTested++;
    }

    // The library's own file gives the same bits as the export.
    var nativeName = names.filter(function (n) {
      return n.indexOf(name.replace(/\.lk\.json$/, '') + '.model.') === 0;
    })[0];
    if (nativeName) {
      var doc = JSON.parse(files.text('fixtures/' + name));
      var X = [];
      doc.sample.inputs.forEach(function (row) {
        model.featureNames.forEach(function (f) {
          X.push(row[f] === null ? NaN : row[f]);
        });
      });
      // Row objects where a feature is a string (a CatBoost category).
      var strings = X.some(function (v) {
        return typeof v === 'string';
      });
      var matrix = strings ? doc.sample.inputs : new Float64Array(X);
      var lib = api.loadModel(files.bytes('fixtures/' + nativeName));
      model.methods.forEach(function (method) {
        var fn = { predict: 'predict', predict_proba: 'predictProba', decision_function: 'decisionFunction', apply: 'apply' }[method];
        if (fn) check(sameBits(lib[fn](matrix), model[fn](matrix)), nativeName + ': ' + fn + ' as the export');
      });
    }
    model.dispose();
  }
  check(tested > 200, 'ran the fixtures (' + tested + ')');
  check(expectedTested >= 60, 'checked predictLogProba on the fixtures that have it (' + expectedTested + ')');
  check(jointTested >= 15, 'checked predictJointLogProba on the fixtures that have it (' + jointTested + ')');
  check(stdTested >= 11, 'checked predict({ returnStd }) on the fixtures that have it (' + stdTested + ')');
  check(covTested >= 9, 'checked predict({ returnCov }) on the fixtures that have it (' + covTested + ')');
  check(scoreTested >= 400, 'checked score on the fixtures that have it (' + scoreTested + ')');
  check(neighborsTested >= 12, 'checked kneighbors on the fixtures that have it (' + neighborsTested + ')');
  check(stagedTested >= 30, 'checked the staged methods on the fixtures that have them (' + stagedTested + ')');
  check(radiusTested >= 12, 'checked radiusNeighbors on the fixtures that have it (' + radiusTested + ')');
  check(pathsTested >= 16, 'checked decisionPath on the fixtures that have it (' + pathsTested + ')');
  check(inverseTested >= 25, 'checked inverseTransform on the fixtures that have it (' + inverseTested + ')');

  // A classifier with several outputs.
  var mcDoc = JSON.parse(files.text('fixtures/multi_output_classifier_churn.lk.json'));
  var mc = api.loadModel(files.text('fixtures/multi_output_classifier_churn.lk.json'));
  check(mc.classes === undefined && JSON.stringify(mc.outputClasses) === JSON.stringify(mcDoc.output.classes) &&
        mc.targets === 2, 'multi-output classifier: outputClasses');
  check(JSON.stringify(mc.predict(mcDoc.sample.inputs)) === JSON.stringify(mcDoc.sample.outputs.predict),
    'multi-output classifier predict: labels per row');
  check(JSON.stringify(await mc.predictAsync(mcDoc.sample.inputs)) === JSON.stringify(mcDoc.sample.outputs.predict),
    'multi-output classifier predictAsync');
  mc.dispose();
  var mlb = api.loadModel(files.text('fixtures/multilabel_binarizer_ovr.lk.json'));
  check(JSON.stringify(mlb.outputNames) === JSON.stringify(['food', 'sport', 'tech', 'travel']),
    'multilabel binarizer: outputNames');
  check(api.loadModel(files.text('fixtures/label_encoder_logistic.lk.json')).outputNames === undefined,
    'outputNames: undefined without names');
  mlb.dispose();

  // The wrapper on the web: row objects, category strings, transform strings.
  var churn = api.loadModel(files.text('fixtures/column_transformer_logistic.lk.json'));
  var churnDoc = JSON.parse(files.text('fixtures/column_transformer_logistic.lk.json'));
  var rows = churnDoc.sample.inputs;
  var p = churn.predictProba(rows);
  check(Array.isArray(p) && p.length === rows.length && p[0].length === churn.classes.length, 'predictProba on rows');
  var hostileWanted = JSON.stringify(churn.predict(rows));
  // Hostile inputs: the wrapper's sync methods with values no app should
  // pass. Each call returns or throws the library's own error (prefixed, with
  // a code); only an input's own getter may throw anything else.
  (function () {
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
      'kneighbors', 'scoreSamples', 'stagedPredict'].forEach(function (n) { names.push(n); });
    var calls = 0, bad = [];
    names.forEach(function (name) {
      hostile.forEach(function (value, i) {
        calls++;
        try {
          churn[name](value);
        } catch (e) {
          if (e === own) return;
          var message = String(e && e.message);
          if (message.indexOf('[react-native-learnkit] ') !== 0 || typeof e.code !== 'string') {
            if (bad.length < 8) bad.push(name + '(#' + i + '): ' + message + (e && e.code ? '' : ' (no code)'));
          }
        }
      });
    });
    check(bad.length === 0 && calls > 200, 'hostile inputs: every call returns or throws a LearnkitError (' + calls + ' calls): ' + bad.join('; '));
    check(JSON.stringify(churn.predict(rows)) === hostileWanted, 'hostile inputs: the model still predicts the same afterwards');
  })();
  check(churn.predictOne(rows[0]) === churn.predict([rows[0]])[0], 'predictOne');
  var asyncP = await churn.predictProbaAsync(rows);
  check(JSON.stringify(asyncP) === JSON.stringify(p), 'predictProbaAsync gives the sync bits');
  // Booleans (0.22): true and false in a row read as 1 and 0, and boolean
  // class labels come back as true and false, sync and async.
  var flagsDoc = JSON.parse(files.text('fixtures/boolean_labels_logistic.lk.json'));
  var flags = api.loadModel(files.text('fixtures/boolean_labels_logistic.lk.json'));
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
  check(JSON.stringify(await flags.predictAsync(asBooleans)) === JSON.stringify(flagLabels),
    'predictAsync reads booleans as the sync call does');
  var oneClass = api.loadModel(files.text('fixtures/one_class_tree.lk.json'));
  check(JSON.stringify(oneClass.classes) === '["stay"]' &&
    JSON.stringify(oneClass.predictProba(
      JSON.parse(files.text('fixtures/one_class_tree.lk.json')).sample.inputs.slice(0, 2))) === '[[1],[1]]',
    'a classifier fitted on one class predicts it, with probability 1');
  // FeatureHasher (0.20): hashed features read by the web's reader (and the
  // worker's) give scikit-learn's bits; what isn't an object or array is
  // refused, as the bindings refuse it.
  var fhDoc = JSON.parse(files.text('fixtures/feature_hasher_dict.lk.json'));
  var fh = api.loadModel(fhDoc);
  check(fh.featureTypes[0] === 'hashed', 'a FeatureHasher model takes a hashed feature');
  check(
    JSON.stringify(fh.decisionFunction(fhDoc.sample.inputs)) === JSON.stringify(fhDoc.sample.outputs.decision_function),
    'FeatureHasher dict rows: decision_function as scikit-learn',
  );
  check(
    JSON.stringify(await fh.decisionFunctionAsync(fhDoc.sample.inputs)) ===
      JSON.stringify(fhDoc.sample.outputs.decision_function),
    'FeatureHasher dict rows, async: decision_function as scikit-learn',
  );
  var fhtDoc = JSON.parse(files.text('fixtures/feature_hasher_transform.lk.json'));
  var fht = api.loadModel(fhtDoc);
  check(
    JSON.stringify(fht.transform([{ features: { age: NaN, member: true } }])) ===
      JSON.stringify(fhtDoc.sample.outputs.transform.slice(-1)),
    'FeatureHasher: NaN and booleans as scikit-learn',
  );
  throws(function () { fh.predict([{ features: 'paris' }]); },
    /row 0: 'features' must be an object or an array or null \(got a string\)/, 'a hashed feature refuses a string');
  throws(function () { fh.predict([{ features: { f: function () {} } }]); }, /'features' holds a function/,
    'a hashed feature refuses a function');
  throws(function () { fh.predict([{ features: { city: ['a'] } }]); }, /whose value isn't a number or a string/,
    'a hashed feature refuses a list as a value');
  throws(function () { fh.predict(new Float64Array(1)); }, /this model has hashed features \('features'\)/,
    "a Float64Array can't hold hashed features");

  // A DictVectorizer's keys are optional features: a row may leave them out.
  var dvDoc = JSON.parse(files.text('fixtures/dict_vectorizer.lk.json'));
  var dv = api.loadModel(dvDoc);
  check(
    JSON.stringify(dv.optionalFeatures) === JSON.stringify(dvDoc.input.features.map(function (f) { return f.name; })) &&
      churn.optionalFeatures.length === 0,
    'optionalFeatures',
  );
  check(
    JSON.stringify(dv.transform(dvDoc.sample.inputs)) === JSON.stringify(dvDoc.sample.outputs.transform),
    'rows that leave keys out transform as scikit-learn does',
  );
  check(
    JSON.stringify(dv.transformOne({ city: 'paris' })) ===
      JSON.stringify(dv.transformOne({ city: 'paris', age: 0, spend: 0, visits: 0, plan: 'not-a-plan' })),
    'a left-out key is 0, or a string the model does not know',
  );
  check(
    JSON.stringify(await dv.transformAsync([{}, { city: 'rome' }])) === JSON.stringify(dv.transform([{}, { city: 'rome' }])),
    'transformAsync with left-out keys',
  );
  throws(
    function () {
      churn.predict([{}]);
    },
    /^\[react-native-learnkit\] row 0 has no '/,
    'a missing feature',
  );
  check(churn.numFeatures === churn.featureNames.length && churn.numFeatures > 0, 'numFeatures');
  throws(
    function () {
      churn.predict(new Float64Array(churn.featureNames.length));
    },
    /which a Float64Array can't hold/,
    'a Float64Array for category features',
  );
  throws(
    function () {
      churn.scoreSamples(rows);
    },
    /this model has no score_samples \(it supports: /,
    'a method the model lacks',
  );
  throws(
    function () {
      churn.inverseTransform([[1]]);
    },
    /^\[react-native-learnkit\] this model has no inverse_transform \(it supports: /,
    'inverseTransform where there is none',
  );
  throws(
    function () {
      churn.predict(rows, { returnStd: true });
    },
    /^\[react-native-learnkit\] this model has no predict_std \(it supports: /,
    'returnStd where there is none',
  );
  throws(
    function () {
      churn.predict(rows, { returnStd: true, returnCov: true });
    },
    /^\[react-native-learnkit\] predict: at most one of returnStd and returnCov can be requested$/,
    'returnStd and returnCov together',
  );
  var lw = api.loadModel(files.text('fixtures/ledoit_wolf.lk.json'));
  var lwDoc = JSON.parse(files.text('fixtures/ledoit_wolf.lk.json'));
  check(
    lw.task === 'covariance' &&
      JSON.stringify(await lw.mahalanobisAsync(lwDoc.sample.inputs)) === JSON.stringify(lw.mahalanobis(lwDoc.sample.inputs)),
    'mahalanobis on a covariance estimator, sync and async',
  );
  var scaler = api.loadModel(files.text('fixtures/standard_scaler.lk.json'));
  throws(
    function () {
      scaler.inverseTransform([[1]]);
    },
    /^\[react-native-learnkit\] row 0 must be an array of \d+ numbers \(transform's output columns\)/,
    'inverseTransform: a row of the wrong width',
  );
  throws(
    function () {
      scaler.worklet.inverseTransform(new Float64Array(scaler.featureNamesOut.length + 1));
    },
    /^\[react-native-learnkit\] Float64Array length \d+ is not a multiple of the model's \d+ transform output columns/,
    'native inverseTransform: a Float64Array of the wrong length',
  );
  throws(
    function () {
      scaler.worklet.inverseTransform([[1]]);
    },
    /^\[react-native-learnkit\] inverse_transform takes a Float64Array of rows \* \d+ values/,
    'native inverseTransform takes only a Float64Array',
  );
  var scaledRows = scaler.transform(JSON.parse(files.text('fixtures/standard_scaler.lk.json')).sample.inputs);
  var scaledMatrix = new Float64Array([].concat.apply([], scaledRows));
  var restoredMatrix = scaler.inverseTransform(scaledMatrix);
  check(
    restoredMatrix instanceof Float64Array && sameBits(restoredMatrix, await scaler.inverseTransformAsync(scaledMatrix)),
    'inverseTransform on a Float64Array, sync and async',
  );
  var kbins = api.loadModel(files.text('fixtures/kbins_ordinal_quantile.lk.json'));
  throws(
    function () {
      kbins.inverseTransform([kbins.featureNamesOut.map(function () { return 99; })]);
    },
    /^\[react-native-learnkit\] row 0: '[^']+' has bin 99 but step 0 \(KBinsDiscretizer\) has bins 0 to \d+/,
    'inverseTransform: a bin out of range',
  );

  var encoder = api.loadModel(files.text('fixtures/simple_imputer_strings.lk.json'));
  var encDoc = JSON.parse(files.text('fixtures/simple_imputer_strings.lk.json'));
  var t = encoder.transform(encDoc.sample.inputs);
  check(
    t.some(function (row) {
      return row.some(function (v) {
        return typeof v === 'string';
      });
    }),
    'transform gives category strings back',
  );

  // Binary files (.lkb, 0.19): each fixture's twin, bit for bit, sync and
  // async (the Web Worker).
  var binaries = names.filter(function (n) {
    return /\.lkb$/.test(n);
  });
  for (var bi = 0; bi < binaries.length; bi++) {
    var bname = binaries[bi];
    var jsonName = bname.replace(/\.lkb$/, '.lk.json');
    var bin = await api.loadModelAsync(files.bytes('fixtures/' + bname));
    var ref = api.loadModel(files.text('fixtures/' + jsonName));
    var bRows = JSON.parse(files.text('fixtures/' + jsonName)).sample.inputs;
    var bt = bin.selfTest();
    // The wrapper's call for each method (predict_std and predict_cov are
    // predict's options).
    var callOf = function (model, method) {
      if (method === 'predict_std') return model.predict(bRows, { returnStd: true });
      if (method === 'predict_cov') return model.predict(bRows, { returnCov: true });
      var fn = method.replace(/_(\w)/g, function (_, c) {
        return c.toUpperCase();
      });
      return model[fn](bRows);
    };
    var sameMethods = ref.methods.every(function (method) {
      return method === 'inverse_transform' || method === 'score' || JSON.stringify(callOf(bin, method)) === JSON.stringify(callOf(ref, method));
    });
    var asyncSame =
      JSON.stringify(await bin[ref.methods[0].replace(/_(\w)/g, function (_, c) { return c.toUpperCase(); }) + 'Async'](bRows)) ===
      JSON.stringify(ref[ref.methods[0].replace(/_(\w)/g, function (_, c) { return c.toUpperCase(); })](bRows));
    check(bt.passed && sameMethods && asyncSame, bname + ': selfTest, and every method as ' + jsonName + ', sync and async');
  }
  check(binaries.length >= 19, 'checked the binary fixtures (' + binaries.length + ')');

  // Bytes, Uint8Array, iterationRange, dispose, files.
  var ubj = files.bytes('fixtures/xgb_classifier_multiclass.model.ubj');
  var fromBuffer = api.loadModel(ubj);
  var padded = new Uint8Array(ubj.byteLength + 16);
  padded.set(new Uint8Array(ubj), 8);
  var fromView = api.loadModel(padded.subarray(8, 8 + ubj.byteLength));
  var x = new Float64Array([5.1, 3.5, 1.4, 0.2]);
  check(sameBits(fromView.predictProba(x), fromBuffer.predictProba(x)), 'a Uint8Array source');
  // CatBoost's own JSON: categorical features are strings in the rows.
  var cbDoc = JSON.parse(files.text('fixtures/catboost_categories.lk.json'));
  var cbRef = api.loadModel(cbDoc);
  var cbFile = api.loadModel(files.text('fixtures/catboost_categories.model.json'));
  var cbRows = cbDoc.sample.inputs;
  check(
    cbFile.task === 'classification' &&
      JSON.stringify(cbFile.featureNames) === JSON.stringify(cbRef.featureNames) &&
      JSON.stringify(cbFile.predictProba(cbRows)) === JSON.stringify(cbRef.predictProba(cbRows)) &&
      JSON.stringify(cbFile.decisionFunction(cbRows)) === JSON.stringify(cbDoc.sample.outputs.decision_function),
    "a CatBoost JSON model: string categories, CatBoost's raw scores",
  );
  var cbPart = api.loadModel(files.text('fixtures/catboost_categories.model.json'), { iterationRange: [0, 3] });
  check(
    JSON.stringify(cbPart.decisionFunction(cbRows)) !== JSON.stringify(cbFile.decisionFunction(cbRows)),
    'iterationRange on a CatBoost model',
  );
  var limit = JSON.parse(files.text('library/xgb_iteration_limit.expected.json'));
  var limitX = new Float64Array(
    [].concat.apply(
      [],
      limit.input.map(function (r) {
        return r.map(function (v) {
          return v === null ? NaN : v;
        });
      }),
    ),
  );
  var five = api.loadModel(files.text('library/xgb_iteration_limit.json'), { iterationRange: [0, 5] });
  check(sameBits(five.decisionFunction(limitX), [].concat.apply([], limit.raw)), 'iterationRange');
  throws(
    function () {
      api.loadModel(files.text('library/xgb_iteration_limit.json'), { iterationRange: [0, 99] });
    },
    /iterationRange \[0, 99\] must be whole numbers/,
    'iterationRange past the rounds',
  );
  fromBuffer.dispose();
  check(fromBuffer.isDisposed, 'dispose');
  throws(
    function () {
      fromBuffer.predict(x);
    },
    /^\[react-native-learnkit\] model has been disposed/,
    'a disposed model',
  );
  throws(
    function () {
      api.loadModelFromFile('/tmp/model.lk.json');
    },
    /reads a file, and the web has none/,
    'loadModelFromFile on the web',
  );
  await rejects(api.loadModelAsync('{"format": "nope"}'), /^\[react-native-learnkit\] /, 'a bad model rejects');
  // Error codes (throws() and rejects() check every error's): the ones a
  // message doesn't settle, from the page and from the worker, and the class.
  var E = api.LearnkitError;
  var linearText = files.text('fixtures/linear_regression.lk.json');
  throws(function () { api.loadModel('{"format": '); }, /^\[react-native-learnkit\] /, 'code: a cut-short file', 'bad_file');
  throws(
    function () { api.loadModel(linearText.replace('"LinearRegression"', '"StepFromTheFuture"')); },
    /is not supported by this version/, 'code: an unknown step', 'unsupported');
  await rejects(api.loadModelAsync('{"format": '), /^\[react-native-learnkit\] /, 'code: a bad file in the worker', 'bad_file');
  await rejects(
    api.loadModelAsync(linearText.replace('"LinearRegression"', '"StepFromTheFuture"')),
    /is not supported by this version/, 'code: an unknown step in the worker', 'unsupported');
  await rejects(api.loadModelAsync(linearText, { sha256: '0'.repeat(64) }), /the file's SHA-256 is/,
    'code: another hash in the worker', 'hash_mismatch');
  var made = new E('io', 'gone');
  check(made instanceof E && made instanceof Error && made.code === 'io' && made.message === '[react-native-learnkit] gone' &&
        !(new Error('[react-native-learnkit] x') instanceof E) && !(null instanceof E),
    'LearnkitError: an Error with the prefix and a code');
  var loaded = await api.loadModelAsync(files.text('fixtures/linear_regression.lk.json'));
  check(loaded.selfTest().passed, 'loadModelAsync');
  throws(
    function () {
      api.loadModel(files.text('fixtures/linear_regression.lk.json'), { sha256: '0'.repeat(64) });
    },
    /the file's SHA-256 is [0-9a-f]{64}, not the expected/,
    'sha256 is checked',
  );
  // An empty hash (a server that sent none) is refused, not skipped.
  throws(
    function () {
      api.loadModel(files.text('fixtures/linear_regression.lk.json'), { sha256: '' });
    },
    /^\[react-native-learnkit\] the expected SHA-256 must be 64 hex digits, not ''$/,
    'an empty sha256 is refused',
  );
  await rejects(
    api.loadModelAsync(files.text('fixtures/linear_regression.lk.json'), { sha256: '' }),
    /^\[react-native-learnkit\] the expected SHA-256 must be 64 hex digits, not ''$/,
    'loadModelAsync: an empty sha256 is refused',
  );

  // The Web Worker (where the host has one): loadModelAsync parses there, the
  // *Async calls compute there, and the page loads the model only for a sync
  // call; every path gives the same bits.
  var forestText = files.text('fixtures/random_forest_classifier.lk.json');
  var forest = await api.loadModelAsync(forestText);
  var nf = forest.featureNames.length;
  var big = new Float64Array(20000 * nf);
  for (var k = 0; k < big.length; k++) big[k] = (k % 17) / 3;
  var bigCopy = big.slice();
  var asyncBits = await forest.predictProbaAsync(big);
  check(sameBits(big, bigCopy), 'an async call leaves the caller\'s Float64Array as it was');
  check(sameBits(asyncBits, forest.predictProba(big)), 'async (worker) and sync (page) give the same bits');
  var st = await forest.selfTestAsync();
  check(st.passed, 'selfTestAsync');
  var tAsync = await encoder.transformAsync(encDoc.sample.inputs);
  check(JSON.stringify(tAsync) === JSON.stringify(t), 'transformAsync gives the strings back');
  await rejects(churn.scoreSamplesAsync(rows), /^\[react-native-learnkit\] this model has no score_samples/, 'an async call to a missing method rejects');
  await rejects(api.loadModelAsync('{"format": "nope"}'), /^\[react-native-learnkit\] /, 'a bad model rejects from the worker');
  if (typeof Worker !== 'undefined') {
    // Off the page's thread: a timer set after a large async call fires before
    // the call resolves.
    var order = [];
    var heavy = new Float64Array(400000 * nf);
    for (var h = 0; h < heavy.length; h++) heavy[h] = (h % 13) / 2;
    var call = forest.predictProbaAsync(heavy).then(function () {
      order.push('call');
    });
    await new Promise(function (ok) {
      setTimeout(function () {
        order.push('timer');
        ok();
      }, 0);
    });
    await call;
    check(order[0] === 'timer', 'a large async call runs in the Web Worker, not on the page (' + order.join(', ') + ')');
  }
  // dispose() while async calls run: they finish normally (in the worker),
  // and later calls throw. A first predictAsync gives labels.
  var during = await api.loadModelAsync(forestText);
  var someRows = JSON.parse(forestText).sample.inputs;
  var labelsWanted = JSON.stringify(forest.predict(someRows));
  var inFlight = [during.predictAsync(someRows), during.predictProbaAsync(big)];
  during.dispose();
  check(during.isDisposed, 'dispose during async calls: isDisposed at once');
  try {
    var finished = await Promise.all(inFlight);
    check(JSON.stringify(finished[0]) === labelsWanted && finished[1].length === asyncBits.length,
      'dispose during async calls: they finish normally, with labels');
  } catch (e) {
    check(false, 'dispose during async calls rejected: ' + e.message);
  }
  await rejects(forest.predictAsync(someRows[0]), /input must be an array of row objects or a Float64Array/,
    'predictAsync(row) rejects, as predict(row) throws');
  forest.dispose();
  await rejects(forest.predictAsync(big), /model has been disposed/, 'an async call on a disposed model');

  return { checks: checks, failures: failures };
}

if (typeof module !== 'undefined') module.exports = { runChecks: runChecks };

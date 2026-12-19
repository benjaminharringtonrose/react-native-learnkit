// The benchmark's measures for the web build (WebAssembly), in a browser
// tab: the same models as the app, fetched as an app would fetch them.
// `api` is the library; `get(path)` gives { text, bytes } of a model file.
export async function runWebBench(api, get, data, log) {
  const now = () => performance.now();
  const ms = (v) => `${v.toFixed(v < 10 ? 2 : 1)} ms`;
  const us = (v) => `${v.toFixed(v < 10 ? 2 : v < 100 ? 1 : 0)} µs`;
  const median = (v) => [...v].sort((a, b) => a - b)[Math.floor(v.length / 2)];
  const sections = [];
  const add = (title, measures) => {
    sections.push({ title, measures });
    log(JSON.stringify({ title, measures }));
  };
  const perCall = (call, n, budget = 120) => {
    let best = Infinity;
    const until = now() + budget;
    do {
      const t = now();
      for (let i = 0; i < n; i++) call();
      best = Math.min(best, ((now() - t) * 1000) / n);
    } while (now() < until);
    return best;
  };
  const timed = async (f) => {
    const t = now();
    const value = await f();
    return { value, ms: now() - t };
  };
  /** The longest gap between timer ticks while `work` runs. */
  const stall = async (work) => {
    let running = true, last = now(), longest = 0;
    const channel = new MessageChannel();
    channel.port1.onmessage = () => {
      const t = now();
      longest = Math.max(longest, t - last);
      last = t;
      if (running) channel.port2.postMessage(0);
    };
    channel.port2.postMessage(0);
    await new Promise((r) => setTimeout(r, 20));
    last = now();
    longest = 0;
    const r = await timed(work);
    running = false;
    longest = Math.max(longest, now() - last);
    return { ...r, stall: longest };
  };
  const loads = async (source, n = 5) => {
    const all = [];
    for (let i = 0; i < n; i++) {
      const r = await timed(() => api.loadModelAsync(source));
      r.value.dispose();
      all.push(r.ms);
    }
    return { median: median(all), note: all.map((v) => v.toFixed(0)).join(', ') };
  };

  const t0 = now();
  await api.ready();
  add('Start', [{ name: 'ready() (the WebAssembly module compiled and instantiated)', value: ms(now() - t0) }]);

  // The churn pipeline.
  const churnText = (await get('src/models/churn.lk.json')).text;
  const churnLoad = await loads(churnText);
  const churn = api.loadModel(churnText);
  const rows = data.testRows.rows;
  const proba = churn.predictProba(rows);
  const col = churn.classes.indexOf('churn');
  let largest = 0;
  data.testRows.expectedChurn.forEach((w, i) => (largest = Math.max(largest, Math.abs(proba[i][col] - w))));
  const batch = Array.from({ length: 10000 }, (_, i) => rows[i % rows.length]);
  const sync = await timed(() => churn.predictProba(batch));
  const asyncBatch = await stall(() => churn.predictProbaAsync(batch));
  const big = Array.from({ length: 100000 }, (_, i) => rows[i % rows.length]);
  const asyncBig = await stall(() => churn.predictProbaAsync(big));
  add('Churn pipeline (1 MB; 2 strings, 3 numbers, 100 trees)', [
    { name: 'loadModelAsync(text), median of 5', value: ms(churnLoad.median), note: churnLoad.note },
    { name: 'parity with scikit-learn, 1,000 rows, largest difference', value: largest.toExponential(1) },
    { name: 'predictProbaOne', value: us(perCall(() => churn.predictProbaOne(rows[0]), 2000)) },
    { name: '10,000 rows, predictProba (sync)', value: ms(sync.ms) },
    { name: '10,000 rows, predictProbaAsync (worker)', value: ms(asyncBatch.ms), note: `page blocked at most ${ms(asyncBatch.stall)}` },
    { name: '100,000 rows, predictProbaAsync (worker)', value: ms(asyncBig.ms), note: `page blocked at most ${ms(asyncBig.stall)}` },
  ]);

  // Text.
  const text = api.loadModel((await get('src/models/textClassifier.lk.json')).text);
  const messages = data.textRows.messages.map((message) => ({ message }));
  let i = 0;
  const textSync = await timed(() => text.predictProba(messages));
  add('Text: TF-IDF + logistic regression, 20,000 terms', [
    { name: 'one message (predictProbaOne), mean over 1,000', value: us(perCall(() => text.predictProbaOne(messages[i++ % 1000]), 1000, 300)) },
    { name: '1,000 messages, predictProba (sync)', value: ms(textSync.ms) },
  ]);
  text.dispose();

  // k-NN and SVC.
  const classic = [];
  const names = data.classicRows.names;
  const classicRows = data.classicRows.rows.map((r) => Object.fromEntries(names.map((n, j) => [n, r[j]])));
  const classicTyped = Float64Array.from(data.classicRows.rows.flat());
  for (const [name, file] of [['k-NN (5,000 points)', 'knn'], ['SVC (2,322 support vectors)', 'svc']]) {
    const m = api.loadModel((await get(`src/models/${file}.lk.json`)).text);
    let k = 0;
    const one = perCall(() => m.predictProbaOne(classicRows[k++ % 1000]), 100, 300);
    const all = await timed(() => m.predictProba(classicTyped));
    classic.push({ name: `${name}: one row · 1,000 rows (Float64Array)`, value: `${us(one)} · ${ms(all.ms)}` });
    m.dispose();
  }
  add('Neighbours and SVC, 16 features', classic);

  // What a call costs.
  const famIndex = data.families;
  const famRows = data.familyRows;
  const famNames = Array.from({ length: 16 }, (_, j) => `f${j}`);
  const famObjects = famRows.map((r) => Object.fromEntries(famNames.map((n, j) => [n, r[j]])));
  const famMatrix = Float64Array.from(famRows.flat());
  {
    const m = api.loadModel((await get(`src/models/families/${famIndex[0].file}`)).text);
    const row = famObjects[0];
    const typed = Float64Array.from(famRows[0]);
    const native = m.worklet;
    add('What a call costs (logistic regression, 16 features)', [
      { name: 'predictProbaOne(row object)', value: us(perCall(() => m.predictProbaOne(row), 2000)) },
      { name: 'predictOne(row object)', value: us(perCall(() => m.predictOne(row), 2000)) },
      { name: 'predictProba(Float64Array, 1 row)', value: us(perCall(() => m.predictProba(typed), 2000)) },
      { name: 'native predictProba(Float64Array, 1 row), no wrapper', value: us(perCall(() => native.predictProba(typed), 2000)) },
      { name: 'native predictProba([row object]), no wrapper', value: us(perCall(() => native.predictProba([row]), 2000)) },
      { name: 'per row inside predictProba(Float64Array, 1,000 rows)', value: us(perCall(() => m.predictProba(famMatrix), 5) / 1000) },
      { name: 'a property read (model.numFeatures)', value: us(perCall(() => m.numFeatures, 5000)) },
    ]);
    m.dispose();
  }

  // One model per family.
  const METHODS = {
    predict_proba: ['predictProbaOne', 'predictProba'],
    predict: ['predictOne', 'predict'],
    transform: ['transformOne', 'transform'],
    score_samples: ['scoreSamplesOne', 'scoreSamples'],
  };
  const fam = [];
  for (const { name, method, file } of famIndex) {
    const source = (await get(`src/models/families/${file}`)).text;
    const load = await timed(() => api.loadModelAsync(source));
    const m = load.value;
    const passed = m.selfTest().passed;
    const [oneName, batchName] = METHODS[method];
    const batchCall = m[batchName].bind(m);
    const one = m[oneName] ? m[oneName].bind(m) : (row) => batchCall([row]);
    const first = await timed(() => one(famObjects[0]));
    const n = first.ms > 2 ? 50 : 1000;
    let k = 0;
    const oneUs = perCall(() => one(famObjects[k++ % n]), first.ms > 2 ? 5 : 200);
    const sub = famMatrix.subarray(0, n * 16);
    batchCall(sub);
    let best = Infinity;
    for (let r = 0; r < 5; r++) best = Math.min(best, (await timed(() => batchCall(sub))).ms);
    fam.push({ name, value: `${us(oneUs)} · ${us((best * 1000) / n)}`, note: `${method}; load ${ms(load.ms)}; selfTest ${passed ? 'passed' : 'FAILED'}` });
    m.dispose();
    await new Promise((r) => setTimeout(r, 0));
  }
  add('One model per family, 16 features: one row object · per row in a 1,000-row Float64Array', fam);

  // Large files: JSON, packed JSON, binary, as fetched bytes.
  const large = [];
  const files = [
    ['75-tree forest, JSON (10.5 MB)', 'assets/models/bigForestJson.lkmodel'],
    ['75-tree forest, packed JSON (9.8 MB)', 'assets/models/bigForestPacked.lkmodel'],
    ['75-tree forest, binary .lkb (6.4 MB)', 'assets/models/bigForestBinary.lkb'],
    ['150,000 neighbours, packed JSON (51.5 MB)', 'assets/models/bigNeighbors.lkmodel'],
    ['150,000 neighbours, binary .lkb (38.6 MB)', 'assets/models/bigNeighborsBinary.lkb'],
  ];
  for (const [name, path] of files) {
    const bytes = (await get(path, true)).bytes;
    const r = await loads(bytes, 3);
    const s = await timed(() => api.loadModel(bytes));
    s.value.dispose();
    const blocked = await stall(() => api.loadModelAsync(bytes));
    blocked.value.dispose();
    large.push({ name, value: ms(r.median), note: `async (worker): ${r.note}; sync ${ms(s.ms)}; page blocked at most ${ms(blocked.stall)} during an async load` });
  }
  add('Load fetched bytes: JSON, packed JSON, binary (loadModelAsync, median of 3)', large);

  // Swapping a model in.
  const swap = [];
  for (const [name, path, row] of [
    ['1 MB pipeline', 'src/models/churn.lk.json', rows[0]],
    ['10 MB forest, JSON', 'assets/models/bigForestJson.lkmodel', null],
    ['10 MB forest, binary', 'assets/models/bigForestBinary.lkb', null],
  ]) {
    const bytes = (await get(path, true)).bytes;
    let current = await api.loadModelAsync(bytes);
    const input = row ?? new Float64Array(8).map(() => Math.random() * 4 - 2);
    const score = () => (row ? current.predictOne(input) : current.predict(input));
    for (let k = 0; k < 50; k++) score();
    const idle = perCall(score, 200, 60);
    let serving = true, slowest = 0, calls = 0;
    const channel = new MessageChannel();
    channel.port1.onmessage = () => {
      if (!serving) return;
      const t = now();
      score();
      slowest = Math.max(slowest, now() - t);
      calls++;
      if (serving) channel.port2.postMessage(0);
    };
    channel.port2.postMessage(0);
    await new Promise((r) => setTimeout(r, 50));
    slowest = 0;
    calls = 0;
    const load = await stall(() => api.loadModelAsync(bytes));
    const t = now();
    const old = current;
    current = load.value;
    old.dispose();
    const dispose = now() - t;
    const firstCall = await timed(score);
    serving = false;
    await new Promise((r) => setTimeout(r, 20));
    current.dispose();
    swap.push(
      { name: `${name}: the new model ready after`, value: ms(load.ms), note: `${calls} calls answered by the old model meanwhile` },
      { name: `${name}: slowest call while loading`, value: us(slowest * 1000), note: `${us(idle)} with nothing loading; page blocked at most ${ms(load.stall)}` },
      { name: `${name}: switch and dispose of the old model`, value: us(dispose * 1000) },
      { name: `${name}: first call on the new model`, value: us(firstCall.ms * 1000) },
    );
  }
  add('Swapping a model in while the old one keeps answering', swap);
  churn.dispose();
  return sections;
}

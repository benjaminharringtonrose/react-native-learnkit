// Runs the web entry's checks (web_checks.js) in headless Chrome: the
// package's lib/module bundled as a react-native-web app bundles it (.web.js
// first), served with the test files from a local server.
//
//   node test/web/browser_test.mjs            # the installed Chrome
//   BROWSER=firefox node test/web/browser_test.mjs   # or webkit
//   CHROME=/path/to/chrome node test/web/browser_test.mjs
import { build } from 'esbuild';
import { createServer } from 'node:http';
import { readdirSync, readFileSync } from 'node:fs';
import { dirname, join, normalize } from 'node:path';
import { fileURLToPath } from 'node:url';
import { chromium, firefox, webkit } from 'playwright-core';

const root = join(dirname(fileURLToPath(import.meta.url)), '..', '..');
const testDir = join(root, 'test');

const bundle = await build({
  stdin: {
    contents: `
      import * as api from './lib/module/index.js';
      import { runChecks } from './test/web/web_checks.js';
      window.__run = (names) => runChecks(api, {
        list: () => names,
        text: (p) => window.__files[p].text,
        bytes: (p) => window.__files[p].bytes,
      });
      // Under a Content-Security-Policy that refuses blob: workers, which
      // Chrome reports after the worker is made: the async calls run on the
      // page, the first and every later one.
      window.__csp = async (text) => {
        const within = (p) => Promise.race([p, new Promise((_, no) => setTimeout(() => no(new Error('timed out')), 10000))]);
        const rows = JSON.parse(text).sample.inputs;
        const first = await within(api.loadModelAsync(text));
        const second = await within(api.loadModelAsync(text));
        const sync = JSON.stringify(first.predict(rows));
        const a = JSON.stringify(await within(first.predictAsync(rows)));
        const b = JSON.stringify(await within(second.predictAsync(rows)));
        const passed = (await within(second.selfTestAsync())).passed;
        return a === sync && b === sync && passed;
      };`,
    resolveDir: root,
  },
  bundle: true,
  write: false,
  format: 'iife',
  resolveExtensions: ['.web.js', '.js'],
  // The iOS and Android path (runtime.ts) isn't in a web bundle; nothing else
  // imports react-native.
  external: ['react-native'],
  define: { 'process.env.NODE_ENV': '"production"' },
  logLevel: 'error',
});
const script = bundle.outputFiles[0].text;

const names = readdirSync(join(testDir, 'fixtures')).sort();
const server = createServer((req, res) => {
  const url = decodeURIComponent(new URL(req.url, 'http://x').pathname);
  if (url === '/' || url === '/csp') {
    res.setHeader('content-type', 'text/html');
    if (url === '/csp') {
      res.setHeader('content-security-policy', "default-src 'self'; script-src 'self' 'wasm-unsafe-eval'");
    }
    res.end('<!doctype html><meta charset="utf-8"><title>learnkit web</title>');
  } else if (url === '/bundle.js') {
    res.setHeader('content-type', 'text/javascript');
    res.end(script);
  } else if (url.startsWith('/test/')) {
    const file = normalize(join(root, url));
    if (!file.startsWith(testDir)) return res.writeHead(403).end();
    try {
      res.end(readFileSync(file));
    } catch {
      res.writeHead(404).end();
    }
  } else {
    res.writeHead(404).end();
  }
});
await new Promise((ok) => server.listen(0, '127.0.0.1', ok));
const base = `http://127.0.0.1:${server.address().port}`;

// BROWSER=firefox or webkit (Safari's engine) runs Playwright's own build of
// it (npx playwright-core install firefox webkit); the default is Chrome.
const engine = process.env.BROWSER || 'chrome';
if (!['chrome', 'firefox', 'webkit'].includes(engine)) throw new Error(`BROWSER must be chrome, firefox or webkit, not ${engine}`);
const browser =
  engine === 'chrome'
    ? await chromium.launch({
        executablePath: process.env.CHROME || undefined,
        channel: process.env.CHROME ? undefined : 'chrome',
      })
    : await (engine === 'firefox' ? firefox : webkit).launch();
let exitCode = 1;
try {
  const page = await browser.newPage();
  page.on('pageerror', (e) => console.log('page error: ' + e.message));
  await page.goto(base + '/');
  // The test files, fetched by the page as an app would fetch a model.
  const wanted = [
    ...names.map((n) => 'fixtures/' + n),
    'library/xgb_iteration_limit.json',
    'library/xgb_iteration_limit.expected.json',
  ];
  // A few at a time: Chrome refuses a page with too many requests
  // outstanding (net::ERR_INSUFFICIENT_RESOURCES, "Failed to fetch"), and
  // there are over a thousand files.
  await page.evaluate(async (paths) => {
    window.__files = {};
    let next = 0;
    const worker = async () => {
      while (next < paths.length) {
        const p = paths[next++];
        const response = await fetch('/test/' + p);
        if (!response.ok) throw new Error(`fetching ${p}: ${response.status}`);
        const buf = await response.arrayBuffer();
        window.__files[p] = { bytes: buf, text: new TextDecoder().decode(buf) };
      }
    };
    await Promise.all(Array.from({ length: 16 }, worker));
  }, wanted);
  await page.addScriptTag({ url: '/bundle.js' });
  const { checks, failures } = await page.evaluate((list) => window.__run(list), names);
  console.log(`browser: ${engine} ${await browser.version()}`);
  for (const f of failures) console.log('  FAIL: ' + f);

  const csp = await browser.newPage();
  csp.on('pageerror', (e) => console.log('csp page error: ' + e.message));
  await csp.goto(base + '/csp');
  await csp.addScriptTag({ url: '/bundle.js' });
  let cspPassed = false;
  try {
    const text = await csp.evaluate(async () => (await fetch('/test/fixtures/column_transformer_logistic.lk.json')).text());
    cspPassed = await csp.evaluate((t) => window.__csp(t), text);
  } catch (e) {
    console.log('  csp: ' + e.message);
  }
  if (!cspPassed) failures.push('a CSP that refuses blob: workers: the async calls run on the page');
  console.log(`${checks + 1} checks, ${failures.length} failures`);
  exitCode = failures.length ? 1 : 0;
} finally {
  await browser.close();
  server.close();
}
process.exit(exitCode);

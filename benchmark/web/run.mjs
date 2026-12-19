// Runs the web benchmark (web_bench.js) in headless Chrome against the
// package's lib/module, as a react-native-web bundler resolves it.
//
//   npm run build:wasm && npm run build    # from the repository root
//   node benchmark/web/run.mjs [out.json]
import { build } from 'esbuild';
import { createServer } from 'node:http';
import { readFileSync, writeFileSync } from 'node:fs';
import { dirname, join, normalize } from 'node:path';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright-core';

const here = dirname(fileURLToPath(import.meta.url));
const bench = join(here, '..');
const root = join(bench, '..');
const families = readFileSync(join(bench, 'src/models/families/index.ts'), 'utf8');
const index = [...families.matchAll(/\{ name: (".*?"), method: (".*?"), file: m(\d+) \}/g)].map((m) => ({
  name: JSON.parse(m[1]),
  method: JSON.parse(m[2]),
  file: `m${m[3].padStart(2, '0')}.lk.json`,
}));
const familyRows = families.match(/familyRows: number\[\]\[\] = (.*);/)[1];

const bundle = await build({
  stdin: {
    contents: `
      import * as api from './lib/module/index.js';
      import { runWebBench } from './benchmark/web/web_bench.js';
      import { testRows } from './benchmark/src/models/rows.ts';
      import { textRows } from './benchmark/src/models/textRows.ts';
      import { classicRows } from './benchmark/src/models/classicRows.ts';
      const get = async (path) => {
        const bytes = await (await fetch('/bench/' + path)).arrayBuffer();
        return { bytes, get text() { return new TextDecoder().decode(bytes); } };
      };
      window.__run = () => runWebBench(api, get,
        { testRows, textRows, classicRows, families: ${JSON.stringify(index)}, familyRows: ${familyRows} },
        (line) => console.log('[section] ' + line));`,
    resolveDir: root,
  },
  bundle: true,
  write: false,
  format: 'iife',
  resolveExtensions: ['.web.js', '.js', '.ts'],
  external: ['react-native'],
  define: { 'process.env.NODE_ENV': '"production"' },
  logLevel: 'error',
});
const script = bundle.outputFiles[0].text;

const server = createServer((req, res) => {
  const url = decodeURIComponent(new URL(req.url, 'http://x').pathname);
  if (url === '/') {
    res.setHeader('content-type', 'text/html');
    res.end('<!doctype html><meta charset="utf-8"><title>learnkit web benchmark</title>');
  } else if (url === '/bundle.js') {
    res.setHeader('content-type', 'text/javascript');
    res.end(script);
  } else if (url.startsWith('/bench/')) {
    const file = normalize(join(bench, url.slice('/bench/'.length)));
    if (!file.startsWith(bench)) return res.writeHead(403).end();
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
const browser = await chromium.launch({
  executablePath: process.env.CHROME || undefined,
  channel: process.env.CHROME ? undefined : 'chrome',
});
try {
  const page = await browser.newPage();
  page.on('pageerror', (e) => console.log('page error: ' + e.message));
  page.on('console', (m) => {
    if (!m.text().startsWith('[section] ')) return;
    const s = JSON.parse(m.text().slice(10));
    console.log('\n' + s.title);
    for (const x of s.measures) console.log(`  ${x.name}: ${x.value}${x.note ? `  (${x.note})` : ''}`);
  });
  await page.goto(`http://127.0.0.1:${server.address().port}/`);
  await page.addScriptTag({ url: '/bundle.js' });
  const sections = await page.evaluate(() => window.__run());
  if (process.argv[2]) writeFileSync(process.argv[2], JSON.stringify({ platform: 'web', version: await browser.version(), sections }));
} finally {
  await browser.close();
  server.close();
}

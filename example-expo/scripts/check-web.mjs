// Exports the app for the web and runs it in headless Chrome: the checks in
// App.web.tsx (parity on every fixture in learnkit's Web Worker, the web's
// own checks, the Messages model) must all pass. CI runs it; locally:
//
//   npm run check:web               (from example-expo, after npm install)
//   CHROME=/path/to/chrome npm run check:web
//
// playwright-core comes from the repository root's node_modules.
import { execFileSync } from 'node:child_process';
import { existsSync, mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { createServer } from 'node:http';
import { createRequire } from 'node:module';
import { tmpdir } from 'node:os';
import { dirname, extname, join, normalize } from 'node:path';
import { fileURLToPath } from 'node:url';

const app = join(dirname(fileURLToPath(import.meta.url)), '..');
const { chromium } = createRequire(join(app, '..', 'package.json'))('playwright-core');

if (!existsSync(join(app, '..', 'src', 'web', 'learnkit-wasm.js'))) {
  console.error('The WebAssembly module is missing: run scripts/build-wasm.sh at the repository root first.');
  process.exit(1);
}

const out = mkdtempSync(join(tmpdir(), 'learnkit-expo-web-'));
try {
  execFileSync('npx', ['expo', 'export', '--platform', 'web', '--output-dir', out], { cwd: app, stdio: 'inherit' });

  const types = { '.html': 'text/html', '.js': 'text/javascript', '.json': 'application/json', '.ico': 'image/x-icon' };
  const server = createServer((req, res) => {
    const path = normalize(decodeURIComponent(new URL(req.url, 'http://x').pathname));
    const file = join(out, path === '/' ? 'index.html' : path);
    if (!file.startsWith(out) || !existsSync(file)) {
      res.writeHead(404).end();
      return;
    }
    res.writeHead(200, { 'Content-Type': types[extname(file)] ?? 'application/octet-stream' });
    res.end(readFileSync(file));
  });
  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));

  const browser = await chromium.launch({
    executablePath: process.env.CHROME || undefined,
    channel: process.env.CHROME ? undefined : 'chrome',
  });
  let results;
  try {
    const page = await browser.newPage();
    const errors = [];
    page.on('pageerror', e => errors.push(String(e)));
    page.on('console', m => {
      if (m.text().startsWith('[learnkit-expo]')) console.log(m.text());
    });
    await page.goto(`http://127.0.0.1:${server.address().port}/`);
    try {
      await page.waitForFunction(() => window.__learnkitResults, null, { timeout: 240_000 });
    } catch (e) {
      throw new Error(`the checks didn't finish: ${errors.join('; ') || e.message}`);
    }
    results = await page.evaluate(() => window.__learnkitResults);
    if (errors.length) results.failed.push(...errors.map(e => `page error: ${e}`));
  } finally {
    await browser.close();
    server.close();
  }

  console.log(`parity ${results.parity}, web ${results.web}, messages ${results.messages}`);
  for (const f of results.failed) console.log(`failed: ${f}`);
  process.exitCode = results.failed.length ? 1 : 0;
} finally {
  rmSync(out, { recursive: true, force: true });
}

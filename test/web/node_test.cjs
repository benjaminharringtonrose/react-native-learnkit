// Runs the web entry's checks (web_checks.js) in Node: the package's
// lib/commonjs, with runtime.web picked as a react-native-web bundler picks
// it, on the WebAssembly module. `npm run test:web` builds both first.
const fs = require('node:fs');
const path = require('node:path');
const Module = require('node:module');

const root = path.join(__dirname, '..', '..');
const lib = path.join(root, 'lib', 'commonjs');

// As a bundler does for the web: ./runtime resolves to ./runtime.web.
const resolve = Module._resolveFilename;
Module._resolveFilename = function (request, parent, ...rest) {
  if (request === './runtime' && parent && parent.filename.startsWith(lib)) request = './runtime.web';
  return resolve.call(this, request, parent, ...rest);
};

const { runChecks } = require('./web_checks.js');
const api = require(path.join(lib, 'index.js'));
const testDir = path.join(root, 'test');
const files = {
  list: () => fs.readdirSync(path.join(testDir, 'fixtures')).sort(),
  text: (p) => fs.readFileSync(path.join(testDir, p), 'utf8'),
  bytes: (p) => {
    const b = fs.readFileSync(path.join(testDir, p));
    return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength);
  },
};

// A module that can't be instantiated rejects, so ready() settles (the
// glue alone would wait forever). Its one import is never provided.
async function instantiateFailure() {
  const { coreInstantiate } = require(path.join(lib, 'web', 'core.js'));
  const bytes = new Uint8Array([0, 97, 115, 109, 1, 0, 0, 0, 1, 4, 1, 96, 0, 0, 2, 10, 1, 1, 109, 4, 110, 101, 101, 100, 0, 0]);
  const compiled = await WebAssembly.compile(bytes);
  const create = (options) => new Promise((resolve) => options.instantiateWasm({}, () => resolve({})));
  return Promise.race([
    coreInstantiate(create, compiled).then(() => 'resolved', () => 'rejected'),
    new Promise((r) => setTimeout(() => r('never settled'), 2000)),
  ]);
}

Promise.all([runChecks(api, files, true), instantiateFailure()]).then(
  ([{ checks, failures }, instantiated]) => {
    checks++;
    if (instantiated !== 'rejected') failures.push(`a failed instantiate: ${instantiated}, not rejected`);
    const version = require(path.join(root, 'package.json')).version;
    if (api.nativeVersion() !== version) failures.push(`nativeVersion ${api.nativeVersion()}, not ${version}`);
    for (const f of failures) console.log('  FAIL: ' + f);
    console.log(`${checks} checks, ${failures.length} failures`);
    process.exit(failures.length ? 1 : 0);
  },
  (e) => {
    console.log('uncaught: ' + (e && e.stack));
    process.exit(1);
  },
);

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

runChecks(api, files, true).then(
  ({ checks, failures }) => {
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

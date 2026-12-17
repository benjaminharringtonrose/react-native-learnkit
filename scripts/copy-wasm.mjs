// Part of `npm run build`: points lib/ at the web entry's WebAssembly module
// (src/web/learnkit-wasm.js, from scripts/build-wasm.sh) and copies its
// types, which tsc doesn't do. Without the module, the build still succeeds
// for iOS and Android, and says the web entry is missing it; `--require`
// (the release) fails instead.
import { copyFileSync, existsSync, mkdirSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = join(dirname(fileURLToPath(import.meta.url)), '..');
const src = join(root, 'src/web');
// One copy of the module, in src/web/ (Metro reads src/ through the
// "react-native" field); lib/ re-exports it, so the package carries it once.
const stubs = {
  'lib/module/web/learnkit-wasm.js': "export { default } from '../../../src/web/learnkit-wasm.js';\n",
  'lib/commonjs/web/learnkit-wasm.js': "module.exports = require('../../../src/web/learnkit-wasm.js');\n",
};
if (!existsSync(join(src, 'learnkit-wasm.js'))) {
  const message = 'src/web/learnkit-wasm.js is missing: run scripts/build-wasm.sh for the web entry';
  if (process.argv.includes('--require')) {
    console.error(message);
    process.exit(1);
  }
  console.warn(`warning: ${message}`);
}
for (const [file, text] of Object.entries(stubs)) {
  mkdirSync(join(root, dirname(file)), { recursive: true });
  writeFileSync(join(root, file), text);
}
mkdirSync(join(root, 'lib/typescript/web'), { recursive: true });
copyFileSync(join(src, 'learnkit-wasm.d.ts'), join(root, 'lib/typescript/web/learnkit-wasm.d.ts'));

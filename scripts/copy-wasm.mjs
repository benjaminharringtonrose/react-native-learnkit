// Part of `npm run build`: points lib/ at the web entry's generated sources
// (src/web/learnkit-wasm*.js, from scripts/build-wasm.sh) and copies their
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
const generated = ['learnkit-wasm', 'learnkit-wasm-glue', 'learnkit-wasm-binary'];
const stubs = {};
for (const name of generated) {
  stubs[`lib/module/web/${name}.js`] = `export { default } from '../../../src/web/${name}.js';\n`;
  stubs[`lib/commonjs/web/${name}.js`] = `module.exports = require('../../../src/web/${name}.js');\n`;
}
const missing = generated.filter((name) => !existsSync(join(src, `${name}.js`)));
if (missing.length > 0) {
  const message = `src/web/${missing[0]}.js is missing: run scripts/build-wasm.sh for the web entry`;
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
for (const name of generated) {
  copyFileSync(join(src, `${name}.d.ts`), join(root, `lib/typescript/web/${name}.d.ts`));
}

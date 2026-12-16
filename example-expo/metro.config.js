const path = require('path');
const { getDefaultConfig } = require('expo/metro-config');

const root = path.resolve(__dirname, '..');
const escape = p => p.replace(/[/\\^$*+?.()|[\]{}]/g, '\\$&');

/**
 * react-native-learnkit is installed from the repository root (`file:..`), so
 * edits to ../src show up with Fast Refresh. The root's own node_modules (it
 * has react-native 0.89 as a devDependency) are blocked so the app has
 * exactly one copy of react / react-native, this app's.
 */
const config = getDefaultConfig(__dirname);
config.watchFolders = [root];
config.resolver.nodeModulesPaths = [path.resolve(__dirname, 'node_modules')];
config.resolver.blockList = [
  ...['node_modules', 'lib', 'build', '.hermes', '.venv', 'python', 'example'].map(
    dir => new RegExp(`^${escape(path.join(root, dir))}\\/.*$`),
  ),
];
// A model shipped as an asset file (loaded with loadModelFromFile), not
// bundled as JSON: Metro copies files with these extensions as they are.
config.resolver.assetExts.push('lkmodel');
// The parity check bundles every file in ../test/fixtures (require.context).
config.transformer.unstable_allowRequireContext = true;

module.exports = config;

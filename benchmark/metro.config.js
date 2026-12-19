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
  ...['node_modules', 'lib', 'build', '.hermes', '.venv', 'python', 'example', 'example-expo'].map(
    dir => new RegExp(`^${escape(path.join(root, dir))}\\/.*$`),
  ),
];

// The 50 MB neighbours model ships as an asset, read from disk by native code.
config.resolver.assetExts.push('lkmodel', 'lkb');

module.exports = config;

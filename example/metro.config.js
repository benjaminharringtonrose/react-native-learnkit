const path = require('path');
const { getDefaultConfig, mergeConfig } = require('@react-native/metro-config');

const root = path.resolve(__dirname, '..');
const escape = p => p.replace(/[/\\^$*+?.()|[\]{}]/g, '\\$&');

/**
 * The example consumes react-native-learnkit straight from ../src, so edits to
 * the library show up with Fast Refresh. The library's own node_modules (it
 * has react-native as a devDependency) are blocked so the app has exactly one
 * copy of react / react-native.
 *
 * @type {import('@react-native/metro-config').MetroConfig}
 */
const config = {
  watchFolders: [root],
  resolver: {
    extraNodeModules: {
      'react-native-learnkit': root,
    },
    nodeModulesPaths: [path.resolve(__dirname, 'node_modules')],
    blockList: [
      new RegExp(`^${escape(path.join(root, 'node_modules'))}\\/.*$`),
      new RegExp(`^${escape(path.join(root, 'lib'))}\\/.*$`),
      new RegExp(`^${escape(path.join(root, 'build'))}\\/.*$`),
      new RegExp(`^${escape(path.join(root, '.hermes'))}\\/.*$`),
      new RegExp(`^${escape(path.join(root, '.venv'))}\\/.*$`),
      new RegExp(`^${escape(path.join(root, 'python'))}\\/.*$`),
    ],
  },
  // The parity card bundles every file in ../test/fixtures (require.context).
  transformer: { unstable_allowRequireContext: true },
};

module.exports = mergeConfig(getDefaultConfig(__dirname), config);

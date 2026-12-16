/**
 * onnxruntime-react-native's own config plugin, Android half only. Its iOS
 * half adds the onnxruntime-c CocoaPod, which downloads from
 * download.onnxruntime.ai; that host's TLS certificate doesn't match its name,
 * so `pod install` fails. Without it the iOS build runs the learnkit measures
 * and skips the ONNX ones.
 */
const { withAppBuildGradle } = require('@expo/config-plugins');
const { mergeContents } = require('@expo/config-plugins/build/utils/generateCode');

module.exports = (config) =>
  withAppBuildGradle(config, (config) => {
    if (config.modResults.language !== 'groovy') {
      throw new Error('Cannot add onnxruntime-react-native: app/build.gradle is not groovy');
    }
    config.modResults.contents = mergeContents({
      src: config.modResults.contents,
      newSrc: "    implementation project(':onnxruntime-react-native')",
      tag: 'onnxruntime-react-native',
      anchor: /^dependencies[ \t]*\{$/,
      offset: 1,
      comment: '    // onnxruntime-react-native',
    }).contents;
    return config;
  });

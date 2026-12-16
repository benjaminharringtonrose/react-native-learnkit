/**
 * Expo's autolinking skips onnxruntime-react-native (it ships a legacy
 * unimodule.json), so its Android package is registered here by hand.
 */
module.exports = {
  dependencies: {
    'onnxruntime-react-native': {
      platforms: {
        android: {
          sourceDir: 'android',
          packageImportPath: 'import ai.onnxruntime.reactnative.OnnxruntimePackage;',
          packageInstance: 'new OnnxruntimePackage()',
        },
        ios: null,
      },
    },
  },
};

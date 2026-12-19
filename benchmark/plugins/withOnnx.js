/**
 * Links onnxruntime-react-native, in place of the package's own config plugin.
 *
 * Android: the Gradle dependency, as its plugin adds it.
 *
 * iOS: the package's pod (not autolinked, so added here as its plugin does)
 * depends on the onnxruntime-c pod, whose archive is on download.onnxruntime.ai. That host's TLS certificate is
 * for another name (*.azureedge.net), so `pod install` refuses the download.
 * The Podfile therefore takes onnxruntime-c from the podspec beside this file:
 * the same version's static xcframework, from Microsoft's NuGet package
 * (api.nuget.org), checked against a SHA-256.
 */
const fs = require('fs');
const path = require('path');
const { withAppBuildGradle, withDangerousMod } = require('@expo/config-plugins');
const { mergeContents } = require('@expo/config-plugins/build/utils/generateCode');

const withAndroid = (config) =>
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

const withIos = (config) =>
  withDangerousMod(config, [
    'ios',
    (config) => {
      const podfile = path.join(config.modRequest.platformProjectRoot, 'Podfile');
      const contents = mergeContents({
        src: fs.readFileSync(podfile, 'utf8'),
        newSrc: [
          "  pod 'onnxruntime-c', :podspec => '../plugins/onnxruntime-c.podspec.json'",
          "  pod 'onnxruntime-react-native', :path => '../node_modules/onnxruntime-react-native'",
        ].join('\n'),
        tag: 'onnxruntime-c',
        anchor: /^target.+do$/,
        offset: 1,
        comment: '  #',
      }).contents;
      fs.writeFileSync(podfile, contents);
      return config;
    },
  ]);

module.exports = (config) => withIos(withAndroid(config));

// onnxruntime-react-native 1.24.3 needs two patches to build in this app.
// Runs after npm install; each patch is skipped once applied.
const fs = require('fs');
const path = require('path');

const root = path.join(__dirname, '..', 'node_modules', 'onnxruntime-react-native');

function patch(file, replacements, what) {
  const full = path.join(root, file);
  let text = fs.readFileSync(full, 'utf8');
  let changed = false;
  for (const [old, next] of replacements) {
    if (text.includes(old)) {
      text = text.split(old).join(next);
      changed = true;
    }
  }
  if (changed) {
    fs.writeFileSync(full, text);
    console.log(`patched onnxruntime-react-native: ${what}`);
  }
}

// Gradle 9 (Expo SDK 58): android/build.gradle calls VersionNumber, which
// Gradle 9 removed, for a check that only matters before React Native 0.71.
patch(
  path.join('android', 'build.gradle'),
  [
    [
      'if (VersionNumber.parse(REACT_NATIVE_VERSION) < VersionNumber.parse("0.71")) {',
      'if (false) { // patched: React Native >= 0.71',
    ],
  ],
  'Gradle 9',
);

// The New Architecture on iOS: the module reaches the JS runtime through
// RCTCxxBridge, which React Native no longer has. A module loaded through
// the interop layer gets an RCTBridgeProxy, which holds the same runtime and
// call invoker.
patch(
  path.join('ios', 'OnnxruntimeModule.mm'),
  [
    [
      '#import <React/RCTBridge+Private.h>\n',
      '#import <React/RCTBridge.h>\n#import <React/RCTBridgeProxy+Cxx.h>\n#import <React/RCTBridgeProxy.h>\n\n' +
        '// RCTBridgeProxy has this method, but no header declares it.\n' +
        '@interface RCTBridgeProxy (OnnxruntimeRuntime)\n- (void*)runtime;\n@end\n',
    ],
    ['RCTCxxBridge* cxxBridge = (RCTCxxBridge*)_bridge;', 'RCTBridgeProxy* cxxBridge = (RCTBridgeProxy*)_bridge;'],
    ['(facebook::jsi::Runtime*)cxxBridge.runtime;', '(facebook::jsi::Runtime*)[cxxBridge runtime];'],
    ['auto jsiInvoker = _bridge.jsCallInvoker;', 'auto jsiInvoker = cxxBridge.jsCallInvoker;'],
  ],
  'iOS New Architecture',
);

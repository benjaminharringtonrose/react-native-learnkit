// onnxruntime-react-native 1.24.3 doesn't build with Gradle 9 (Expo SDK 58):
// its android/build.gradle calls VersionNumber, which Gradle 9 removed, for a
// check that only matters before React Native 0.71. Runs after npm install.
const fs = require('fs');
const path = require('path');

const file = path.join(__dirname, '..', 'node_modules', 'onnxruntime-react-native', 'android', 'build.gradle');
const text = fs.readFileSync(file, 'utf8');
const old = 'if (VersionNumber.parse(REACT_NATIVE_VERSION) < VersionNumber.parse("0.71")) {';
if (text.includes(old)) {
  fs.writeFileSync(file, text.replace(old, 'if (false) { // patched: React Native >= 0.71'));
  console.log('patched onnxruntime-react-native for Gradle 9');
}

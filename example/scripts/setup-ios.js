// Runs after `npm install`. The iOS project uses Swift Package Manager, and the
// packages it references (React Native's prebuilt XCFrameworks and the
// autolinked native modules) live in the gitignored ios/build/ folder, so they
// have to be generated before the first Xcode build. Later builds keep them in
// sync on their own.
const { execFileSync } = require('child_process');

if (process.platform === 'darwin') {
  execFileSync('npx', ['react-native', 'spm', '--yes'], {
    cwd: `${__dirname}/..`,
    stdio: 'inherit',
  });
}

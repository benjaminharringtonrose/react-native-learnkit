module.exports = {
  root: true,
  extends: '@react-native',
  // Swift Package Manager aliases native modules in here with symlinks, one of
  // which points back at the repository root.
  ignorePatterns: ['ios/build/'],
};

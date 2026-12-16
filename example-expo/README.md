# react-native-learnkit in Expo

An Expo SDK 58 (React Native 0.88) app that checks react-native-learnkit in a
[development build](https://docs.expo.dev/develop/development-builds/introduction/).
It loads a `ColumnTransformer` pipeline with `useModel`, and on launch runs
`selfTest()` on every parity fixture in [`../test/fixtures`](../test/fixtures).

react-native-learnkit has native code, so it needs a development build, not
Expo Go. Nothing else is needed: no config plugin, and Expo's autolinking
picks the module up (CocoaPods on iOS, the pure C++ module on Android).

## Run it

```sh
# from the repository root
npm install && npm run build
cd example-expo
npm install

npm run ios       # or: npm run android (runs `expo prebuild` first)
```

The library is installed from the repository root (`"react-native-learnkit":
"file:.."`). [`metro.config.js`](metro.config.js) blocks the root's own
`node_modules` so the app has one copy of React Native, and enables
`require.context` for the fixtures.

The `ios/` and `android/` folders come from `expo prebuild` and are not
committed. When the run finishes it logs `[learnkit-expo] parity: N/N passed`.

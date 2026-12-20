---
title: Installation
group: Getting started
---

# Installation

There are two packages: **react-native-learnkit** runs models in the app, and **learnkit-export** writes them from Python.

## Requirements

- React Native 0.88 or later, with the New Architecture (the default since 0.76). Expo SDK 58 (React Native 0.88) and later work in a development build.
- iOS 15.1 or later, Android API 24 or later (React Native's own minimums).
- Hermes, React Native's default JavaScript engine: the one the library is tested on.
- On the web (react-native-web): a browser with WebAssembly. The checks run in current Chrome, Firefox and Safari (WebKit).
- Expo: a [development build](https://docs.expo.dev/develop/development-builds/introduction/), not Expo Go.
- For the exporter: Python 3.10 to 3.14 and scikit-learn 1.6 to 1.10. To export their models: XGBoost 3.2, LightGBM 4.6 or CatBoost 1.2.8, or later.

## Support policy

- **React Native:** the two latest minor releases, New Architecture only (0.88 and 0.89 today). When React Native ships a new minor, the oldest one drops out of the range in a minor release of learnkit.
- **scikit-learn:** every release of the last two years (1.6 to 1.10 today). A new scikit-learn release is added in a patch release, after the parity fixtures and the coverage test pass on it. Dropping an old one is a minor release.
- **Python:** the versions scikit-learn's supported releases run on (3.10 to 3.14 today).
- **XGBoost, LightGBM, CatBoost:** from the versions above to the newest. The floor moves up in a minor release.
- **What CI runs.** Each claim here is a job: the exporter's tests on every scikit-learn release of the range, on the oldest of everything at once (Python 3.10, scikit-learn 1.6, XGBoost 3.2, LightGBM 4.6, CatBoost 1.2.8) and on the newest; native builds on React Native 0.88 and 0.89; the web checks in Chrome, Firefox and WebKit.
- **Files keep loading.** Support is about what the exporter runs with. A file exported with a scikit-learn version that has dropped out of the range still loads in every later runtime.

## Add the package

```sh
npm install react-native-learnkit
```

- **Android:** nothing else to do. The library is a pure C++ module, and autolinking adds it to your app's native build.
- **iOS with CocoaPods:** run `cd ios && pod install`.
- **iOS with Swift Package Manager** (React Native 0.89's `npx react-native spm`): the package's `Package.swift` is linked like any other dependency. The [example app](example-apps.md) is set up this way.

Then rebuild the app (`npx react-native run-ios`, `run-android`, or from Xcode or Android Studio). A JavaScript reload isn't enough after adding native code.

## Expo

The library needs native code, so it runs in a development build. It has no config plugin and needs none: Expo's autolinking picks it up.

```sh
npx expo install react-native-learnkit
npx expo run:ios      # or: npx expo run:android
```

The [Expo example](example-apps.md#example-expo) is a complete development build that loads a pipeline and runs the parity check on launch.

## Web

With react-native-web (an Expo app's web target, or your own bundler setup), the package runs the same C++ core built as WebAssembly. There is nothing to install or configure. The module (about 890 KB of JavaScript in the bundle, 350 KB gzipped or 270 KB with Brotli; embedded in JavaScript, so bundlers need no `.wasm` setup) comes from the package's `.web.js` files, which Metro and the usual react-native-web webpack setups pick for the web. Every method gives the same results as on iOS and Android, and CI runs every parity fixture in headless Chrome.

That is every model family in one module. If only part of a web app uses models, load that part with a dynamic `import()`, so the module isn't in the first bundle.

Differences from iOS and Android:

- **The module loads in the background.** `loadModelAsync`, `useModel` and the other hooks wait for it. Before a sync call (`loadModel`), `await ready()` once:

  ```ts
  import { loadModel, ready } from 'react-native-learnkit';

  await ready(); // resolves at once on iOS and Android
  const model = loadModel(churnFile);
  ```

- **There are no files.** `loadModelFromFile`, `useModelFromFile` and `inspectModelFile` throw. Fetch the model, then pass its text or bytes: `loadModelAsync(await (await fetch(url)).arrayBuffer())`.
- **Async calls run in a Web Worker.** `loadModelAsync` (and so the hooks) parses the model there, and the `*Async` methods compute there, so the page stays responsive. The module is downloaded once and shared with the worker. A model is loaded on the page as well the first time a sync method is called on it, and it keeps its file's bytes for that, so it takes its file's size in memory besides the loaded model. Where a worker can't be started (a Content-Security-Policy without `blob:` in `worker-src`), the async calls run on the page. Worklets aren't available on the web.

The [Expo example](https://github.com/benjaminharringtonrose/react-native-learnkit/tree/main/example-expo) runs on the web too (`npm run web`): `App.web.tsx` is the web's version of the app, and CI runs it in headless Chrome.

## The exporter

```sh
pip install learnkit-export
```

It needs scikit-learn, numpy and scipy, which your training environment already has. Export in the same environment the model was fitted in: the exporter reads the fitted objects directly.

## Check that it works

```ts
import { nativeVersion, supportedSteps } from 'react-native-learnkit';

nativeVersion();  // '0.1.0'
supportedSteps(); // ['StandardScaler', 'MinMaxScaler', ...]
```

If the native module isn't in the build, the first call throws `[react-native-learnkit] failed to install the JSI bindings`. See [Troubleshooting](troubleshooting.md#installation).

## How the module is loaded

The package is a TurboModule with one method, `install()`. The first call to any API installs the JSI bindings on `globalThis.__learnkit`; after that, every call goes straight to C++ without the bridge. Importing the package doesn't touch native code, so it is safe in tests, until you call it. On the web the package uses its WebAssembly build instead (see [Web](#web)).

---
title: Installation
group: Getting started
---

# Installation

There are two packages: **react-native-learnkit** runs models in the app, and **learnkit-export** writes them from Python.

> **Before v0.1.0 is published**, install both from the repository:
> `npm install github:benjaminharringtonrose/react-native-learnkit` and
> `pip install "git+https://github.com/benjaminharringtonrose/react-native-learnkit#subdirectory=python"`.

## Requirements

- React Native 0.87 or later, with the New Architecture (the default since 0.76).
- iOS 15.1 or later, Android API 24 or later (React Native's own minimums).
- Expo: a [development build](https://docs.expo.dev/develop/development-builds/introduction/), not Expo Go.
- For the exporter: Python 3.10 or later and scikit-learn 1.6 to 1.10.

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

The package is a TurboModule with one method, `install()`. The first call to any API installs the JSI bindings on `globalThis.__learnkit`; after that, every call goes straight to C++ without the bridge. Importing the package doesn't touch native code, so it is safe in tests and on the web, until you call it.

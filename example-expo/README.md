# react-native-learnkit in Expo

An Expo SDK 58 (React Native 0.88) app that checks react-native-learnkit in a
[development build](https://docs.expo.dev/develop/development-builds/introduction/).
It loads a `ColumnTransformer` pipeline with `useModel`, and on launch runs
`selfTest()` on every parity fixture in [`../test/fixtures`](../test/fixtures).
Then it checks `loadModelFromFile` with the URIs an Expo app has: a model
shipped as an asset ([`assets/models/churn.lkmodel`](assets/models), a copy
of a fixture, loaded through expo-asset) and a file written with
expo-file-system, plus `useModelFromFile` and the refusal of a `content://`
URI.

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
committed. When the run finishes it logs `[learnkit-expo] parity: N/N passed`,
`[learnkit-expo] files: 3/3 passed` and `[learnkit-expo] messages: 3/3 passed`.
The asset check matters most in a
release build (`npx expo run:android --variant release`), where the asset
comes from inside the APK and expo-asset copies it to the cache.

The `.lkmodel` extension is in `resolver.assetExts` in `metro.config.js`, so
Metro ships the file as it is instead of bundling it as JSON.

## On the web

The app also runs on react-native-web, with the library's WebAssembly
build. Build the module once at the repository root, then start the web
target:

```sh
# from the repository root (sets up the Emscripten toolchain on first run)
scripts/build-wasm.sh
cd example-expo
npm run web
```

Metro picks [`App.web.tsx`](App.web.tsx) for the web: the Checks tab
(`useModel`, the web's own checks, `selfTestAsync` on every parity fixture
in learnkit's Web Worker, the Messages model) and the Messages tab. Files,
worklets, the camera and updates are native only, so they stay in
`App.tsx`. On the web Metro would read the package's `module` field
(`../lib`, blocked), so `metro.config.js` points `react-native-learnkit`
at `../src` on every platform.

`npm run check:web` exports the web build and runs it in headless Chrome
(the installed Chrome, or `CHROME=/path/to/chrome`); CI runs it. It logs
`[learnkit-expo] parity: 239/239 passed` and fails if any check does.

## Classifying messages

The Messages tab routes a support message (billing, delivery, account,
feedback or spam) as you type: a `TfidfVectorizer` on words and word pairs,
then a `LogisticRegression`, scored with `predictProbaOne({ message })` on
every keystroke. It shows each class's probability and the time per call.
The model was trained on synthetic messages in five languages, with
accents, capitals and emoji:

```sh
python scripts/train_message_model.py      # writes models/messages.lk.json
```

On launch the app checks the model against its parity sample (held-out
messages and some written by hand, the empty message among them) and times
six example messages. In a release build the median must be under 1 ms,
v0.7's target; it logs `[learnkit-expo] messages: 3/3 passed` and writes
the time to `messageTime` in `Documents/learnkit-expo.json`.

## Updating a model while the app runs

The Updates tab downloads models from a computer on your network and swaps
them in with `useModelFromFile`, the way an app ships a retrained model
without a release. Write the model versions and serve them:

```sh
python scripts/train_update_models.py      # writes updates/ (not committed)
cd updates && python3 -m http.server 8090
```

It writes four files and a `manifest.json` with each one's SHA-256:
version 1 (a logistic regression), version 2 (a random forest of about
7 MB), a tampered copy of version 2 (one split threshold changed), and a
version 3 that needs a step this runtime doesn't have.

In a development build the app finds the server on port 8090 of the
computer running Metro. For a release build, give its address when you
build: `EXPO_PUBLIC_LEARNKIT_UPDATES_URL=http://192.168.1.20:8090`. (The app
allows plain HTTP on the local network for this: `NSAllowsLocalNetworking`
on iOS, `usesCleartextTraffic` through expo-build-properties on Android.)

Each button downloads one version with expo-file-system, checks it with
`inspectModelFileAsync`, and passes its path and SHA-256 to
`useModelFromFile`. The current model stays in use until the new one has
loaded, matched the hash and passed `selfTest()`:

- Version 2 replaces version 1.
- The tampered file is refused (its SHA-256 isn't the published one), and
  version 2 stays in use.
- Version 3 is refused before loading: `inspectModelFileAsync` reports
  `this runtime can't run QuantileTransformer`.

**Measure** times each step on version 2 (medians of three): download,
inspect, load, load with the SHA-256 check, and `selfTest`. It writes the
results to `Documents/learnkit-updates.json`. Each swap also logs the
longest gap between JS frames while it ran.

With `EXPO_PUBLIC_LEARNKIT_UPDATES_AUTORUN=1`, the app opens on the Updates
tab, installs every version in turn and then version 1 again, measures, and
logs `[learnkit-expo] updates: done`.

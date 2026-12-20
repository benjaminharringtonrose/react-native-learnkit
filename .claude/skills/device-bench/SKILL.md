---
name: device-bench
description: Run react-native-learnkit's benchmark app (benchmark/) as a release build on physical phones - a connected iPhone and/or Android phone - collect the results, take medians over three runs, and write them up. Also times model loading natively per CPU cluster. Use this whenever the user wants numbers from a real device, says a phone is connected ("I plugged in my Pixel", "my iPhone is connected, build to it"), asks whether a change made loading or inference faster or slower on a phone, or a performance target needs checking on hardware, even if they don't say "benchmark".
---

# Benchmarks on physical phones

`benchmark/` is an Expo app that runs once on launch: the churn pipeline
through learnkit and ONNX Runtime, JS-thread stalls during
async calls, and loading a 9.9 MB forest in five ways. Its README holds the
published results.

Phones, not the emulator: the Android emulator on an Apple-silicon Mac ran
about twice as fast as a Pixel 7 and hid real JS-thread stalls. Debug
builds mean nothing here (unoptimized C++, no bytecode), so always build
Release.

Run each phone three times and report medians with the range. Android
picks fast or slow cores per run, so single runs can differ by 2× (see
"Native timing per core").

## Before the first run

```sh
cd benchmark
ls src/models/bigForest.lk.json || npm run models   # models aren't committed
npm install
npx tsc --noEmit
```

A change under `../cpp` needs a native rebuild; a JS-only change still
needs a new Release build because the bundle is embedded.

In zsh `status` is read-only: a script that sets it stops there (use `rc`).
A build that takes more than ten minutes is cut off as a foreground command:
start it with `nohup ... > log 2>&1 &` and wait for the APK or "BUILD
SUCCEEDED" in the log, not for the Gradle process (its daemon stays alive).
For the example apps' parity check on devices, not timings, see "Checking the
example apps on devices" in CLAUDE.md.

The shell is zsh: a command or file list held in a variable is not split
into words (`A="adb -s X"; $A devices` fails). Use `export ANDROID_SERIAL`
instead of `-s`, and `$(...)` for lists.

## Android phone

```sh
adb devices -l                      # the phone's serial; an emulator may be listed too
export ANDROID_SERIAL=<serial>      # every adb command now targets the phone
cd benchmark
CI=1 npx expo prebuild --platform android   # only when android/ is missing or plugins changed
(cd android && ./gradlew :app:assembleRelease -q)
adb install -r android/app/build/outputs/apk/release/app-release.apk
```

Build with gradle and install with adb: `expo run:android` with two devices
attached picks one itself.

Each run: clear the log, start the app fresh, wait for the result line,
save it.

```sh
for run in 1 2 3; do
  adb logcat -c
  adb shell am force-stop dev.learnkit.benchmark; sleep 3
  adb shell monkey -p dev.learnkit.benchmark -c android.intent.category.LAUNCHER 1 >/dev/null 2>&1
  for i in $(seq 1 100); do adb logcat -d -s ReactNativeJS:V | grep -q 'learnkit-bench\]' && break; sleep 3; done
  adb logcat -d -s ReactNativeJS:V | grep -o '\[learnkit-bench-section\].*' | sed 's/^\[learnkit-bench-section\] //' \
    | python3 -c 'import json,sys; print(json.dumps([json.loads(l) for l in sys.stdin]))' > <scratch>/android-$run.json
done
```

## iPhone

ONNX Runtime is linked on iOS through two workarounds: `plugins/withOnnx.js`
takes the `onnxruntime-c` pod from Microsoft's NuGet package (the pod's own
host has a bad TLS certificate; the first `pod install` downloads 125 MB),
and `scripts/patch-onnxruntime.js` (npm's postinstall) patches the
package's iOS module for the New Architecture. If its measures show as
"skipped", the native module is missing: run `node scripts/patch-onnxruntime.js`
and `expo prebuild --platform ios` again. `src/bench.ts` requires the
package lazily, so a build without it still runs the learnkit measures.

**Two different device ids.** `expo run:ios --device` wants the hardware
UDID; `devicectl` wants the CoreDevice id.

```sh
xcrun xctrace list devices          # hardware UDID: the "(00008...-...)" after the phone's name
xcrun devicectl list devices        # CoreDevice identifier (a UUID), state "connected"
```

**Signing.** The generated project needs the user's development team. Find
it from their certificate, and put it only in the generated project (the
`ios/` folder is git-ignored; the repo is public, so never in `app.json`):

```sh
security find-identity -v -p codesigning            # "Apple Development: <name> (...)"
security find-certificate -c "Apple Development: <name>" -p | openssl x509 -noout -subject   # OU = <team id>
cd benchmark
CI=1 arch -arm64 npx expo prebuild --clean --platform ios   # arch -arm64: pod install refuses Rosetta
P=$(ls -d ios/*.xcodeproj)/project.pbxproj
sed -i '' 's/\(buildSettings = {\)/\1\n\t\t\t\tDEVELOPMENT_TEAM = <team id>;/' "$P"
CI=1 npx expo run:ios --device <hardware UDID> --configuration Release --no-bundler
```

The phone must be unlocked for the install. A later rebuild without
`prebuild --clean` keeps the team.

**Results.** A Release build on a phone doesn't send `console.log` to
`devicectl --console`, so the app also writes its results to
`Documents/learnkit-bench.json`. Each run:

```sh
for run in 1 2 3; do
  xcrun devicectl device process launch --terminate-existing --device <CoreDevice id> dev.learnkit.benchmark >/dev/null
  sleep 30   # the run takes about 20 s
  xcrun devicectl device copy from --device <CoreDevice id> --domain-type appDataContainer \
    --domain-identifier dev.learnkit.benchmark --source Documents/learnkit-bench.json \
    --destination <scratch>/ios-$run.json
done
```

The file from the previous run stays until the new run overwrites it, so
wait long enough; runs that come out identical are a sign of a stale copy.

## Summarize

```sh
python .claude/skills/device-bench/scripts/summarize.py \
  "Pixel 7=<scratch>/android-1.json,<scratch>/android-2.json,<scratch>/android-3.json" \
  "iPhone 17=<scratch>/ios-1.json,<scratch>/ios-2.json,<scratch>/ios-3.json"
```

It prints the median and range of every measure per device, and the range
of the JS-thread stalls from the notes.

## Native timing per core (Android)

When a number moves between runs, or to see what the C++ alone costs,
time the load outside the app, one CPU cluster at a time:

```sh
NDK=$(ls -d ~/Library/Android/sdk/ndk/* | tail -1)
$NDK/toolchains/llvm/prebuilt/darwin-x86_64/bin/aarch64-linux-android29-clang++ \
  -std=c++17 -O2 -ffp-contract=off -static-libstdc++ -Icpp \
  .claude/skills/device-bench/scripts/loadprof.cpp \
  $(ls cpp/*.cpp | grep -v -e LearnkitJsi -e NativeLearnkitModule) -o <scratch>/loadprof
adb push <scratch>/loadprof /data/local/tmp/loadprof
adb push benchmark/src/models/bigForest.lk.json /data/local/tmp/big.lk.json
adb shell chmod +x /data/local/tmp/loadprof
adb shell 'for c in 0 1 2 3 4 5 6 7; do echo "cpu$c $(cat /sys/devices/system/cpu/cpu$c/cpufreq/cpuinfo_max_freq)"; done'
adb shell taskset c0 /data/local/tmp/loadprof /data/local/tmp/big.lk.json   # mask = the fastest cores
adb shell taskset 0f /data/local/tmp/loadprof /data/local/tmp/big.lk.json   # the slowest
adb shell rm -f /data/local/tmp/loadprof /data/local/tmp/big.lk.json        # clean up
```

`taskset` takes a hex mask of cores; pick the clusters from the maximum
frequencies (on a Pixel 7: cores 0-3 slow, 4-5 middle, 6-7 fast). The same
program builds on the Mac with `clang++` and the same flags, for a
before/after while changing the parser. To find what's slow, run it in a
loop and sample it (`sample <pid> 5` on macOS).

## Writing it up

- `benchmark/README.md` "Results": device, OS, build type, month, "median of
  three runs", ranges where runs spread; tables per topic; then "Against the
  targets", one line per target: met or missed, by how much, and why.
- Numbers quoted elsewhere: `docs/async-and-threads.md` ("How long things
  take"), `docs/compared-with-onnx.md`, `docs/loading-models.md`. Find them
  with `grep -rn '<old number>' docs benchmark/README.md`.
- The native library size: `unzip -l android/app/build/outputs/apk/release/app-release.apk | grep arm64-v8a`
  (`libappmodules.so` holds learnkit plus the app's own glue; target under
  2 MB, 1.7 MB in December 2026).
- A regression or a newly missed target is a finding: say it in the README
  and the changelog, and tell the user, rather than leaving the number to
  speak for itself.

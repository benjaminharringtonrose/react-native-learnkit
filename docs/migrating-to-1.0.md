---
title: Migrating to 1.0
group: Guides
---

# Migrating to 1.0

1.0 is 0.23 with one deprecated name removed and its promises [written down](versions-and-stability.md). If your app builds on 0.23 without deprecation warnings, it builds on 1.0.

## Your files keep loading

Nothing needs re-exporting. Every file written by any learnkit-export release loads in 1.0 and gives the same outputs. You can upgrade the app's package and the Python package separately, in either order, as long as the runtime is at least as new as the exporter that wrote the files it loads.

## The one removal

| Removed in 1.0 | Use instead | Since |
|---|---|---|
| `workletKNeighbors` | `workletKneighbors` | 0.23 |

The function is the same; the name now follows the method's (`kneighbors`), as every other `worklet*` function does.

## Coming from before 0.23

Upgrade to 0.23 first if you can: it has everything 1.0 has, plus the old name. These are the changes across 0.x that an app might notice:

- **Errors carry a `code` (0.23).** Every error is a [`LearnkitError`](errors.md) with a stable `code`. If your app matches on an error's message, switch to the code: messages keep being reworded, codes don't change.
- **`useModel`'s `error` is a `LearnkitError` (0.23)**, where it was an `Error`. It still is one; the type is narrower.
- **Two kinds of damaged file are refused (0.23).** A linear classifier or gradient boosting classifier file listing a single class used to load. No exporter wrote such a file.
- **Minimum versions.** React Native 0.88 or 0.89 with the New Architecture; for the exporter, Python 3.10 and scikit-learn 1.6. See [Installation](installation.md).

The [changelog](https://github.com/benjaminharringtonrose/react-native-learnkit/blob/main/CHANGELOG.md) has every release's details.

## Python

`learnkit_export`'s functions keep their names and arguments. From 0.23 the package ships type annotations (`py.typed`), so a type checker may now report mistakes it couldn't see before.

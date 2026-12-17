---
title: Async and threads
group: Guides
---

# Async and threads

React Native runs your JavaScript on one thread, and a sync call that takes 50 ms drops three frames. Single rows are far below that, so call them sync. Batches and large models are where the async forms help.

## How long things take

Release builds of the [benchmark app](example-apps.md#benchmark), for the example's churn pipeline (`ColumnTransformer` and a 100-tree random forest), median of three runs:

| Work | Pixel 7 | iPhone 17 |
|---|---|---|
| One row, `predictProbaOne` | 6.1 µs | 4.4 µs |
| 10,000 rows, `predictProba` (sync) | 90 ms | 58 ms |
| 10,000 rows, `predictProbaAsync` | 52 ms, mostly off the JS thread | 18 ms |
| 100,000 rows, `predictProbaAsync` | about 450 ms | about 185 ms |
| Load a 1 MB model (imported) | 53 ms | 32 ms |
| Load a 9.9 MB model from a file | 97 ms | 30 ms |

A rule of thumb: sync for one row or a few hundred, async for thousands of rows and for models over a few hundred KB. To score on another thread synchronously, as a gesture callback or a camera frame processor needs, see [Worklets](worklets.md).

Async calls keep the JS thread free on large batches too. During a call on 100,000 row objects, or on a 100,000-row `Float64Array`, the longest pause on the JS thread was 12–18 ms on a Pixel 7 and 17 ms on an iPhone 17: what an idle app shows. Row objects are the slower input on Android, because they can only be read on the JS thread: 100,000 take about 450 ms in all on the Pixel 7, against 185 ms on the iPhone. Hermes's garbage collector can still pause the JS thread for 20–40 ms in an app with a large heap, as it can during any JavaScript.

## Async APIs

Every method has an `*Async` form that returns a promise: `predictAsync`, `predictProbaAsync`, `decisionFunctionAsync`, `transformAsync`, `scoreSamplesAsync`, `applyAsync` and `selfTestAsync`. So do the loaders: `loadModelAsync`, and `useModel`, which uses it.

```ts
const probs = await model.predictProbaAsync(rows);
```

Results are the same bits as the sync call's: the same C++ computes every row, whichever path it takes.

An async call reads its input on the JS thread first, because JavaScript values can only be read there, and then computes elsewhere:

- A **`Float64Array`** is copied before the call returns. You can reuse it at once.
- **Row objects**: up to 2,500 are read before the call returns. More than that are read 2,500 at a time, and after about 8 ms of reading the call lets the event loop run, so the app keeps drawing. Don't change the array or its rows until the promise settles.

## Worker threads

Async work runs on a pool of worker threads shared by every model: one thread fewer than the device's cores, and at most 4, so the JS and UI threads always keep a core. A batch of at least 2,000 rows is split by rows across the workers. Rows never interact, so splitting doesn't change any result. An error is still the one the first bad row gives.

Several async calls at once share the same workers, so starting ten calls doesn't start forty threads.

## Disposing during async work

An async call holds its own reference to the model, so calling `dispose()` while it runs is safe: the call finishes and resolves normally, and the memory is freed after it. Later calls throw `model has been disposed`.

## Measuring it yourself

The [benchmark app](example-apps.md#benchmark) measures the longest gap between timer callbacks on the JS thread during a call. `setTimeout(0)` fires on frame boundaries, so even an idle app shows gaps of about 12 ms on a Pixel 7 and 17 ms on an iPhone 17. An async call of 100,000 row objects stays within a millisecond of that on the iPhone. On the Pixel 7 it did too when measured for v0.3, but in December 2026 the same call left gaps of 29–44 ms, with the library's v0.3 code as well as v0.7's: something in the phone or the toolchain changed, and smaller read chunks are the likely fix. A sync call of 10,000 rows blocks for its whole 60–90 ms.

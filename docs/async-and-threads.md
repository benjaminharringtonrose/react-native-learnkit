---
title: Async and threads
group: Guides
---

# Async and threads

React Native runs your JavaScript on one thread, and a sync call that takes 50 ms drops three frames. Single rows are far below that, so call them sync. Batches and large models are where the async forms help.

## How long things take

Release build on an Android emulator with 4 cores, for the example's churn pipeline (`ColumnTransformer` and a 100-tree random forest):

| Work | Time |
|---|---|
| One row, `predictProbaOne` | 3.2 µs |
| 10,000 rows, `predictProba` (sync) | 60 ms |
| 10,000 rows, `predictProbaAsync` | 26 ms, mostly off the JS thread |
| 100,000 rows, `predictProbaAsync` | about 200 ms |
| Load a 1 MB model | 26 ms |
| Load a 9.9 MB model from a string | 174 ms |

A rule of thumb: sync for one row or a few hundred, async for thousands of rows and for models over a few hundred KB.

## Async APIs

Every method has an `*Async` form that returns a promise: `predictAsync`, `predictProbaAsync`, `decisionFunctionAsync`, `transformAsync`, `scoreSamplesAsync`, `applyAsync` and `selfTestAsync`. So do the loaders: `loadModelAsync`, and `useModel`, which uses it.

```ts
const probs = await model.predictProbaAsync(rows);
```

Results are the same bits as the sync call's: the same C++ computes every row, whichever path it takes.

An async call reads its input on the JS thread first, because JavaScript values can only be read there, and then computes elsewhere:

- A **`Float64Array`** is copied before the call returns. You can reuse it at once.
- **Row objects**: up to 10,000 are read before the call returns. More than that are read 10,000 at a time, with the event loop running in between so the app keeps drawing. Don't change the array or its rows until the promise settles.

## Worker threads

Async work runs on a pool of worker threads shared by every model: one thread fewer than the device's cores, and at most 4, so the JS and UI threads always keep a core. A batch of at least 2,000 rows is split by rows across the workers. Rows never interact, so splitting doesn't change any result. An error is still the one the first bad row gives.

Several async calls at once share the same workers, so starting ten calls doesn't start forty threads.

## Disposing during async work

An async call holds its own reference to the model, so calling `dispose()` while it runs is safe: the call finishes and resolves normally, and the memory is freed after it. Later calls throw `model has been disposed`.

## Measuring it yourself

The [benchmark app](example-apps.md#benchmark) measures the longest gap between timer callbacks on the JS thread during a call. On Android, `setTimeout(0)` fires on frame boundaries, so even an idle app shows gaps of 17 to 20 ms. An async call of 100,000 row objects stayed within a few milliseconds of that. A sync call of 10,000 rows blocks for its whole 60 ms.

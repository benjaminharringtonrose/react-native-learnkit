"""Clustering with predict, and FeatureAgglomeration (cpp/Clustering.cpp)."""

import numpy as np
from ..errors import ExportError
from ._base import _floats, register


@register("FeatureAgglomeration")
def _feature_agglomeration(step):
    # transform: each cluster's columns pooled (np.mean as np.bincount sums
    # them); inverse_transform: X[..., inverse].
    pooling = {np.mean: "mean", np.max: "max", np.amax: "max", np.min: "min", np.amin: "min",
               np.median: "median"}.get(step.pooling_func)
    if pooling is None:
        raise ExportError(
            f"FeatureAgglomeration(pooling_func={getattr(step.pooling_func, '__name__', step.pooling_func)!r}) is "
            "not supported; use np.mean, np.max, np.min or np.median"
        )
    labels = np.asarray(step.labels_)
    unique, inverse = np.unique(labels, return_inverse=True)
    if not np.array_equal(unique, np.arange(len(unique))):
        raise ExportError("FeatureAgglomeration.labels_ must number the clusters 0 to n - 1")
    return {"type": "FeatureAgglomeration", "labels": inverse.astype(int).tolist(), "pooling": pooling}


@register("KMeans", "MiniBatchKMeans")
def _kmeans(step):
    # predict: the first centre with the smallest |c|^2 - 2 x.c; transform:
    # sqrt(max(0, -2 x.c + |x|^2 + |c|^2)). center_norms is sklearn's own
    # row_norms(centers, squared=True), which both use.
    from sklearn.utils.extmath import row_norms

    name = type(step).__name__
    centers = np.asarray(step.cluster_centers_)
    if centers.dtype != np.float64:
        raise ExportError(
            f"{name} was fitted on {centers.dtype} data; scikit-learn then clusters in {centers.dtype}, which the "
            "runtime doesn't repeat. Fit it on float64 data"
        )
    return {
        "type": name,
        "centers": [_floats(c, f"{name}.cluster_centers_") for c in centers],
        "center_norms": _floats(row_norms(centers, squared=True), f"{name} center norms"),
    }


def _float64_centers(name, centers, attribute):
    centers = np.asarray(centers)
    if centers.dtype != np.float64:
        raise ExportError(
            f"{name} was fitted on {centers.dtype} data; scikit-learn then clusters in {centers.dtype}, which the "
            "runtime doesn't repeat. Fit it on float64 data"
        )
    return [_floats(c, f"{name}.{attribute}") for c in centers]


@register("AffinityPropagation", "MeanShift")
def _nearest_centre(step):
    # predict: pairwise_distances_argmin(X, cluster_centers_), the nearest
    # centre, as KMeans's (no transform).
    from sklearn.utils.extmath import row_norms

    name = type(step).__name__
    if getattr(step, "affinity", None) == "precomputed":
        raise ExportError("AffinityPropagation(affinity='precomputed') has no centres to predict with")
    centers = np.asarray(step.cluster_centers_)
    if centers.shape[0] == 0:
        raise ExportError(f"{name} didn't converge, so it has no centres (its predict gives -1 for every row)")
    return {
        "type": name,
        "centers": _float64_centers(name, centers, "cluster_centers_"),
        "center_norms": _floats(row_norms(centers, squared=True), f"{name} center norms"),
    }


@register("Birch")
def _birch(step):
    # predict: subcluster_labels_ of the nearest subcluster; transform: the
    # distance to each subcluster (euclidean_distances).
    labels = np.asarray(step.subcluster_labels_)
    if labels.min() < 0:
        raise ExportError("Birch's global clusterer left subclusters unlabelled (-1); the runtime needs a cluster each")
    doc = {
        "type": "Birch",
        "centers": _float64_centers("Birch", step.subcluster_centers_, "subcluster_centers_"),
        "center_norms": _floats(step._subcluster_norms, "Birch._subcluster_norms"),
    }
    if not np.array_equal(labels, np.arange(len(labels))):
        doc["labels"] = [int(v) for v in labels]
    return doc


@register("BisectingKMeans")
def _bisecting_kmeans(step):
    # predict: down _bisecting_tree from the root, to the child whose centre
    # (plus _X_mean, as _predict_recursive adds it) is nearer by KMeans's
    # |c|^2 - 2 x.c, the left on a tie; transform: as KMeans.
    from sklearn.utils.extmath import row_norms

    nodes, left, right, label = [], [], [], []
    queue = [step._bisecting_tree]
    while queue:  # breadth first: children come after their parent
        node = queue.pop(0)
        nodes.append(node)
        if node.left is None:
            left.append(-1)
            right.append(-1)
            label.append(int(node.label))
        else:
            n = len(nodes) + len(queue)
            left.append(n)
            right.append(n + 1)
            label.append(-1)
            queue += [node.left, node.right]
    centers = np.vstack([node.center for node in nodes])
    if hasattr(step, "_X_mean"):
        centers += step._X_mean
    flat = np.asarray(step.cluster_centers_)
    return {
        "type": "BisectingKMeans",
        "centers": _float64_centers("BisectingKMeans", flat, "cluster_centers_"),
        "center_norms": _floats(row_norms(flat, squared=True), "BisectingKMeans center norms"),
        "left": left,
        "right": right,
        "label": label,
        "node_centers": _float64_centers("BisectingKMeans", centers, "cluster_centers_"),
        "node_center_norms": _floats(row_norms(centers, squared=True), "BisectingKMeans node norms"),
    }

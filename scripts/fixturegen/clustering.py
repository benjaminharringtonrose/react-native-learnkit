"""Clustering with predict and transform."""

import numpy as np
import pandas as pd
from sklearn.cluster import AffinityPropagation, Birch, BisectingKMeans, KMeans, MeanShift, MiniBatchKMeans
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import cancer, diabetes, iris


def add_fixtures(add):
    """Clustering with predict and transform."""
    # Clustering: predict (the nearest centre) and transform (distances).
    # Extra rows sit on a centre and halfway between two.
    def on_centers(model_X):
        def rows(X):
            fitted = KMeans(n_clusters=3, n_init=1, random_state=0).fit(X)
            c = fitted.cluster_centers_
            return pd.DataFrame(np.vstack([c, (c[:1] + c[1:2]) / 2]), columns=X.columns)
        return rows
    add("kmeans", KMeans(n_clusters=3, n_init=1, random_state=0), iris(), extra=on_centers(iris))
    add("kmeans_scaled", make_pipeline(StandardScaler(), KMeans(n_clusters=5, n_init=3, random_state=0)), cancer())
    add("kmeans_raw_large", KMeans(n_clusters=4, n_init=1, random_state=0), cancer())
    # 0.22: fitted and scored on float32 data (scikit-learn computes in float32;
    # the sample is held to float32's precision).
    add("kmeans_float32", KMeans(n_clusters=3, n_init=1, random_state=0), iris(), float32=True)
    add("minibatch_kmeans_float32_scaled",
        make_pipeline(StandardScaler(), MiniBatchKMeans(n_clusters=4, n_init=3, random_state=0)), cancer(), float32=True)
    add("minibatch_kmeans", MiniBatchKMeans(n_clusters=4, n_init=3, random_state=0, batch_size=64), diabetes())
    # 0.20: the other clusterers with a predict.
    add("affinity_propagation", AffinityPropagation(random_state=0), iris())
    add("affinity_propagation_scaled", make_pipeline(StandardScaler(), AffinityPropagation(damping=0.8,
                                                                                         random_state=0)), cancer())
    add("mean_shift", MeanShift(bandwidth=0.9), iris())
    add("mean_shift_scaled", make_pipeline(StandardScaler(), MeanShift(bandwidth=2.0, bin_seeding=True)), diabetes())
    add("birch", Birch(n_clusters=3), iris())
    add("birch_subclusters", make_pipeline(StandardScaler(), Birch(n_clusters=None, threshold=1.5)), diabetes())
    add("birch_kmeans", Birch(n_clusters=KMeans(n_clusters=4, n_init=1, random_state=0), threshold=0.3), iris())
    # Extra rows halfway between the two centres at each split: ties the
    # runtime may settle either way (predictScores accepts sklearn's).
    def on_splits(X):
        fitted = BisectingKMeans(n_clusters=4, random_state=0).fit(X)
        rows, queue = [], [fitted._bisecting_tree]
        while queue:
            node = queue.pop()
            if node.left is not None:
                rows.append((node.left.center + node.right.center) / 2 + fitted._X_mean)
                queue += [node.left, node.right]
        return pd.DataFrame(np.vstack(rows), columns=X.columns)
    add("bisecting_kmeans", BisectingKMeans(n_clusters=4, random_state=0), iris(), extra=on_splits)
    add("bisecting_kmeans_largest", make_pipeline(StandardScaler(), BisectingKMeans(
        n_clusters=6, bisecting_strategy="largest_cluster", random_state=0)), cancer())

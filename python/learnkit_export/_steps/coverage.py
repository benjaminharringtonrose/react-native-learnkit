"""Every scikit-learn estimator that isn't a registered step, and why: structural, a target encoder, or
won't be supported. test_coverage.py checks the lists against `all_estimators()`."""

from .pipelines import UNWRAPPED


STRUCTURAL = ("Pipeline",) + UNWRAPPED
# Taken by export(..., target_encoder=), not as pipeline steps (_targets.py).
TARGET_ENCODERS = ("LabelEncoder", "LabelBinarizer", "MultiLabelBinarizer")

_NO_NEW_ROWS = (
    "it has no predict or transform for new rows: it labels or embeds only the data it was fitted on "
    "(its training labels can go in metadata)"
)
# Estimators that can't run on new data, or aren't models of rows: (an
# ExportError reason, why).
WONT_SUPPORT = {
    **{
        name: ("training_only", _NO_NEW_ROWS)
        for name in (
            "AgglomerativeClustering",
            "ClassicalMDS",
            "DBSCAN",
            "HDBSCAN",
            "MDS",
            "OPTICS",
            "SpectralBiclustering",
            "SpectralClustering",
            "SpectralCoclustering",
            "SpectralEmbedding",
            "TSNE",
        )
    },
    "KernelCenterer": (
        "training_only",
        "it centres a precomputed kernel, which needs the training data's kernel matrix",
    ),
    "PatchExtractor": ("invalid", "it works on images, not rows"),
}

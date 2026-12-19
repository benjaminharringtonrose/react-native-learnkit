#!/usr/bin/env python3
"""Writes the parity fixtures: one .lk.json per supported configuration.

Each fixture is a fitted scikit-learn model or pipeline exported with
learnkit-export, with a parity sample embedded: input rows and every output
sklearn gave for them. The C++ tests (`learnkit_test --fixtures <dir>`) and
`model.selfTest()` on the device check the runtime against those outputs.

    python scripts/generate_fixtures.py               # writes test/fixtures/
    python scripts/generate_fixtures.py --out DIR     # somewhere else

test/fixtures/ is committed, generated with the scikit-learn version named in
test/fixtures/README.md. CI also regenerates the fixtures with every
supported sklearn version and runs the C++ tests on them
(python/tests/test_fixtures.py). Don't hand-edit the files.
"""

import argparse
import json
import inspect
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer, load_diabetes, load_iris
from sklearn.ensemble import (
    RandomTreesEmbedding,
    AdaBoostClassifier,
    AdaBoostRegressor,
    BaggingClassifier,
    BaggingRegressor,
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    IsolationForest,
    RandomForestClassifier,
    RandomForestRegressor,
    StackingClassifier,
    StackingRegressor,
    VotingClassifier,
    VotingRegressor,
)
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor, make_column_transformer
from sklearn.cluster import (AffinityPropagation, Birch, BisectingKMeans, FeatureAgglomeration, KMeans, MeanShift,
                             MiniBatchKMeans)
from sklearn.cross_decomposition import CCA, PLSSVD, PLSCanonical, PLSRegression
from sklearn.decomposition import (
    NMF,
    PCA,
    DictionaryLearning,
    FactorAnalysis,
    FastICA,
    IncrementalPCA,
    KernelPCA,
    LatentDirichletAllocation,
    MiniBatchDictionaryLearning,
    MiniBatchNMF,
    MiniBatchSparsePCA,
    SparseCoder,
    SparsePCA,
    TruncatedSVD,
)
from sklearn.manifold import Isomap, LocallyLinearEmbedding
from sklearn.kernel_approximation import (
    AdditiveChi2Sampler,
    Nystroem,
    PolynomialCountSketch,
    RBFSampler,
    SkewedChi2Sampler,
)
from sklearn.covariance import (
    OAS,
    EllipticEnvelope,
    EmpiricalCovariance,
    GraphicalLasso,
    GraphicalLassoCV,
    LedoitWolf,
    MinCovDet,
    ShrunkCovariance,
)
from sklearn.gaussian_process import GaussianProcessClassifier, GaussianProcessRegressor
from sklearn.gaussian_process.kernels import (
    RBF,
    ConstantKernel,
    DotProduct,
    ExpSineSquared,
    Matern,
    RationalQuadratic,
    WhiteKernel,
)
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.kernel_ridge import KernelRidge
from sklearn.mixture import BayesianGaussianMixture, GaussianMixture
from sklearn.random_projection import GaussianRandomProjection, SparseRandomProjection
from sklearn.feature_extraction import DictVectorizer, FeatureHasher
from sklearn.feature_extraction.text import CountVectorizer, HashingVectorizer, TfidfTransformer, TfidfVectorizer
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, KNNImputer, MissingIndicator, SimpleImputer
from sklearn.feature_selection import (
    RFE,
    RFECV,
    GenericUnivariateSelect,
    SelectFromModel,
    SelectKBest,
    SelectPercentile,
    SequentialFeatureSelector,
    VarianceThreshold,
    f_regression,
)
import sklearn.linear_model as linear_model
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.linear_model import (
    ARDRegression,
    BayesianRidge,
    ElasticNet,
    ElasticNetCV,
    GammaRegressor,
    HuberRegressor,
    Lars,
    LarsCV,
    Lasso,
    LassoCV,
    LassoLars,
    LassoLarsCV,
    LassoLarsIC,
    LinearRegression,
    LogisticRegression,
    LogisticRegressionCV,
    MultiTaskElasticNet,
    MultiTaskElasticNetCV,
    MultiTaskLasso,
    MultiTaskLassoCV,
    OrthogonalMatchingPursuit,
    OrthogonalMatchingPursuitCV,
    Perceptron,
    PoissonRegressor,
    QuantileRegressor,
    RANSACRegressor,
    Ridge,
    RidgeClassifier,
    RidgeClassifierCV,
    RidgeCV,
    SGDClassifier,
    SGDOneClassSVM,
    SGDRegressor,
    TheilSenRegressor,
    TweedieRegressor,
)
from sklearn.neural_network import BernoulliRBM, MLPClassifier, MLPRegressor
from sklearn.isotonic import IsotonicRegression
from sklearn.naive_bayes import BernoulliNB, CategoricalNB, ComplementNB, GaussianNB, MultinomialNB
from sklearn.neighbors import (
    NearestCentroid,
    KNeighborsClassifier,
    KNeighborsRegressor,
    KNeighborsTransformer,
    KernelDensity,
    LocalOutlierFactor,
    NearestNeighbors,
    NeighborhoodComponentsAnalysis,
    RadiusNeighborsClassifier,
    RadiusNeighborsRegressor,
    RadiusNeighborsTransformer,
)
from sklearn.pipeline import FeatureUnion, make_pipeline, make_union
from sklearn.preprocessing import (
    FunctionTransformer,
    QuantileTransformer,
    SplineTransformer,
    LabelBinarizer,
    LabelEncoder,
    MultiLabelBinarizer,
    Binarizer,
    KBinsDiscretizer,
    Normalizer,
    MaxAbsScaler,
    MinMaxScaler,
    OneHotEncoder,
    OrdinalEncoder,
    PolynomialFeatures,
    PowerTransformer,
    RobustScaler,
    StandardScaler,
    TargetEncoder,
)
from sklearn.multiclass import OutputCodeClassifier, OneVsOneClassifier, OneVsRestClassifier
from sklearn.experimental import enable_halving_search_cv  # noqa: F401
from sklearn.metrics import f1_score, make_scorer, r2_score
from sklearn.model_selection import GridSearchCV, HalvingRandomSearchCV, RandomizedSearchCV
from sklearn.semi_supervised import LabelPropagation, LabelSpreading, SelfTrainingClassifier
from sklearn.tree import ExtraTreeClassifier, ExtraTreeRegressor

try:
    from sklearn.model_selection import FixedThresholdClassifier, TunedThresholdClassifierCV
except ImportError:
    FixedThresholdClassifier = TunedThresholdClassifierCV = None
from sklearn.multioutput import ClassifierChain, MultiOutputClassifier, MultiOutputRegressor, RegressorChain
from sklearn.svm import SVC, SVR, LinearSVC, LinearSVR, NuSVC, NuSVR, OneClassSVM
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from learnkit_export import export, to_binary
from learnkit_export._export import STAGED_METHODS, _catboost_categories, _clean_gpc, _final_and_input, _gpc_factor_needs_cleaning, _scored_sample, kneighbors_output, radius_neighbors_output, staged_output

# XGBoost, LightGBM and CatBoost are optional: without them their fixtures are
# left out.
# On macOS XGBoost needs an OpenMP runtime: `brew install libomp`, or point
# DYLD_LIBRARY_PATH at the one scikit-learn's wheel ships (sklearn/.dylibs).
try:
    import xgboost
except Exception:  # ImportError, or XGBoostError without OpenMP
    xgboost = None
try:
    import lightgbm
except Exception:  # ImportError, or OSError without OpenMP
    lightgbm = None
try:
    import catboost
except Exception:
    catboost = None

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_ROWS = 40


def frame(loader):
    data = loader(as_frame=True)
    return data.data, data.target


def iris():
    return frame(load_iris)


def cancer():
    return frame(load_breast_cancer)


def diabetes():
    return frame(load_diabetes)


def two_targets():
    """diabetes with a second target: progression and a blood-serum mix."""
    X, y = diabetes()
    return X, np.column_stack([y, 100 * X["s1"] - 50 * X["s5"] + 3])


def two_labels(numbers=False):
    """iris with two class columns: the species and a size from the sepals,
    as strings (scikit-learn wants every column of the same kind), or with
    `numbers` as 0, 1, 2."""
    X, y = iris_named()
    length = X["sepal length (cm)"]
    size = np.where(length < 5.4, 0, np.where(length < 6.3, 1, 2))
    if numbers:
        return X, np.column_stack([y.map({"setosa": 0, "versicolor": 1, "virginica": 2}).to_numpy(), size])
    return X, np.column_stack([y.to_numpy(), np.array(["small", "medium", "large"])[size]]).astype(object)


def multilabel(n=300, labels=4, seed=3):
    """make_multilabel_classification: count-like features, 0/1 per label."""
    from sklearn.datasets import make_multilabel_classification

    X, Y = make_multilabel_classification(n_samples=n, n_features=8, n_classes=labels, n_labels=2, random_state=seed)
    return pd.DataFrame(X, columns=[f"f{i}" for i in range(8)]), Y


def tagged():
    """multilabel() with each row's labels as a set of tag names, as a
    MultiLabelBinarizer takes them."""
    X, Y = multilabel()
    tags = np.array(["sport", "tech", "food", "travel"])
    return X, [tuple(tags[row == 1]) for row in Y]


def churn_two_labels():
    """churn with two class columns: whether they left, and whether they visit
    often."""
    X, y = churn()
    often = np.where(X["visits"] > 4, "often", "seldom")
    return X, np.column_stack([np.asarray(y), often]).astype(object)


def halves(data):
    """Fit on the even rows; `extra` adds 20 odd rows, which aren't training
    points (a neighbours model's sample rows from X are their own nearest
    neighbour, at distance 0)."""
    X, y = data
    held = X.iloc[1::2]
    return (X.iloc[::2], y.iloc[::2]), lambda _: held.iloc[np.linspace(0, len(held) - 1, 20).astype(int)]


def grid_classes():
    """Small whole-number features: many points at equal distances, so
    neighbours tie at the k-th place."""
    rng = np.random.default_rng(7)
    X = pd.DataFrame(rng.integers(0, 8, size=(240, 4)).astype(float), columns=["a", "b", "c", "d"])
    return X, pd.Series((X.a + X.b + rng.integers(0, 2, size=240)) % 3, name="target").astype(int)


def iris_named():
    """Iris with string class labels."""
    X, y = iris()
    return X, y.map({0: "setosa", 1: "versicolor", 2: "virginica"})


def whole_numbers():
    """Iris in tenths of a centimetre, as integers."""
    X, y = iris()
    return (X * 10).round().astype(np.int64), y


def cancer_named():
    """Breast cancer data with string labels."""
    X, y = cancer()
    return X, y.map({0: "malignant", 1: "benign"})


def partly_labelled():
    """Iris with two thirds of the labels hidden (-1), for self-training."""
    X, y = iris()
    return X, y.where(np.arange(len(y)) % 3 == 0, -1)


def with_missing(seed=0, rate=0.15):
    """Breast cancer data with values knocked out at random."""
    X, y = cancer()
    rng = np.random.default_rng(seed)
    X = X.mask(rng.random(X.shape) < rate)
    return X, y


def with_empty_column():
    """Missing values, plus a column with no value at all in training."""
    X, y = with_missing(seed=1)
    X = X.iloc[:, :8].copy()
    X["never_seen"] = np.nan
    return X, y


def with_sentinel():
    """Missing values marked with -1 instead of NaN."""
    X, y = with_missing(seed=2)
    return X.iloc[:, :10].fillna(-1.0), y


def numpy_regression():
    """Plain arrays, no feature names: the columns become x0, x1, ..."""
    rng = np.random.default_rng(3)
    X = rng.normal(size=(300, 5)) * [1, 10, 100, 0.1, 1000]
    y = X @ [0.5, -0.2, 0.03, 4.0, 0.001] + rng.normal(size=300)
    return X, y


def sparse_counts():
    """Non-negative values, about half of them 0: rows the TF-IDF steps keep
    sparse."""
    rng = np.random.default_rng(6)
    X = rng.random((200, 6)) * (rng.random((200, 6)) > 0.5)
    return X, X @ [1, 2, 3, 4, 5, 6] + rng.random(200)


def diabetes_missing():
    X, y = diabetes()
    rng = np.random.default_rng(4)
    return X.mask(rng.random(X.shape) < 0.1), y


def churn(n=400, seed=5):
    """Synthetic subscription data with string categories (and missing ones),
    a numeric category code, numbers with missing values, and an id column."""
    rng = np.random.default_rng(seed)
    plan = rng.choice(["free", "pro", "team", "enterprise"], n, p=[0.45, 0.3, 0.2, 0.05]).astype(object)
    plan[rng.random(n) < 0.08] = np.nan
    region = rng.choice(["eu", "us", "apac", "latam", "mena"], n, p=[0.35, 0.35, 0.2, 0.07, 0.03]).astype(object)
    device = rng.choice(["ios", "android", "web"], n).astype(object)
    tier = rng.choice([1, 2, 3, 5], n)
    age = rng.normal(38, 11, n).round(1)
    spend = rng.gamma(2.0, 20.0, n).round(2)
    spend[rng.random(n) < 0.1] = np.nan
    visits = rng.poisson(4, n).astype(float)
    score = (
        (plan == "pro") * 1.0
        + (plan == "team") * 1.5
        - (region == "apac") * 0.7
        + (device == "ios") * 0.4
        + tier * 0.2
        + (age - 38) / 15
        - np.nan_to_num(spend, nan=40) / 60
        + rng.normal(0, 0.6, n)
    )
    X = pd.DataFrame(
        {
            "user_id": np.arange(1000, 1000 + n),
            "plan": plan,
            "region": region,
            "device": device,
            "tier": tier,
            "age": age,
            "spend": spend,
            "visits": visits,
        }
    )
    y = pd.Series(np.where(score > 0.9, "churn", "stay"), name="label")
    return X, y


def churn_three():
    """churn() with three classes."""
    X, y = churn(seed=6)
    score = X["age"].to_numpy() + (X["plan"] == "pro") * 10
    return X, pd.Series(pd.cut(score, 3, labels=["low", "mid", "high"]).astype(str))


def churn_regression():
    X, y = churn(seed=7)
    target = X["visits"] * 3 + (X["plan"] == "team") * 10 - (X["region"] == "eu") * 4 + X["age"] / 10
    return X, target


def repeated_values():
    """Diabetes data rounded to few distinct values, so quantiles repeat."""
    X, y = diabetes()
    return (X * 20).round(), y


def churn_clean():
    """Some of churn()'s columns, without missing values, for transformers
    that take no NaN."""
    X, y = churn(seed=12)
    X = X[["plan", "device", "age", "spend", "visits"]]
    return X.fillna({"plan": "free", "device": "web"}).fillna(X.median(numeric_only=True)), y


def churn_strings():
    """churn()'s string columns alone, for steps that read every column as
    categories."""
    X, y = churn(seed=6)
    return X[["plan", "region", "device"]], y


def churn_categorical():
    """churn() with pandas category dtypes, for categorical_features="from_dtype"."""
    X, y = churn(seed=8)
    X = X.drop(columns="user_id")
    for c in ("plan", "region", "device"):
        X[c] = X[c].astype("category")
    return X, y


def pandas_categories(data):
    """churn's category columns as pandas categories, as XGBoost
    (enable_categorical) and LightGBM read them."""
    X, y = data
    X = X.copy()
    for c in ("plan", "region", "device", "tier"):
        X[c] = X[c].astype("category")
    return X, y


def unseen_categories(X):
    """unseen(), for pandas category columns: rows with categories the model
    never saw, and missing ones."""
    return unseen(X.astype({c: object for c in ("plan", "region", "device", "tier")}))


def missing_categories(X):
    """Rows with missing categories (XGBoost refuses unseen ones)."""
    rows = X.iloc[:4].copy()
    rows.loc[rows.index[[0, 2]], "plan"] = np.nan
    rows.loc[rows.index[[1, 2]], "region"] = np.nan
    return rows


def unseen(X):
    """Rows with categories the model never saw, and missing ones."""
    rows = X.iloc[:6].copy()
    rows["plan"] = ["platinum", None, "free", "trial", "pro", None]
    rows["region"] = ["eu", "antarctica", "moon", "us", None, "apac"]
    return rows


def catboost_churn(data=None):
    """churn() as CatBoost takes it: no missing category (CatBoost refuses
    one), and without the id column."""
    X, y = data or churn()
    X = X.drop(columns=["user_id"])
    return X.assign(plan=X["plan"].fillna("none")), y


def catboost_unseen(X):
    """Rows with categories the model never saw: strings of every length
    CatBoost's hash treats differently, and a whole number."""
    rows = X.iloc[:8].copy()
    rows["plan"] = ["platinum", "", "free", "trial", "pro", "a plan name of 17 to 32 bytes",
                    "a plan name between thirty-three and sixty-four bytes long", "team"]
    rows["region"] = ["eu", "antarctica", "moon", "us", "ünïcödé", "apac", "eu",
                      "a region whose name goes well past sixty-four bytes, so that the long path of the hash runs"]
    rows["tier"] = [1, 2, 99, 5, -4, 3, 1, 2]
    return rows


def shop_sales(n=500, seed=3):
    """Sales whose size depends on pairs of categories and on a category
    with a number, so that CatBoost combines features."""
    rng = np.random.default_rng(seed)
    shop = rng.integers(0, 7, n)
    item = rng.integers(0, 6, n)
    day = rng.choice(["mon", "sat", "sun"], n).astype(object)
    price = rng.gamma(2.0, 10.0, n).round(2)
    stock = rng.normal(0, 1, n).round(3)
    pair = rng.normal(0, 1, (7, 6))[shop, item]
    y = pair + np.where(day == "sat", 1, -1) * np.sign(stock) + (price > 20) * (item == 2) * 2 + rng.normal(0, 0.2, n)
    X = pd.DataFrame({
        "shop": np.array([f"shop {i}" for i in range(7)], dtype=object)[shop],
        "item": np.array([f"item {i}" for i in range(6)], dtype=object)[item],
        "day": day,
        "price": price,
        "stock": stock,
    })
    return X, pd.Series(y)


def shop_unseen(X):
    """Rows with a shop, an item or a day the model never saw."""
    rows = X.iloc[:6].copy()
    rows["shop"] = ["shop 0", "shop 99", "shop 3", "pop-up", "shop 5", "shop 6"]
    rows["item"] = ["item 1", "item 2", "item 77", "item 4", "item 5", "gift card"]
    rows["day"] = ["mon", "sat", "sun", "sat", "fri", "mon"]
    return rows


def counts(seed=9):
    """Word-count-like data for the discrete naive Bayes models."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 3, 300)
    rates = np.array([[3, 1, 0.2, 2, 0.5, 1], [0.5, 2, 3, 0.2, 1, 1], [1, 1, 1, 3, 3, 0.1]])
    X = rng.poisson(rates[y]).astype(float)
    return pd.DataFrame(X, columns=[f"word_{i}" for i in range(6)]), pd.Series(np.array(["sport", "tech", "food"])[y])


# Words for messages(): each intent's own words, words every intent uses, and
# words in other scripts and cases (accents, Greek sigma, Turkish dotted I,
# German sharp s, CJK, emoji), so the fixtures cover what str.lower() and \w
# do with them.
INTENT_WORDS = {
    "refund": ["refund", "money", "back", "charged", "twice", "Rückerstattung", "remboursé", "退款", "ΕΠΙΣΤΡΟΦΗ"],
    "shipping": ["package", "delivery", "tracking", "late", "arrived", "Lieferung", "colis", "配送", "ΑΠΟΣΤΟΛΗΣ"],
    "account": ["password", "login", "email", "locked", "reset", "Konto", "connexion", "账户", "ΚΩΔΙΚΟΣ"],
}
COMMON_WORDS = ["my", "the", "I", "please", "order", "help", "is", "it", "not", "a", "Straße", "İstanbul",
                "café", "naïve", "ΣΑΣ", "😀", "👍🏽", "THANKS", "x", "2", "o'clock", "e-mail", "snake_case"]


def dicts(n=300, seed=21):
    """Rows as dicts, as DictVectorizer takes them: a string key, number
    keys, and keys a row leaves out. A tuple (array of dicts, y)."""
    rng = np.random.default_rng(seed)
    rows, y = [], []
    for _ in range(n):
        row = {"city": str(rng.choice(["amsterdam", "berlin", "paris", "rome"])), "age": float(rng.integers(18, 80))}
        if rng.random() < 0.7:
            row["spend"] = float(np.round(rng.gamma(2.0, 40.0), 2))
        if rng.random() < 0.4:
            row["plan"] = str(rng.choice(["free", "pro"]))
        if rng.random() < 0.2:
            row["visits"] = int(rng.integers(0, 30))
        rows.append(row)
        y.append(int(row["age"] < 40) ^ int(row.get("plan") == "pro") ^ int(row["city"] == "rome"))
    return np.array(rows, dtype=object), np.array(y)


def unseen_dicts(X):
    """Rows with an unknown string, an unknown key, no keys and a negative
    spend."""
    return np.array([{"city": "lisbon", "age": 30.0}, {"colour": "red", "age": 50.0}, {}, {"city": "paris",
                     "spend": -1e4}], dtype=object)


def objects(values):
    """A 1-D object array of `values` (lists stay lists, not a 2-D array)."""
    out = np.empty(len(values), dtype=object)
    out[:] = values
    return out


def token_lists(seed=11):
    """messages() as lists of words, as FeatureHasher(input_type="string")
    takes them."""
    X, y = messages(seed=seed)
    return objects([text.lower().replace("!", "").replace("?", "").replace(".", "").replace(",", "").split()
                    for text in X]), y


def unseen_tokens(X):
    """Lists of words: empty, unknown words, repeats."""
    return objects([[], ["zebra", "quokka"], ["refund", "refund", "refund"], ["ünïcode", "a=b", "x y"]])


def pair_rows():
    """dicts() as lists of (name, value) pairs, a string value as itself."""
    X, y = dicts()
    return objects([list(row.items()) for row in X]), y


def unseen_pairs(X):
    return objects([[], [("colour", "red"), ("age", 50.0)], [("age", 30.0), ("age", 12.0)]])


def tags_frame():
    """A DataFrame with a column of word lists beside a number."""
    X, y = token_lists(seed=12)
    rng = np.random.default_rng(12)
    return pd.DataFrame({"tags": X, "spend": rng.gamma(2.0, 20.0, len(X)).round(2)}), y


def unseen_dicts_with_nan(X):
    """unseen_dicts(), and a NaN and a boolean value: FeatureHasher passes
    them through."""
    return objects(list(unseen_dicts(X)) + [{"age": float("nan"), "member": True}])


def messages(n=300, seed=11):
    """Synthetic support messages in three intents, as a list of strings."""
    rng = np.random.default_rng(seed)
    intents = list(INTENT_WORDS)
    y = rng.integers(0, 3, n)
    texts = []
    for label in y:
        own = INTENT_WORDS[intents[label]]
        words = [own[i] for i in rng.integers(0, len(own), rng.integers(1, 5))]
        words += [COMMON_WORDS[i] for i in rng.integers(0, len(COMMON_WORDS), rng.integers(0, 8))]
        rng.shuffle(words)
        punct = rng.choice(["", "!", "?", "...", ", "])
        texts.append(" ".join(words) + punct)
    return np.array(texts, dtype=object), pd.Series(np.array(intents)[y], name="intent")


def messages_frame():
    """messages() as a DataFrame column beside a category and a number."""
    X, y = messages(seed=12)
    rng = np.random.default_rng(12)
    frame = pd.DataFrame({
        "message": X,
        "plan": rng.choice(["free", "pro", "team"], len(X)).astype(object),
        "spend": rng.gamma(2.0, 20.0, len(X)).round(2),
    })
    return frame, y


def unseen_text(X):
    """Texts the vectorizer never saw: empty, only unknown words, other
    cases and scripts."""
    rows = ["", "   ", "zzz qqq unknown words only", "REFUND REFUND refund", "ΣΑΣ ΣΑΣ.", "ΌΣΟΣ ΣΑΣ", "😀😀 👍🏽",
            "İSTANBUL istanbul", "STRASSE straße ẞ", "the my a", "x 2 o'clock", "退款 配送 账户 中文",
            "Package\tdelivery\nlate", "ﬁne ﬂow ＡＢＣ", "e\u0301 café"]
    if isinstance(X, pd.DataFrame):
        frame = X.iloc[: len(rows)].copy()
        frame["message"] = rows
        return frame
    return np.array(rows, dtype=object)


def with_nan(X):
    """A few rows of X with NaN in some columns: missing values at predict
    time for a model fitted without any."""
    rows = X.iloc[:6].copy()
    for i in range(len(rows)):
        rows.iloc[i, i % rows.shape[1]] = np.nan
        rows.iloc[i, (3 * i + 1) % rows.shape[1]] = np.nan
    return rows


def take(X, rows):
    return X.iloc[rows] if isinstance(X, pd.DataFrame) else X[rows]


def stack(rows, extra):
    if isinstance(rows, pd.DataFrame):
        out = pd.concat([rows, extra])
        # pandas categories stay categories (concat makes them objects when
        # the extra rows hold others): the boosters read them by value.
        for c in rows.columns:
            if isinstance(rows[c].dtype, pd.CategoricalDtype):
                out[c] = out[c].astype("category")
        return out
    return np.concatenate([rows, extra]) if rows.ndim == 1 else np.vstack([rows, extra])


def sample_rows(model, X, extra=None, spread=True):
    """SAMPLE_ROWS rows spread over X (unless not `spread`), plus `extra` (rows
    outside the training range), minus rows a classifier puts almost exactly on
    a decision boundary, where float rounding could flip the label."""
    n = len(X)
    rows = take(X, np.linspace(0, n - 1, SAMPLE_ROWS).astype(int))
    if not spread:
        rows = extra
    elif extra is not None:
        rows = stack(rows, extra)
    scores = None
    if hasattr(model, "decision_function"):
        scores = model.decision_function
    elif hasattr(model, "predict_joint_log_proba"):
        scores = model.predict_joint_log_proba
    if scores is not None:
        d = np.asarray(scores(rows))
        if d.ndim == 1:
            margin = np.abs(d)
        else:
            top = np.sort(d, axis=1)
            margin = top[:, -1] - top[:, -2]
        rows = take(rows, margin > 1e-6)
    return rows


def has_param(cls, name):
    return name in inspect.signature(cls).parameters


def fixtures():
    """(name, model, X, y, extra sample rows or None). Models are unfitted."""
    out = []

    # native: also save the fitted booster in its library's own format
    # ("json" or "ubj" for XGBoost, "txt" for LightGBM) as <name>.model.<ext>.
    def add(name, model, data, extra=None, packed=False, native=None, target=None):
        # target: an encoder for y (LabelEncoder, LabelBinarizer,
        # MultiLabelBinarizer); the model is fitted on what it writes, and the
        # file names the original labels.
        out.append((name, model, data, extra, packed, native, target))

    # Scalers alone (transform) and in front of an estimator.
    add("standard_scaler", StandardScaler(), diabetes())
    add("standard_scaler_no_mean", StandardScaler(with_mean=False), diabetes())
    add("min_max_scaler", MinMaxScaler(), iris())
    add(
        "min_max_scaler_clip",
        MinMaxScaler(feature_range=(-1, 1), clip=True),
        iris(),
        extra=lambda X: X.iloc[:5] * 3 - 2,
    )
    add("max_abs_scaler", MaxAbsScaler(), diabetes())
    if has_param(MaxAbsScaler, "clip"):
        add("max_abs_scaler_clip", MaxAbsScaler(clip=True), diabetes(), extra=lambda X: X.iloc[:5] * 4)
    add("robust_scaler", RobustScaler(quantile_range=(10, 90)), diabetes())
    add("robust_scaler_no_centering", RobustScaler(with_centering=False), diabetes())

    # SimpleImputer.
    add("simple_imputer_mean_indicator", SimpleImputer(strategy="mean", add_indicator=True), with_missing())
    add("simple_imputer_median", SimpleImputer(strategy="median"), with_missing())
    add("simple_imputer_most_frequent", SimpleImputer(strategy="most_frequent"), with_missing())
    add("simple_imputer_constant", SimpleImputer(strategy="constant", fill_value=-7.5), with_missing())

    # RFE and RFECV as the last step: their estimator_ on the columns kept.
    add("rfe_final", RFE(Ridge(), n_features_to_select=4), diabetes())
    add("rfecv_final_pipeline", make_pipeline(StandardScaler(), RFECV(LogisticRegression(max_iter=2000), cv=3)),
        cancer())

    # QuantileTransformer, both distributions; rows past the quantiles clip.
    def wide(X):
        return X * 3 - X.mean()
    add("quantile_uniform", QuantileTransformer(n_quantiles=100), diabetes(), extra=wide)
    add("quantile_normal", QuantileTransformer(output_distribution="normal"), cancer(), extra=wide)
    add("quantile_repeats", QuantileTransformer(n_quantiles=50), repeated_values(), extra=wide)
    add("quantile_missing", make_pipeline(QuantileTransformer(output_distribution="normal", n_quantiles=200),
                                          SimpleImputer(), LogisticRegression(max_iter=2000)), with_missing())
    add("quantile_logistic", make_pipeline(QuantileTransformer(), LogisticRegression(max_iter=2000)), cancer())

    # SplineTransformer: every extrapolation; rows past the knots.
    for ex in ("constant", "linear", "continue", "periodic"):
        add(f"spline_{ex}", SplineTransformer(n_knots=5, degree=3, extrapolation=ex), diabetes(), extra=wide)
    add("spline_error", SplineTransformer(), diabetes())
    add("spline_degree1_linear", SplineTransformer(n_knots=4, degree=1, extrapolation="linear", include_bias=False),
        diabetes(), extra=wide)
    add("spline_quantile_knots",
        make_pipeline(SplineTransformer(n_knots=6, degree=2, knots="quantile"), Ridge()), diabetes(), extra=wide)
    add("spline_periodic_degree0", SplineTransformer(n_knots=7, degree=0, extrapolation="periodic"), diabetes(),
        extra=wide)
    if has_param(SplineTransformer, "handle_missing"):
        add("spline_missing", make_pipeline(SplineTransformer(handle_missing="zeros"), LogisticRegression(max_iter=3000)),
            with_missing())

    # FunctionTransformer with numpy functions (each way, for inverse_transform).
    add("function_log1p", FunctionTransformer(np.log1p, inverse_func=np.expm1), cancer())
    add("function_sqrt_missing", FunctionTransformer(np.sqrt), with_missing())
    add("function_exact", make_pipeline(FunctionTransformer(np.rint), FunctionTransformer(np.square, inverse_func=np.sqrt)),
        diabetes())
    # No func, but an inverse: transform passes the values on, inverse_transform doesn't.
    add("function_inverse_only", make_pipeline(FunctionTransformer(None, inverse_func=np.exp), StandardScaler()),
        diabetes())
    add("function_log_logistic", make_pipeline(FunctionTransformer(np.log1p), StandardScaler(), LogisticRegression()),
        cancer())
    add("function_in_columns",
        make_pipeline(make_column_transformer((FunctionTransformer(np.tanh), slice(0, 4)), remainder="passthrough"),
                      Ridge()), diabetes())

    # FeatureUnion: every branch on every column, side by side, with weights.
    add("feature_union", make_union(StandardScaler(), MinMaxScaler()), diabetes())
    add("feature_union_weights",
        make_pipeline(FeatureUnion([("std", StandardScaler()), ("raw", "passthrough"), ("gone", "drop"),
                                    ("pca", PCA(n_components=3))],
                                   transformer_weights={"std": 2.5, "pca": 0.3}), Ridge()), diabetes())
    add("feature_union_missing",
        make_pipeline(make_union(SimpleImputer(), MissingIndicator()), LogisticRegression(max_iter=2000)),
        with_missing())
    add("feature_union_categories",
        make_pipeline(FeatureUnion([("onehot", OneHotEncoder(handle_unknown="ignore")),
                                    ("ordinal", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1,
                                                               encoded_missing_value=-2))],
                                   transformer_weights={"ordinal": 0.5}),
                      LogisticRegression(max_iter=2000)), churn_strings())
    # DictVectorizer: dict rows, keys a row may leave out.
    add("dict_vectorizer", DictVectorizer(sparse=False), dicts(),
        extra=lambda X: np.concatenate([unseen_dicts(X), np.array([{"age": None, "city": "rome"}, {"spend": -1e300}],
                                                                 dtype=object)]))
    add("dict_vectorizer_unsorted", DictVectorizer(separator=":", sort=False), dicts(seed=22), extra=unseen_dicts)
    add("dict_vectorizer_logistic", make_pipeline(DictVectorizer(), StandardScaler(with_mean=False),
                                                  LogisticRegression(max_iter=2000)), dicts(), extra=unseen_dicts)
    add("dict_vectorizer_forest", make_pipeline(DictVectorizer(), RandomForestClassifier(n_estimators=10, max_depth=5,
                                                                                         random_state=0)),
        dicts(seed=23), extra=unseen_dicts)
    # A sparse matrix into a scaler: scikit-learn multiplies its stored values
    # by 1 / scale_ (after a text vectorizer too: count_standard_scaler).
    add("dict_vectorizer_max_abs_scaler", make_pipeline(DictVectorizer(), MaxAbsScaler()), dicts(seed=24),
        extra=unseen_dicts)
    add("dict_vectorizer_robust_scaler", make_pipeline(DictVectorizer(), RobustScaler(with_centering=False)),
        dicts(seed=25), extra=unseen_dicts)
    # A union of text vectorizers on the one text input (word unigrams with
    # TF-IDF beside counts of word pairs).
    add("feature_union_text",
        make_pipeline(make_union(TfidfVectorizer(), CountVectorizer(ngram_range=(2, 2), min_df=2)),
                      LogisticRegression(max_iter=2000)), messages())
    # Branches that each read some of the columns: a column one leaves unused
    # takes the kind the other reads it as.
    add("feature_union_columns",
        make_pipeline(make_union(make_column_transformer((StandardScaler(), ["age", "spend"]),
                                                         (OneHotEncoder(handle_unknown="ignore"), ["plan", "device"])),
                                 make_column_transformer((MinMaxScaler(), ["age", "visits"]))),
                      LogisticRegression(max_iter=3000)), churn_clean())
    # ColumnTransformer with transformer_weights (schema_version 4).
    add("column_transformer_weights",
        make_pipeline(ColumnTransformer([("a", StandardScaler(), slice(0, 5)), ("b", "passthrough", slice(5, 8))],
                                        transformer_weights={"a": 3.0, "b": -0.25}), Ridge()), diabetes())

    # KNNImputer: the k nearest stored rows by nan_euclidean distance.
    add("knn_imputer", KNNImputer(), with_missing())
    add("knn_imputer_distance", KNNImputer(n_neighbors=3, weights="distance"), with_missing(seed=4))
    add("knn_imputer_indicator", make_pipeline(KNNImputer(n_neighbors=7, add_indicator=True), StandardScaler(),
                                               LogisticRegression(max_iter=2000)), with_missing(seed=5))
    add("knn_imputer_empty", KNNImputer(keep_empty_features=True), with_empty_column())
    add("knn_imputer_drops_empty", KNNImputer(n_neighbors=2), with_empty_column())
    add("knn_imputer_sentinel", KNNImputer(missing_values=-1.0, n_neighbors=4), with_sentinel())
    add("knn_imputer_sparse_rows", KNNImputer(n_neighbors=10), with_missing(rate=0.6))
    # More neighbours than stored rows: every donor, as scikit-learn takes.
    add("knn_imputer_every_donor", KNNImputer(n_neighbors=1000), with_missing(seed=6))

    # IterativeImputer: each feature's estimator in order, every round.
    add("iterative_imputer", IterativeImputer(max_iter=5, random_state=0), with_missing())
    # No rounds: the initial imputation alone.
    add("iterative_imputer_no_rounds", IterativeImputer(max_iter=0), with_missing(seed=7))
    add("iterative_imputer_options",
        IterativeImputer(max_iter=4, n_nearest_features=5, imputation_order="random", initial_strategy="median",
                         min_value=-1.0, max_value=40.0, add_indicator=True, random_state=2), with_missing(seed=7))
    add("iterative_imputer_forest",
        make_pipeline(IterativeImputer(estimator=ExtraTreesRegressor(n_estimators=4, max_depth=4, random_state=0),
                                       max_iter=2, random_state=0), LogisticRegression(max_iter=3000)),
        with_missing(seed=8))
    add("iterative_imputer_empty", IterativeImputer(max_iter=3, keep_empty_features=True, random_state=1),
        with_empty_column())
    add("iterative_imputer_drops_empty", IterativeImputer(max_iter=3, imputation_order="descending", random_state=1),
        with_empty_column())
    add("iterative_imputer_knn", IterativeImputer(estimator=KNeighborsRegressor(n_neighbors=4), max_iter=2,
                                                  skip_complete=True, random_state=0), with_missing(seed=9))

    # MissingIndicator alone: a 0/1 column per column it flags.
    add("missing_indicator", MissingIndicator(), with_missing())
    add("missing_indicator_all", MissingIndicator(features="all"), with_missing())
    add("missing_indicator_sentinel", MissingIndicator(missing_values=-1.0, error_on_new=False), with_sentinel())
    add("missing_indicator_columns",
        make_pipeline(make_column_transformer((SimpleImputer(), slice(0, 6)), (MissingIndicator(), slice(0, 6))),
                      LogisticRegression(max_iter=1000)), with_missing())
    add("simple_imputer_drops_empty", SimpleImputer(strategy="mean", add_indicator=True), with_empty_column())
    add("simple_imputer_keeps_empty", SimpleImputer(strategy="mean", keep_empty_features=True), with_empty_column())
    add("simple_imputer_sentinel", SimpleImputer(missing_values=-1.0, strategy="median"), with_sentinel())

    # Linear regressors.
    add("linear_regression", LinearRegression(), diabetes())
    add("linear_regression_no_intercept", LinearRegression(fit_intercept=False), numpy_regression())
    add("ridge", make_pipeline(StandardScaler(), Ridge(alpha=2.0)), diabetes())
    add("lasso", make_pipeline(RobustScaler(), Lasso(alpha=0.1)), diabetes())
    add("elastic_net", make_pipeline(MinMaxScaler(), ElasticNet(alpha=0.01, l1_ratio=0.3)), diabetes())
    add("sgd_regressor", make_pipeline(StandardScaler(), SGDRegressor(random_state=0)), diabetes())

    # The rest of the linear family (0.12): other solvers and the CV forms,
    # all predicting X @ coef_ + intercept_.
    add("ridge_cv", make_pipeline(StandardScaler(), RidgeCV(alphas=(0.1, 1.0, 10.0))), diabetes())
    add("lasso_cv", make_pipeline(StandardScaler(), LassoCV(cv=3, random_state=0)), diabetes())
    add("elastic_net_cv", make_pipeline(StandardScaler(), ElasticNetCV(l1_ratio=(0.2, 0.8), cv=3)), diabetes())
    add("lars", make_pipeline(StandardScaler(), Lars(n_nonzero_coefs=6)), diabetes())
    add("lars_cv", LarsCV(cv=3), diabetes())
    add("lasso_lars", make_pipeline(StandardScaler(), LassoLars(alpha=0.05)), diabetes())
    add("lasso_lars_cv", make_pipeline(StandardScaler(), LassoLarsCV(cv=3)), diabetes())
    add("lasso_lars_ic", make_pipeline(StandardScaler(), LassoLarsIC(criterion="bic")), diabetes())
    add("omp", make_pipeline(StandardScaler(), OrthogonalMatchingPursuit(n_nonzero_coefs=4)), diabetes())
    add("omp_cv", OrthogonalMatchingPursuitCV(cv=3), diabetes())
    add("huber", make_pipeline(StandardScaler(), HuberRegressor(max_iter=500)), diabetes())
    add("quantile_regressor", make_pipeline(StandardScaler(), QuantileRegressor(quantile=0.8, alpha=0.01)), diabetes())
    add("theil_sen", make_pipeline(StandardScaler(), TheilSenRegressor(random_state=0)), diabetes())
    add("ard_regression", ARDRegression(), diabetes())
    add("bayesian_ridge", make_pipeline(StandardScaler(), BayesianRidge()), diabetes())
    add("linear_svr", make_pipeline(StandardScaler(), LinearSVR(random_state=0, max_iter=5000)), diabetes())
    add("ransac", RANSACRegressor(random_state=0), diabetes())
    add("ransac_pipeline", RANSACRegressor(make_pipeline(StandardScaler(), Ridge()), min_samples=50, random_state=0),
        diabetes())
    add("multi_task_lasso", make_pipeline(StandardScaler(), MultiTaskLasso(alpha=0.5)), two_targets())
    add("multi_task_elastic_net", make_pipeline(StandardScaler(), MultiTaskElasticNet(alpha=0.5)), two_targets())
    add("multi_task_lasso_cv", make_pipeline(StandardScaler(), MultiTaskLassoCV(cv=3)), two_targets())
    add("multi_task_elastic_net_cv", make_pipeline(StandardScaler(), MultiTaskElasticNetCV(cv=3)), two_targets())
    if hasattr(linear_model, "PassiveAggressiveRegressor"):  # removed in scikit-learn 1.10
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            add("passive_aggressive_regressor",
                make_pipeline(StandardScaler(), linear_model.PassiveAggressiveRegressor(random_state=0)), diabetes())

    # The GLMs: predict is exp of the linear predictor (a log link), or the
    # predictor itself (Tweedie with power <= 0).
    add("poisson", make_pipeline(StandardScaler(), PoissonRegressor(alpha=0.1)), diabetes())
    add("gamma", make_pipeline(StandardScaler(), GammaRegressor(alpha=0.1)), diabetes())
    add("tweedie", make_pipeline(StandardScaler(), TweedieRegressor(power=1.5, alpha=0.1)), diabetes())
    add("tweedie_identity", make_pipeline(StandardScaler(), TweedieRegressor(power=0)), diabetes())
    add("tweedie_log_normal", make_pipeline(StandardScaler(), TweedieRegressor(power=0, link="log")), diabetes())

    # The Dummy models' fixed strategies. They read no column, so missing
    # values pass.
    add("dummy_regressor", DummyRegressor(), diabetes())
    add("dummy_regressor_quantile", DummyRegressor(strategy="quantile", quantile=0.9), with_missing())
    add("dummy_regressor_two_targets", DummyRegressor(strategy="median"), two_targets())

    # Logistic regression.
    add("logistic_binary", make_pipeline(StandardScaler(), LogisticRegression()), cancer())
    add("logistic_multinomial", LogisticRegression(max_iter=1000), iris())
    add("logistic_string_labels", make_pipeline(MaxAbsScaler(), LogisticRegression()), iris_named())
    add("logistic_liblinear", make_pipeline(StandardScaler(), LogisticRegression(solver="liblinear", random_state=0)), cancer())
    if has_param(LogisticRegression, "multi_class"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            add("logistic_ovr", LogisticRegression(multi_class="ovr", max_iter=1000), iris())
            add(
                "logistic_multinomial_binary",
                make_pipeline(StandardScaler(), LogisticRegression(multi_class="multinomial")),
                cancer(),
            )

    # SGD classifiers and LinearSVC.
    add("sgd_log_loss", make_pipeline(StandardScaler(), SGDClassifier(loss="log_loss", random_state=0)), iris())
    add(
        "sgd_modified_huber_binary",
        make_pipeline(StandardScaler(), SGDClassifier(loss="modified_huber", random_state=0)),
        cancer(),
    )
    add(
        "sgd_modified_huber_multiclass",
        make_pipeline(StandardScaler(), SGDClassifier(loss="modified_huber", random_state=0)),
        iris(),
    )
    add("sgd_hinge", make_pipeline(StandardScaler(), SGDClassifier(random_state=0)), iris_named())
    add("linear_svc_binary", make_pipeline(StandardScaler(), LinearSVC(random_state=0)), cancer())
    add("linear_svc_multiclass", make_pipeline(StandardScaler(), LinearSVC(random_state=0)), iris())
    add(
        "linear_svc_crammer_singer",
        make_pipeline(StandardScaler(), LinearSVC(multi_class="crammer_singer", random_state=0)),
        iris(),
    )

    # The rest of the linear classifiers (0.12).
    add("logistic_cv", make_pipeline(StandardScaler(), LogisticRegressionCV(cv=3, max_iter=1000)), iris())
    add("logistic_cv_binary", make_pipeline(StandardScaler(), LogisticRegressionCV(cv=3, Cs=4)), cancer())
    add("ridge_classifier", make_pipeline(StandardScaler(), RidgeClassifier()), iris_named())
    add("ridge_classifier_binary", make_pipeline(StandardScaler(), RidgeClassifier(alpha=3.0)), cancer())
    add("ridge_classifier_cv", make_pipeline(StandardScaler(), RidgeClassifierCV(alphas=(0.1, 1.0, 10.0))), iris())
    add("perceptron", make_pipeline(StandardScaler(), Perceptron(random_state=0)), iris())
    if hasattr(linear_model, "PassiveAggressiveClassifier"):  # removed in scikit-learn 1.10
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            add("passive_aggressive_classifier",
                make_pipeline(StandardScaler(), linear_model.PassiveAggressiveClassifier(random_state=0)), cancer())
    add("dummy_classifier", DummyClassifier(), iris_named())
    add("dummy_classifier_prior", DummyClassifier(strategy="prior"), with_missing())
    add("dummy_classifier_constant", DummyClassifier(strategy="constant", constant="virginica"), iris_named())

    # Decision trees, random forests and extra trees.
    add("decision_tree_classifier", DecisionTreeClassifier(max_depth=5, random_state=0), iris(), extra=with_nan)
    add("decision_tree_regressor", DecisionTreeRegressor(max_depth=6, random_state=0), diabetes(), extra=with_nan)
    add("decision_tree_missing", DecisionTreeClassifier(max_depth=6, random_state=0), with_missing())
    add(
        "random_forest_classifier",
        RandomForestClassifier(n_estimators=10, max_depth=6, random_state=0),
        cancer(),
        extra=with_nan,
    )
    add(
        "random_forest_string_labels",
        RandomForestClassifier(n_estimators=5, max_depth=4, random_state=0),
        iris_named(),
    )
    add(
        "random_forest_regressor",
        RandomForestRegressor(n_estimators=10, max_depth=6, random_state=0),
        diabetes(),
        extra=with_nan,
    )
    add(
        "random_forest_missing",
        RandomForestRegressor(n_estimators=5, max_depth=5, random_state=0),
        diabetes_missing(),
    )
    add("extra_trees_classifier", ExtraTreesClassifier(n_estimators=10, max_depth=6, random_state=0), iris())
    add("extra_trees_regressor", ExtraTreesRegressor(n_estimators=10, max_depth=6, random_state=0), diabetes())

    # Gradient boosting.
    add("gradient_boosting_binary", GradientBoostingClassifier(n_estimators=20, random_state=0), cancer())
    add("gradient_boosting_multiclass", GradientBoostingClassifier(n_estimators=20, random_state=0), iris_named())
    add(
        "gradient_boosting_exponential",
        GradientBoostingClassifier(loss="exponential", n_estimators=20, random_state=0),
        cancer(),
    )
    add("gradient_boosting_regressor", GradientBoostingRegressor(n_estimators=30, random_state=0), diabetes())
    add(
        "gradient_boosting_huber_zero_init",
        GradientBoostingRegressor(loss="huber", init="zero", n_estimators=30, subsample=0.8, random_state=0),
        diabetes(),
    )

    # Histogram gradient boosting.
    add("hist_gradient_boosting_binary", HistGradientBoostingClassifier(max_iter=20, random_state=0), with_missing())
    add(
        "hist_gradient_boosting_multiclass",
        HistGradientBoostingClassifier(max_iter=20, random_state=0),
        iris_named(),
        extra=with_nan,
    )
    add("hist_gradient_boosting_regressor", HistGradientBoostingRegressor(max_iter=30, random_state=0), diabetes_missing())
    add(
        "hist_gradient_boosting_poisson",
        HistGradientBoostingRegressor(loss="poisson", max_iter=30, random_state=0),
        diabetes(),
        extra=with_nan,
    )

    # IsolationForest.
    add("isolation_forest", IsolationForest(n_estimators=20, random_state=0), cancer(), extra=with_nan)
    add(
        "isolation_forest_subsampled",
        IsolationForest(n_estimators=20, max_features=0.5, contamination=0.1, random_state=0),
        diabetes(),
    )

    # Encoders.
    def categories(X):
        return X[["plan", "region", "tier"]]

    def unseen_categories(X):
        return categories(unseen(X))

    add(
        "one_hot_encoder",
        OneHotEncoder(handle_unknown="ignore"),
        (categories(churn()[0]), None),
        extra=unseen_categories,
    )
    add(
        "one_hot_encoder_drop_first",
        OneHotEncoder(drop="first", handle_unknown="ignore"),
        (categories(churn()[0]), None),
        extra=unseen_categories,
    )
    add("one_hot_encoder_drop_if_binary", OneHotEncoder(drop="if_binary"), (churn()[0][["device", "tier"]], None))
    add(
        "one_hot_encoder_infrequent",
        OneHotEncoder(min_frequency=30, handle_unknown="infrequent_if_exist"),
        (categories(churn()[0]), None),
        extra=unseen_categories,
    )
    add("one_hot_encoder_strict", OneHotEncoder(), (categories(churn()[0]), None))
    add(
        "ordinal_encoder",
        OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1, encoded_missing_value=-2),
        (categories(churn()[0]), None),
        extra=unseen_categories,
    )
    add(
        "ordinal_encoder_infrequent",
        OrdinalEncoder(max_categories=3, handle_unknown="use_encoded_value", unknown_value=np.nan),
        (categories(churn()[0]), None),
        extra=unseen_categories,
    )
    add(
        "simple_imputer_strings",
        SimpleImputer(strategy="most_frequent"),
        (churn()[0][["plan", "region"]], None),
        extra=lambda X: unseen(churn()[0])[["plan", "region"]],
    )

    # ColumnTransformer pipelines.
    def churn_columns(scaler=None):
        return make_column_transformer(
            (
                make_pipeline(SimpleImputer(strategy="constant", fill_value="none"), OneHotEncoder(handle_unknown="ignore")),
                ["plan", "region", "device"],
            ),
            (OneHotEncoder(), ["tier"]),
            (make_pipeline(SimpleImputer(strategy="median"), scaler or StandardScaler()), ["age", "spend", "visits"]),
        )

    add("column_transformer_logistic", make_pipeline(churn_columns(), LogisticRegression(max_iter=1000)), churn(),
        extra=unseen)
    add(
        "column_transformer_multiclass",
        make_pipeline(churn_columns(MinMaxScaler()), LogisticRegression(max_iter=1000)),
        churn_three(),
        extra=unseen,
    )
    add(
        "column_transformer_ridge",
        make_pipeline(churn_columns(RobustScaler()), Ridge()),
        churn_regression(),
        extra=unseen,
    )
    add(
        "column_transformer_ordinal_forest",
        make_pipeline(
            ColumnTransformer(
                [("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), ["plan", "region", "device"])],
                remainder="passthrough",
            ),
            RandomForestClassifier(n_estimators=10, max_depth=6, random_state=0),
        ),
        churn(),
        extra=unseen,
    )
    add(
        "column_transformer_transform",
        ColumnTransformer(
            [
                ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["region"]),
                ("keep", "passthrough", ["age", "visits"]),
            ],
            remainder="drop",
        ),
        (churn()[0], None),
        extra=unseen,
    )
    # A numeric missing_values never matches a string column's values (the
    # runtime holds them as ids: 0, 1, ... and -1 for unseen strings).
    for mv in (-1, 1):
        add(
            f"imputer_numeric_missing_strings_{'m' if mv < 0 else ''}{abs(mv)}",
            make_pipeline(
                make_column_transformer(
                    (make_pipeline(SimpleImputer(missing_values=mv, strategy="most_frequent"),
                                   OneHotEncoder(handle_unknown="ignore")),
                     ["device", "tier"])
                ),
                LogisticRegression(max_iter=1000),
            ),
            churn(),
            extra=lambda X: X.iloc[:6].assign(device=["tablet", "ios", "watch", "web", "android", "tv"]),
        )
    add(
        "column_transformer_bernoulli_nb",
        make_pipeline(
            make_column_transformer(
                (make_pipeline(SimpleImputer(strategy="most_frequent"), OneHotEncoder(handle_unknown="ignore")),
                 ["plan", "region", "device", "tier"])
            ),
            BernoulliNB(),
        ),
        churn(),
        extra=unseen,
    )

    add(
        "column_transformer_numpy_drop",
        make_pipeline(
            ColumnTransformer([("scale", StandardScaler(), [0, 3]), ("keep", "passthrough", [4])]),
            Ridge(),
        ),
        numpy_regression(),
    )

    # Native categorical splits.
    add(
        "hist_gradient_boosting_categorical",
        HistGradientBoostingClassifier(max_iter=20, categorical_features="from_dtype", random_state=0),
        churn_categorical(),
        extra=lambda X: unseen(X).astype({"plan": object, "region": object}),
    )
    add(
        "hist_gradient_boosting_categorical_codes",
        HistGradientBoostingRegressor(max_iter=20, categorical_features=[3], random_state=0),
        (churn_regression()[0][["age", "spend", "visits", "tier"]].to_numpy(), churn_regression()[1].to_numpy()),
        extra=lambda X: np.array([[30.0, 10.0, 2.0, 4.0], [50.0, np.nan, 1.0, np.nan], [40.0, 5.0, 3.0, 9.0]]),
    )
    if has_param(DecisionTreeClassifier, "categorical_features"):
        add(
            "decision_tree_categorical",
            DecisionTreeClassifier(max_depth=6, categorical_features="from_dtype", random_state=0),
            churn_categorical(),
            extra=lambda X: unseen(X).astype({"plan": object, "region": object}),
        )
        add(
            "random_forest_categorical",
            RandomForestRegressor(n_estimators=5, max_depth=5, categorical_features=["plan", "region", "device"], random_state=0),
            (churn_categorical()[0], churn_regression()[1]),
        )

    # Naive Bayes.
    add("gaussian_nb", GaussianNB(), iris())
    add("gaussian_nb_binary", GaussianNB(var_smoothing=1e-6), cancer())
    add("multinomial_nb", MultinomialNB(alpha=0.5), counts())
    add("bernoulli_nb", BernoulliNB(binarize=1.5), counts())
    add("complement_nb", ComplementNB(), counts())

    # Binarizer and Normalizer. Zero rows show the zero-norm rule.
    zeros = lambda X: X.iloc[:3] * 0
    add("binarizer", Binarizer(threshold=0.01), diabetes(), extra=zeros)
    add("binarizer_bernoulli_nb", make_pipeline(Binarizer(threshold=1.0), BernoulliNB()), counts())
    add("normalizer_l2", Normalizer(), cancer(), extra=zeros)
    add("normalizer_l1", Normalizer(norm="l1"), diabetes(), extra=zeros)
    add("normalizer_max", Normalizer(norm="max"), diabetes(), extra=zeros)
    add("normalizer_logistic", make_pipeline(Normalizer(), LogisticRegression(max_iter=1000)), iris())

    # KBinsDiscretizer. Extra rows fall outside the fitted range.
    beyond = lambda X: X.iloc[:4] * 5
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # quantile_method's default changed in 1.7
        add("kbins_ordinal_quantile", KBinsDiscretizer(n_bins=5, encode="ordinal", strategy="quantile"), diabetes(), extra=beyond)
        add("kbins_onehot_dense_uniform", KBinsDiscretizer(n_bins=4, encode="onehot-dense", strategy="uniform"), iris(), extra=beyond)
        add(
            "kbins_onehot_kmeans_logistic",
            make_pipeline(KBinsDiscretizer(n_bins=6, strategy="kmeans", random_state=0), LogisticRegression(max_iter=1000)),
            cancer(),
        )
        add(
            "kbins_float32",
            KBinsDiscretizer(n_bins=7, encode="ordinal", strategy="uniform", dtype=np.float32),
            diabetes(),
            extra=beyond,
        )

    # PolynomialFeatures.
    add("polynomial_degree_2", PolynomialFeatures(degree=2), diabetes())
    add(
        "polynomial_interactions_logistic",
        make_pipeline(PolynomialFeatures(degree=3, interaction_only=True, include_bias=False), StandardScaler(), LogisticRegression(max_iter=2000)),
        iris(),
    )
    add("polynomial_min_degree", PolynomialFeatures(degree=(2, 3)), iris())
    add("polynomial_min_degree_no_bias", make_pipeline(PolynomialFeatures(degree=(2, 3), include_bias=False), Ridge()), diabetes())

    # PowerTransformer (within the parity tolerance: libm differs).
    add("power_yeo_johnson", PowerTransformer(), with_missing())
    add("power_yeo_johnson_raw", PowerTransformer(standardize=False), diabetes(), extra=lambda X: X.iloc[:4] * -20)
    add("power_box_cox_logistic", make_pipeline(PowerTransformer(method="box-cox"), LogisticRegression(max_iter=1000)), iris())
    # On their own, for inverse_transform (scipy's inv_boxcox).
    add("power_box_cox", PowerTransformer(method="box-cox"), iris())
    add("power_box_cox_raw", PowerTransformer(method="box-cox", standardize=False), iris())

    # TargetEncoder: binary, multiclass and continuous targets.
    cats = ["plan", "region", "device"]
    add(
        "target_encoder_binary",
        make_pipeline(
            ColumnTransformer([("te", TargetEncoder(random_state=0), cats), ("num", SimpleImputer(), ["age", "spend", "visits"])]),
            LogisticRegression(max_iter=1000),
        ),
        churn(),
        extra=unseen,
    )
    add(
        "target_encoder_multiclass",
        make_pipeline(
            ColumnTransformer([("te", TargetEncoder(random_state=0), cats), ("num", make_pipeline(SimpleImputer(), StandardScaler()), ["age", "spend"])]),
            LogisticRegression(max_iter=1000),
        ),
        churn_three(),
        extra=unseen,
    )
    add(
        "target_encoder_continuous",
        make_pipeline(
            ColumnTransformer([("te", TargetEncoder(target_type="continuous", random_state=0), cats + ["tier"])]),
            Ridge(),
        ),
        churn_regression(),
        extra=unseen,
    )

    # Projections (within the parity tolerance: BLAS sums in its own order).
    add("pca", PCA(n_components=4), diabetes())
    add("pca_whiten_raw_scale", PCA(n_components=3, whiten=True), cancer())
    add("pca_logistic", make_pipeline(StandardScaler(), PCA(n_components=5), LogisticRegression(max_iter=1000)), cancer())
    add("pca_full_svd_ridge", make_pipeline(PCA(n_components=0.95, svd_solver="full"), Ridge()), diabetes())
    add("incremental_pca", IncrementalPCA(n_components=2, batch_size=50), iris())
    add("truncated_svd", TruncatedSVD(n_components=3, random_state=0), diabetes())
    add(
        "truncated_svd_in_column_transformer",
        make_pipeline(
            ColumnTransformer([("svd", TruncatedSVD(n_components=2, random_state=0), [0, 1, 2, 3, 4]), ("keep", "passthrough", [5, 6])]),
            Ridge(),
        ),
        diabetes(),
    )

    # v0.17's linear projections (within the tolerance, as PCA).
    add("fast_ica", FastICA(n_components=4, random_state=0), diabetes())
    add("fast_ica_unwhitened", FastICA(n_components=3, whiten=False, random_state=0, max_iter=400), diabetes())
    add("fast_ica_logistic", make_pipeline(StandardScaler(), FastICA(n_components=5, random_state=0),
                                           LogisticRegression(max_iter=1000)), cancer())
    add("factor_analysis", FactorAnalysis(n_components=3, random_state=0), diabetes())
    add("factor_analysis_varimax_ridge", make_pipeline(FactorAnalysis(n_components=4, rotation="varimax",
                                                                      random_state=0), Ridge()), diabetes())
    add("gaussian_random_projection", GaussianRandomProjection(n_components=5, random_state=0), diabetes())
    add("sparse_random_projection", SparseRandomProjection(n_components=6, density=0.5, random_state=0),
        cancer())
    add("sparse_random_projection_logistic",
        make_pipeline(StandardScaler(), SparseRandomProjection(n_components=8, random_state=0),
                      LogisticRegression(max_iter=1000)), cancer())
    add("nca_logistic", make_pipeline(StandardScaler(), NeighborhoodComponentsAnalysis(n_components=2, random_state=0),
                                      LogisticRegression(max_iter=1000)), iris())
    add("nca", NeighborhoodComponentsAnalysis(random_state=0, max_iter=30), iris())
    add("pls_svd", PLSSVD(n_components=2), two_targets())
    add("pls_regression", PLSRegression(n_components=3), diabetes())
    add("pls_regression_unscaled", PLSRegression(n_components=2, scale=False), diabetes())
    add("pls_regression_two_targets", PLSRegression(n_components=4), two_targets())
    add("pls_canonical", PLSCanonical(n_components=2), two_targets())
    add("cca", CCA(n_components=1), diabetes())
    add("lda", LinearDiscriminantAnalysis(), iris())
    add("lda_binary", LinearDiscriminantAnalysis(), cancer())
    add("lda_eigen_shrinkage", LinearDiscriminantAnalysis(solver="eigen", shrinkage="auto"), iris())
    add("lda_lsqr", LinearDiscriminantAnalysis(solver="lsqr", shrinkage=0.2), cancer())
    add("lda_then_logistic", make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(n_components=1),
                                           LogisticRegression(max_iter=1000)), iris())
    add("lda_in_column_transformer",
        make_pipeline(ColumnTransformer([("lda", LinearDiscriminantAnalysis(n_components=2), [0, 1, 2, 3])]),
                      LogisticRegression(max_iter=1000)), iris())

    # v0.17's kernel maps and approximations, BernoulliRBM, FeatureAgglomeration.
    add("kernel_pca_rbf", KernelPCA(n_components=3, kernel="rbf", gamma=0.5), iris())
    add("kernel_pca_poly_inverse", KernelPCA(n_components=3, kernel="poly", degree=2, fit_inverse_transform=True),
        iris())
    add("kernel_pca_cosine", KernelPCA(n_components=2, kernel="cosine"), iris())
    add("kernel_pca_sigmoid", KernelPCA(n_components=2, kernel="sigmoid", gamma=0.01), iris())
    add("kernel_pca_linear", KernelPCA(n_components=4, kernel="linear"), diabetes())
    add("kernel_pca_logistic", make_pipeline(StandardScaler(), KernelPCA(n_components=5, kernel="rbf"),
                                             LogisticRegression(max_iter=1000)), cancer())
    add("nystroem", Nystroem(n_components=30, random_state=0), iris())
    add("nystroem_poly_ridge", make_pipeline(StandardScaler(), Nystroem(kernel="poly", degree=2, n_components=25,
                                                                        random_state=0), Ridge()), diabetes())
    add("nystroem_laplacian_logistic",
        make_pipeline(StandardScaler(), Nystroem(kernel="laplacian", n_components=40, random_state=0),
                      LogisticRegression(max_iter=1000)), cancer())
    # A nearly singular kernel matrix: the normalization magnifies the
    # kernels' rounding, and the classifier after it sees that.
    add("nystroem_singular_sgd", make_pipeline(StandardScaler(), Nystroem(gamma=0.01, random_state=0),
                                               SGDClassifier(random_state=0)), iris())
    add("rbf_sampler_logistic", make_pipeline(StandardScaler(), RBFSampler(n_components=50, random_state=0),
                                              LogisticRegression(max_iter=1000)), cancer())
    add("skewed_chi2_sampler", SkewedChi2Sampler(n_components=15, skewedness=1.0, random_state=0), iris())
    add("additive_chi2_sampler", AdditiveChi2Sampler(sample_steps=2), iris(),
        extra=lambda X: X.iloc[:3] * 0)
    add("polynomial_count_sketch", PolynomialCountSketch(n_components=50, degree=2, random_state=0), iris())
    add("polynomial_count_sketch_coef0_ridge",
        make_pipeline(StandardScaler(), PolynomialCountSketch(n_components=64, degree=3, coef0=1, gamma=0.5,
                                                              random_state=0), Ridge()), diabetes())
    add("bernoulli_rbm_logistic", make_pipeline(MinMaxScaler(), BernoulliRBM(n_components=10, random_state=0),
                                                LogisticRegression(max_iter=1000)), cancer())
    add("feature_agglomeration", FeatureAgglomeration(n_clusters=4), diabetes())
    add("feature_agglomeration_median", FeatureAgglomeration(n_clusters=6, pooling_func=np.median), cancer())
    add("feature_agglomeration_max_ridge", make_pipeline(FeatureAgglomeration(n_clusters=3, pooling_func=np.max),
                                                         Ridge()), diabetes())

    # v0.18's solver-based transforms, scored row by row (scikit-learn's NMF
    # for one row at a time).
    def nudged(X):
        # Rows near the training points but on none.
        return X.iloc[::4] * 1.02 + X.std() * 0.05

    # Only these: a training row is its own neighbour, at a distance
    # scikit-learn's BLAS leaves a little above 0, which the checks that
    # don't skip unsettled rows would see.
    nudged.replaces_sample = True

    add("knn_transformer_distance", KNeighborsTransformer(n_neighbors=5), iris(), extra=nudged)
    add("knn_transformer_connectivity_manhattan",
        KNeighborsTransformer(n_neighbors=4, mode="connectivity", metric="manhattan"), diabetes(), extra=nudged)
    add("radius_transformer", RadiusNeighborsTransformer(radius=0.8), iris(), extra=nudged)
    add("radius_transformer_connectivity", make_pipeline(StandardScaler(), RadiusNeighborsTransformer(
        radius=1.0, mode="connectivity")), iris(), extra=nudged)
    add("isomap", Isomap(n_components=2), iris(), extra=nudged)
    add("isomap_radius", Isomap(n_neighbors=None, radius=1.2, n_components=2), iris(), extra=nudged)
    add("isomap_logistic", make_pipeline(StandardScaler(), Isomap(n_components=3, n_neighbors=10),
                                         LogisticRegression(max_iter=1000)), iris(), extra=nudged)
    add("lle", LocallyLinearEmbedding(n_components=2, n_neighbors=8, random_state=0), iris(), extra=nudged)
    add("lle_modified_ridge", make_pipeline(StandardScaler(), LocallyLinearEmbedding(
        n_components=3, n_neighbors=12, method="modified", random_state=0), Ridge()), diabetes(), extra=nudged)
    add("sparse_pca", SparsePCA(n_components=3, random_state=0), diabetes())
    add("mini_batch_sparse_pca", MiniBatchSparsePCA(n_components=4, random_state=0, max_iter=20), diabetes())
    add("nmf_cd", NMF(n_components=3, random_state=0, max_iter=500), iris())
    add("nmf_cd_shuffle_regularized", NMF(n_components=4, random_state=0, shuffle=True, alpha_W=0.01, l1_ratio=0.5),
        iris())
    add("nmf_mu", NMF(n_components=3, solver="mu", random_state=0, max_iter=400), iris())
    add("nmf_kullback_leibler", NMF(n_components=3, solver="mu", beta_loss="kullback-leibler", random_state=0,
                                    max_iter=400), iris())
    add("nmf_itakura_saito", NMF(n_components=2, solver="mu", beta_loss="itakura-saito", init="nndsvda",
                                 random_state=0, max_iter=300), (iris()[0] + 0.1, iris()[1]))
    add("nmf_beta_1_5", NMF(n_components=3, solver="mu", beta_loss=1.5, init="nndsvda", random_state=0,
                            max_iter=300), iris())
    add("mini_batch_nmf", MiniBatchNMF(n_components=3, random_state=0), iris())
    add("mini_batch_nmf_kl_logistic", make_pipeline(MinMaxScaler(), MiniBatchNMF(
        n_components=4, beta_loss="kullback-leibler", random_state=0), LogisticRegression(max_iter=1000)), cancer())
    add("nmf_counts_logistic", make_pipeline(CountVectorizer(), NMF(n_components=4, random_state=0, max_iter=500),
                                             LogisticRegression(max_iter=1000)), messages(), extra=unseen_text)

    def scaled_diabetes():
        X, y = diabetes()
        return X * 20, y

    atoms = DictionaryLearning(n_components=8, random_state=0, max_iter=20).fit(scaled_diabetes()[0]).components_
    add("sparse_coder_omp", SparseCoder(dictionary=atoms, transform_algorithm="omp", transform_n_nonzero_coefs=3),
        scaled_diabetes())
    add("sparse_coder_threshold", SparseCoder(dictionary=atoms, transform_algorithm="threshold",
                                              transform_alpha=0.5), scaled_diabetes())
    add("sparse_coder_threshold_positive_split", SparseCoder(
        dictionary=atoms, transform_algorithm="threshold", transform_alpha=0.5, positive_code=True,
        split_sign=True), scaled_diabetes())
    add("sparse_coder_lars", SparseCoder(dictionary=atoms, transform_algorithm="lars", transform_n_nonzero_coefs=4),
        scaled_diabetes())
    add("sparse_coder_lasso_lars", SparseCoder(dictionary=atoms, transform_algorithm="lasso_lars",
                                               transform_alpha=0.3), scaled_diabetes())
    add("sparse_coder_lasso_lars_positive", SparseCoder(dictionary=atoms, transform_algorithm="lasso_lars",
                                                        transform_alpha=0.1, positive_code=True), scaled_diabetes())
    add("dictionary_learning", DictionaryLearning(n_components=6, random_state=0, max_iter=30), scaled_diabetes())
    add("dictionary_learning_lasso_lars_ridge", make_pipeline(DictionaryLearning(
        n_components=10, transform_algorithm="lasso_lars", transform_alpha=0.05, random_state=0, max_iter=30),
        Ridge()), scaled_diabetes())
    add("mini_batch_dictionary_learning_lars", MiniBatchDictionaryLearning(
        n_components=12, transform_algorithm="lars", random_state=0, max_iter=5), cancer())
    add("lda_topics", LatentDirichletAllocation(n_components=5, random_state=0), sparse_counts())
    add("lda_topics_messages", make_pipeline(CountVectorizer(), LatentDirichletAllocation(
        n_components=3, random_state=0, learning_method="online"), LogisticRegression(max_iter=1000)), messages(),
        extra=unseen_text)

    # v0.19's probabilistic models.
    for cov in ("full", "tied", "diag", "spherical"):
        add(f"gaussian_mixture_{cov}", GaussianMixture(n_components=3, covariance_type=cov, random_state=0), iris())
        add(f"bayesian_gaussian_mixture_{cov}", BayesianGaussianMixture(
            n_components=4, covariance_type=cov, random_state=0, max_iter=300), iris())
    add("gaussian_mixture_scaled", make_pipeline(StandardScaler(), GaussianMixture(
        n_components=4, random_state=0)), diabetes(), extra=lambda X: X.iloc[:4] * 3)
    add("bayesian_gaussian_mixture_dirichlet_distribution", BayesianGaussianMixture(
        n_components=5, weight_concentration_prior_type="dirichlet_distribution", random_state=0), diabetes())
    add("quadratic_discriminant_analysis", QuadraticDiscriminantAnalysis(), iris())
    add("quadratic_discriminant_analysis_binary", QuadraticDiscriminantAnalysis(reg_param=0.1), cancer())
    add("quadratic_discriminant_analysis_scaled", make_pipeline(StandardScaler(), QuadraticDiscriminantAnalysis(
        reg_param=0.01, priors=[0.5, 0.3, 0.2])), iris_named())
    add("elliptic_envelope", EllipticEnvelope(random_state=0), iris(), extra=lambda X: X.iloc[:4] * 1.5)
    add("elliptic_envelope_scaled", make_pipeline(StandardScaler(), EllipticEnvelope(
        contamination=0.05, support_fraction=0.9, random_state=0)), diabetes())
    for kernel in ("linear", "poly", "rbf", "sigmoid", "cosine", "laplacian"):
        add(f"kernel_ridge_{kernel}", make_pipeline(StandardScaler(), KernelRidge(
            alpha=1.0, kernel=kernel, gamma=0.1 if kernel in ("rbf", "sigmoid", "laplacian") else None)), diabetes())
    add("kernel_ridge_two_targets", KernelRidge(kernel="rbf", gamma=2.0, alpha=0.1), two_targets())
    for kernel in ("gaussian", "tophat", "epanechnikov", "exponential", "linear", "cosine"):
        add(f"kernel_density_{kernel}", KernelDensity(kernel=kernel, bandwidth=0.8), iris(), extra=nudged)
    add("kernel_density_scott_manhattan", KernelDensity(bandwidth="scott", metric="manhattan"), iris())
    add("kernel_density_minkowski", make_pipeline(StandardScaler(), KernelDensity(
        bandwidth=0.5, metric="minkowski", metric_params={"p": 3})), diabetes())
    # Rows far from the data, where scikit-learn's tree loses precision:
    # selfTest() leaves them out and compares the rest.
    add("kernel_density_far_rows", KernelDensity(bandwidth=0.3), iris(), extra=lambda X: X.iloc[:6] * 3)
    add("kernel_density_ball_tree_far_rows", KernelDensity(bandwidth=0.3, algorithm="ball_tree"), iris(),
        extra=lambda X: X.iloc[:6] * 3)
    # Whole-number samples: scored as the doubles the app passes.
    add("gaussian_mixture_whole_numbers", GaussianMixture(n_components=2, random_state=0), whole_numbers())
    add("additive_chi2_sampler_whole_numbers", AdditiveChi2Sampler(), whole_numbers())

    def partly_labelled_iris():
        X, y = iris()
        y = y.copy()
        y[np.random.RandomState(0).rand(len(y)) < 0.6] = -1  # unlabelled
        return X, y

    add("label_propagation", LabelPropagation(), partly_labelled_iris())
    add("label_propagation_knn", LabelPropagation(kernel="knn", n_neighbors=5), partly_labelled_iris(), extra=nudged)
    add("label_spreading", make_pipeline(StandardScaler(), LabelSpreading(gamma=0.5)), partly_labelled_iris())
    add("label_spreading_knn", LabelSpreading(kernel="knn", n_neighbors=6, alpha=0.3), partly_labelled_iris(),
        extra=nudged)

    # v0.19's Gaussian processes, predict(return_std=True) and
    # return_cov=True, and the covariance estimators (mahalanobis).
    def bmi_only(data):
        return data[0][["bmi"]], data[1]

    def few(data, step=5):
        X, y = data
        return X.iloc[::step], (y[::step] if isinstance(y, np.ndarray) else y.iloc[::step])

    add("gaussian_process_regressor", GaussianProcessRegressor(
        ConstantKernel() * RBF() + WhiteKernel(), normalize_y=True, random_state=0), few(diabetes()))
    add("gaussian_process_regressor_default", make_pipeline(StandardScaler(), GaussianProcessRegressor(
        alpha=0.5)), few(diabetes(), 9), extra=lambda X: X.iloc[:4] * 2)
    for nu in (0.5, 1.5, 2.5, np.inf):
        name = "inf" if np.isinf(nu) else str(nu).replace(".", "")
        add(f"gaussian_process_matern_{name}", make_pipeline(StandardScaler(), GaussianProcessRegressor(
            ConstantKernel() * Matern(length_scale=np.ones(10), nu=nu) + WhiteKernel(), normalize_y=True,
            random_state=0)), few(diabetes(), 7))
    add("gaussian_process_rational_quadratic", make_pipeline(StandardScaler(), GaussianProcessRegressor(
        RationalQuadratic() + WhiteKernel(), normalize_y=True, random_state=0)), few(diabetes(), 7))
    add("gaussian_process_periodic_dot", make_pipeline(StandardScaler(), GaussianProcessRegressor(
        ExpSineSquared(length_scale=2.0, periodicity=3.0) + ConstantKernel(0.1) * DotProduct() ** 2
        + WhiteKernel(0.5), alpha=0.1, normalize_y=True, optimizer=None)),
        bmi_only(few(diabetes(), 7)))  # periodic in one dimension: positive definite only there
    add("gaussian_process_two_targets", make_pipeline(StandardScaler(), GaussianProcessRegressor(
        RBF() + WhiteKernel(), normalize_y=True, random_state=0)), few(two_targets(), 7))
    add("gaussian_process_classifier", make_pipeline(StandardScaler(), GaussianProcessClassifier(
        1.0 * RBF(), random_state=0)), few(cancer(), 6), packed=True)
    add("gaussian_process_classifier_iris", make_pipeline(StandardScaler(), GaussianProcessClassifier(
        1.0 * RBF(), random_state=0)), few(iris_named(), 2), packed=True)
    add("gaussian_process_classifier_matern", make_pipeline(StandardScaler(), GaussianProcessClassifier(
        Matern(nu=2.5), random_state=0)), few(iris(), 5))
    # Inside a wrapper: the exporter cleans its L_ there too.
    add("gaussian_process_classifier_one_vs_rest", OneVsRestClassifier(GaussianProcessClassifier(
        1.0 * RBF(), random_state=0)), few(iris(), 2))
    add("empirical_covariance", EmpiricalCovariance(), iris(), extra=nudged)
    add("shrunk_covariance", ShrunkCovariance(shrinkage=0.2), diabetes())
    add("ledoit_wolf", make_pipeline(StandardScaler(), LedoitWolf()), diabetes())
    add("oas", OAS(assume_centered=True), iris())
    add("min_cov_det", MinCovDet(random_state=0), iris(), extra=lambda X: X.iloc[:4] * 1.5)
    add("graphical_lasso", make_pipeline(StandardScaler(), GraphicalLasso(alpha=0.2)), diabetes())
    add("graphical_lasso_cv", GraphicalLassoCV(cv=3), iris())

    # Ensembles: members are whole pipelines.
    def scaled_logistic():
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))

    add(
        "voting_soft",
        VotingClassifier(
            [("lr", scaled_logistic()), ("rf", RandomForestClassifier(n_estimators=10, max_depth=4, random_state=0)),
             ("nb", GaussianNB())],
            voting="soft",
        ),
        iris(),
    )
    add(
        "voting_hard_weights",
        VotingClassifier(
            [("lr", scaled_logistic()), ("tree", DecisionTreeClassifier(max_depth=3, random_state=0)),
             ("nb", GaussianNB())],
            voting="hard",
            weights=[2, 1, 1],
        ),
        cancer(),
    )
    add(
        "voting_soft_weights_drop",
        VotingClassifier(
            [("lr", scaled_logistic()), ("off", "drop"),
             ("gb", GradientBoostingClassifier(n_estimators=20, max_depth=2, random_state=0))],
            voting="soft",
            weights=[0.3, 5.0, 0.7],
        ),
        iris(),
    )
    add(
        "voting_strings",
        VotingClassifier(
            [("lr", make_pipeline(churn_columns(), LogisticRegression(max_iter=1000))),
             ("rf", make_pipeline(churn_columns(), RandomForestClassifier(n_estimators=10, max_depth=5, random_state=0)))],
            voting="soft",
        ),
        churn(),
        extra=unseen,
    )
    add(
        "voting_regressor",
        VotingRegressor(
            [("ridge", make_pipeline(StandardScaler(), Ridge(alpha=1.0))),
             ("rf", RandomForestRegressor(n_estimators=10, max_depth=4, random_state=0)),
             ("gb", GradientBoostingRegressor(n_estimators=20, max_depth=2, random_state=0))],
            weights=[1, 2, 0.5],
        ),
        diabetes(),
    )
    add(
        "stacking_classifier",
        StackingClassifier(
            [("rf", RandomForestClassifier(n_estimators=10, max_depth=4, random_state=0)),
             ("svc", make_pipeline(StandardScaler(), LinearSVC(random_state=0)))],
            final_estimator=LogisticRegression(max_iter=1000),
        ),
        iris(),
    )
    add(
        "stacking_binary_passthrough",
        StackingClassifier(
            [("nb", GaussianNB()), ("tree", DecisionTreeClassifier(max_depth=3, random_state=0))],
            final_estimator=scaled_logistic(),
            passthrough=True,
        ),
        cancer(),
    )
    add(
        "stacking_predict_method",
        StackingClassifier(
            [("tree", DecisionTreeClassifier(max_depth=2, random_state=0)), ("nb", GaussianNB())],
            final_estimator=RandomForestClassifier(n_estimators=10, max_depth=3, random_state=0),
            stack_method="predict",
        ),
        iris(),
    )
    add(
        "stacking_regressor",
        StackingRegressor(
            [("ridge", make_pipeline(StandardScaler(), Ridge())),
             ("rf", RandomForestRegressor(n_estimators=10, max_depth=4, random_state=0))],
            final_estimator=Ridge(alpha=0.5),
        ),
        diabetes(),
    )
    add(
        "voting_of_stacking",
        VotingRegressor(
            [("stack", StackingRegressor([("lr", LinearRegression()), ("tree", DecisionTreeRegressor(max_depth=3, random_state=0))],
                                         final_estimator=LinearRegression())),
             ("ridge", Ridge())],
        ),
        diabetes(),
    )

    # One-vs-rest and calibration.
    add("ovr_logistic", OneVsRestClassifier(scaled_logistic()), iris())
    add("ovr_forest", OneVsRestClassifier(RandomForestClassifier(n_estimators=10, max_depth=3, random_state=0)), iris())
    add("ovr_binary_svc", OneVsRestClassifier(make_pipeline(StandardScaler(), LinearSVC(random_state=0))), cancer())
    add("ovo_logistic", OneVsOneClassifier(scaled_logistic()), iris())
    add("ovo_svc", OneVsOneClassifier(make_pipeline(StandardScaler(), LinearSVC(random_state=0))), iris())
    add("ovo_forest", OneVsOneClassifier(RandomForestClassifier(n_estimators=10, max_depth=3, random_state=0)), iris())
    add("ovo_binary", OneVsOneClassifier(scaled_logistic()), cancer())
    add("ovo_binary_nb", OneVsOneClassifier(GaussianNB()), cancer())
    add("calibrated_sigmoid_logistic", CalibratedClassifierCV(scaled_logistic(), method="sigmoid", cv=3), cancer())
    add("calibrated_isotonic_forest",
        CalibratedClassifierCV(RandomForestClassifier(n_estimators=10, max_depth=4, random_state=0), method="isotonic",
                               cv=3),
        iris())
    add("calibrated_sigmoid_svc_single",
        CalibratedClassifierCV(make_pipeline(StandardScaler(), LinearSVC(random_state=0)), method="sigmoid",
                               ensemble=False, cv=3),
        iris())
    add("calibrated_isotonic_nb", CalibratedClassifierCV(GaussianNB(), method="isotonic", cv=4), cancer())
    add("calibrated_strings",
        CalibratedClassifierCV(make_pipeline(churn_columns(), LogisticRegression(max_iter=1000)), cv=3),
        churn(), extra=unseen)
    try:
        from sklearn.frozen import FrozenEstimator

        Xc, yc = cancer()
        add("calibrated_frozen", CalibratedClassifierCV(FrozenEstimator(GaussianNB().fit(Xc, yc)), method="sigmoid"),
            cancer())
    except ImportError:  # scikit-learn < 1.6
        pass
    if "temperature" in str(inspect.signature(CalibratedClassifierCV).parameters["method"].default) or \
            "temperature" in (CalibratedClassifierCV.__doc__ or ""):  # scikit-learn 1.8
        add("calibrated_temperature_logistic", CalibratedClassifierCV(scaled_logistic(), method="temperature", cv=3),
            iris())
        add("calibrated_temperature_svc_binary",
            CalibratedClassifierCV(make_pipeline(StandardScaler(), LinearSVC(random_state=0)), method="temperature",
                                   cv=3), cancer())
        add("calibrated_temperature_forest",
            CalibratedClassifierCV(RandomForestClassifier(n_estimators=10, max_depth=4, random_state=0),
                                   method="temperature", cv=3), cancer())
        add("calibrated_temperature_nb_strings",
            CalibratedClassifierCV(GaussianNB(), method="temperature", cv=3, ensemble=False), iris_named())

    # What training code hands you (0.13): searches, frozen and self-trained
    # models are written as the model they wrap.
    add("grid_search", GridSearchCV(scaled_logistic(), {"logisticregression__C": [0.1, 1.0]}, cv=3), iris())
    add("randomized_search",
        RandomizedSearchCV(RandomForestRegressor(n_estimators=5, random_state=0), {"max_depth": [3, 5, 8]}, n_iter=2,
                           cv=3, random_state=0), diabetes())
    add("halving_search",
        HalvingRandomSearchCV(make_pipeline(StandardScaler(), SVC()), {"svc__C": [0.5, 1.0, 2.0, 4.0]}, cv=3,
                              random_state=0), cancer())
    add("search_in_pipeline",
        make_pipeline(StandardScaler(), GridSearchCV(Ridge(), {"alpha": [0.1, 1.0, 10.0]}, cv=3)), diabetes())
    add("self_training", SelfTrainingClassifier(make_pipeline(StandardScaler(), SVC(probability=True, random_state=0))),
        partly_labelled())
    try:
        from sklearn.frozen import FrozenEstimator

        Xc, _ = cancer()
        add("frozen_scaler", make_pipeline(FrozenEstimator(StandardScaler().fit(Xc)), LogisticRegression()), cancer())
    except ImportError:  # scikit-learn < 1.6
        pass

    # Threshold classifiers: the positive class's score against a threshold.
    if FixedThresholdClassifier is not None:
        add("fixed_threshold", FixedThresholdClassifier(scaled_logistic(), threshold=0.3), cancer())
        add("fixed_threshold_decision",
            FixedThresholdClassifier(make_pipeline(StandardScaler(), LinearSVC(random_state=0)), threshold=0.5,
                                     pos_label=0, response_method="decision_function"), cancer())
        add("fixed_threshold_strings",
            FixedThresholdClassifier(GaussianNB(), threshold=0.9, pos_label="malignant"), cancer_named())
        add("tuned_threshold", TunedThresholdClassifierCV(scaled_logistic(), cv=3, random_state=0), cancer())
        add("fixed_threshold_churn",
            FixedThresholdClassifier(make_pipeline(churn_columns(), LogisticRegression(max_iter=1000)), threshold=0.3),
            churn(), extra=unseen)
        add("tuned_threshold_churn",
            TunedThresholdClassifierCV(make_pipeline(churn_columns(), LogisticRegression(max_iter=1000)), cv=3),
            churn())
        add("tuned_threshold_f1_strings",
            TunedThresholdClassifierCV(GaussianNB(), scoring=make_scorer(f1_score, pos_label="malignant"), cv=3),
            cancer_named())

    # AdaBoost (SAMME; staged methods) and bagging (members on column subsets).
    add("adaboost_classifier", AdaBoostClassifier(n_estimators=30, random_state=0), iris())
    add("adaboost_binary", AdaBoostClassifier(n_estimators=60, learning_rate=0.5, random_state=0), cancer())
    add("adaboost_logistic_strings",
        make_pipeline(StandardScaler(), AdaBoostClassifier(LogisticRegression(max_iter=1000), n_estimators=8,
                                                           random_state=0)), iris_named())
    add("adaboost_regressor", AdaBoostRegressor(n_estimators=25, random_state=0), diabetes())
    add("adaboost_regressor_square",
        AdaBoostRegressor(DecisionTreeRegressor(max_depth=4), n_estimators=15, loss="square", random_state=0),
        diabetes())
    add("bagging_classifier", BaggingClassifier(n_estimators=12, max_features=0.6, random_state=0), iris(),
        extra=with_nan)
    add("bagging_svc_votes",
        BaggingClassifier(make_pipeline(StandardScaler(), SVC()), n_estimators=6, max_samples=0.3, random_state=0),
        cancer())
    # Members that can't take sample_weight (a pipeline, k-neighbours) are
    # fitted on their draw alone, so some miss a class.
    add("bagging_nb_missing_classes",
        BaggingClassifier(make_pipeline(StandardScaler(), GaussianNB()), n_estimators=8, max_samples=6,
                          bootstrap_features=True, random_state=0),
        iris_named())
    add("bagging_knn_missing_classes",
        BaggingClassifier(KNeighborsClassifier(n_neighbors=1), n_estimators=8, max_samples=6, random_state=0), iris())
    add("bagging_logistic_decision",
        BaggingClassifier(make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)), n_estimators=5,
                          max_features=0.5, random_state=0), cancer())
    add("bagging_regressor", BaggingRegressor(Ridge(), n_estimators=7, max_features=5, random_state=0), diabetes())
    add("bagging_regressor_trees",
        BaggingRegressor(n_estimators=6, bootstrap_features=True, random_state=0), diabetes(), extra=with_nan)

    # RandomTreesEmbedding: leaves one-hot encoded, alone (transform), dense
    # into a linear model, sparse into naive Bayes.
    add("random_trees_embedding", RandomTreesEmbedding(n_estimators=10, max_depth=3, random_state=0), iris())
    add("random_trees_embedding_scaled",
        make_pipeline(StandardScaler(), RandomTreesEmbedding(n_estimators=6, max_depth=5, random_state=2)), diabetes())
    add("random_trees_embedding_logistic",
        make_pipeline(RandomTreesEmbedding(n_estimators=20, sparse_output=False, random_state=0),
                      LogisticRegression(max_iter=2000)), cancer())
    add("random_trees_embedding_nb",
        make_pipeline(RandomTreesEmbedding(n_estimators=15, max_depth=4, random_state=1), BernoulliNB()), iris_named())

    # NearestCentroid: uniform priors (predict by the plain distance),
    # empirical ones (by the scores), the Manhattan metric (predict only).
    add("nearest_centroid", NearestCentroid(), iris())
    add("nearest_centroid_priors", NearestCentroid(priors="empirical"), cancer())
    add("nearest_centroid_manhattan_shrink", NearestCentroid(metric="manhattan", shrink_threshold=0.3), iris())
    add("nearest_centroid_scaled_strings",
        make_pipeline(StandardScaler(), NearestCentroid(shrink_threshold=0.2, priors=[0.3, 0.7])), cancer_named())

    # IsotonicRegression on one column. Extra rows fall outside the fitted
    # range (clipped, or NaN).
    X, y = diabetes()
    bmi = X[["bmi"]]
    outside = pd.DataFrame({"bmi": [-0.2, 0.3, float(bmi["bmi"].min()), float(bmi["bmi"].max())]})
    add("isotonic_regression", IsotonicRegression(), (bmi, y), extra=lambda X: outside)
    add("isotonic_nan_decreasing", IsotonicRegression(out_of_bounds="nan", increasing=False, y_min=60), (bmi, y),
        extra=lambda X: outside)
    add("isotonic_raise_auto", IsotonicRegression(out_of_bounds="raise", increasing="auto"), (X[["s5"]], y))

    # CategoricalNB on category codes, alone and after encoders.
    rng = np.random.default_rng(14)
    codes = pd.DataFrame(rng.integers(0, 5, size=(300, 4)), columns=["a", "b", "c", "d"])
    labels = np.where(codes["a"] + codes["b"] > 4, "high", np.where(codes["c"] == 4, "odd", "low"))
    add("categorical_nb", CategoricalNB(alpha=0.5), (codes, labels))
    add("categorical_nb_min_categories", CategoricalNB(min_categories=[5, 7, 5, 6], fit_prior=False),
        (codes.clip(upper=3), labels), extra=lambda X: codes.iloc[:6])
    add("categorical_nb_churn",
        make_pipeline(
            ColumnTransformer(
                [
                    ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"), OrdinalEncoder()),
                     ["plan", "region", "device"]),
                    ("num", make_pipeline(SimpleImputer(), KBinsDiscretizer(n_bins=4, encode="ordinal")),
                     ["age", "spend", "visits"]),
                ]
            ),
            CategoricalNB(),
        ),
        churn())

    # Single extremely randomized trees.
    add("extra_tree_classifier", ExtraTreeClassifier(max_depth=6, random_state=0), iris())
    add("extra_tree_regressor", ExtraTreeRegressor(max_depth=8, random_state=0), diabetes())

    # TransformedTargetRegressor: the regressor, then the target's inverse.
    add("target_log1p", TransformedTargetRegressor(make_pipeline(StandardScaler(), Ridge()), func=np.log1p,
                                                   inverse_func=np.expm1), diabetes())
    add("target_log_forest", TransformedTargetRegressor(RandomForestRegressor(n_estimators=10, max_depth=4, random_state=0),
                                                        func=np.log, inverse_func=np.exp), diabetes())
    add("target_standard_scaler", TransformedTargetRegressor(LinearRegression(), transformer=StandardScaler()), diabetes())
    add("target_standard_scaler_no_mean",
        TransformedTargetRegressor(LinearRegression(), transformer=StandardScaler(with_mean=False)), diabetes())
    add("target_minmax", TransformedTargetRegressor(GradientBoostingRegressor(n_estimators=20, max_depth=2, random_state=0),
                                                    transformer=MinMaxScaler()), diabetes())
    add("target_identity", TransformedTargetRegressor(Ridge()), diabetes())
    add("target_strings", TransformedTargetRegressor(make_pipeline(churn_columns(), Ridge()), transformer=RobustScaler()),
        churn_regression(), extra=unseen)

    # Multi-output regression: one value per target.
    add("multi_output_ridge", make_pipeline(StandardScaler(), Ridge()), two_targets())
    add("multi_output_forest", RandomForestRegressor(n_estimators=8, max_depth=4, random_state=0), two_targets())
    add("multi_output_tree", DecisionTreeRegressor(max_depth=5, random_state=0), two_targets())
    add("multi_output_regressor_gb",
        MultiOutputRegressor(GradientBoostingRegressor(n_estimators=20, max_depth=2, random_state=0)), two_targets())

    # Multi-output classification: a label per output, each with its own
    # classes; predict_proba each output's probabilities side by side.
    add("multi_output_classifier_logistic", MultiOutputClassifier(make_pipeline(StandardScaler(), LogisticRegression())),
        two_labels())
    add("multi_output_classifier_svc", MultiOutputClassifier(SVC()), two_labels())
    add("multi_output_classifier_churn",
        MultiOutputClassifier(make_pipeline(churn_columns(), LogisticRegression(max_iter=1000))), churn_two_labels(),
        extra=unseen)
    add("multi_output_classifier_tree", DecisionTreeClassifier(max_depth=4, random_state=0), two_labels())
    add("multi_output_classifier_tree_numbers", DecisionTreeClassifier(max_depth=4, random_state=0),
        two_labels(numbers=True))
    add("multi_output_classifier_forest", RandomForestClassifier(n_estimators=8, max_depth=4, random_state=0),
        two_labels())
    add("multi_output_classifier_extra_trees", ExtraTreesClassifier(n_estimators=8, random_state=0), two_labels())
    add("multi_output_classifier_knn", make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=7)),
        two_labels())
    add("multi_output_classifier_radius", RadiusNeighborsClassifier(radius=1.0, outlier_label="most_frequent"),
        two_labels())

    # Chains: each estimator also reads the earlier ones' values.
    add("classifier_chain_logistic", ClassifierChain(LogisticRegression(max_iter=1000), order="random", random_state=0),
        multilabel())
    add("classifier_chain_proba",
        ClassifierChain(make_pipeline(StandardScaler(), LogisticRegression()), chain_method="predict_proba"),
        multilabel())
    add("classifier_chain_log_proba", ClassifierChain(GaussianNB(), chain_method="predict_log_proba", order=[3, 1, 0, 2]),
        multilabel())
    # A single target column, as a column (scikit-learn's predict gives (n, 1)).
    def one_column():
        X, Y = multilabel()
        return X, Y[:, :1]
    add("multi_output_classifier_one", MultiOutputClassifier(LogisticRegression(max_iter=1000)), one_column())
    add("classifier_chain_one", ClassifierChain(GaussianNB()), one_column())
    # predict_log_proba as np.log(predict_proba) (LogisticRegression, SVC).
    add("classifier_chain_log_proba_logistic",
        ClassifierChain(LogisticRegression(max_iter=1000), chain_method="predict_log_proba"), multilabel())
    add("classifier_chain_log_proba_svc",
        ClassifierChain(SVC(probability=True, random_state=0), chain_method="predict_log_proba", order=[2, 0, 3, 1]),
        multilabel())
    add("classifier_chain_decision", ClassifierChain(LinearSVC(), chain_method="decision_function"), multilabel())
    add("classifier_chain_tree", ClassifierChain(DecisionTreeClassifier(max_depth=4, random_state=0)), multilabel())
    add("classifier_chain_scaled", make_pipeline(StandardScaler(), ClassifierChain(SVC(probability=True, random_state=0))),
        multilabel(n=120))
    # Multilabel: a 0/1 indicator per label.
    add("ovr_multilabel_logistic", OneVsRestClassifier(make_pipeline(StandardScaler(), LogisticRegression())),
        multilabel())
    add("ovr_multilabel_svc", OneVsRestClassifier(LinearSVC()), multilabel())
    add("ovr_multilabel_nb", OneVsRestClassifier(GaussianNB()), multilabel())
    add("ridge_multilabel", make_pipeline(StandardScaler(), RidgeClassifier()), multilabel())
    add("ridge_cv_multilabel_two", RidgeClassifierCV(), multilabel(labels=2))
    add("mlp_multilabel", make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(12,), max_iter=400,
                                                                        random_state=0)), multilabel())
    # Output codes: the class whose code is nearest the members' scores.
    add("output_code_logistic", OutputCodeClassifier(LogisticRegression(max_iter=1000), code_size=2, random_state=3),
        iris())
    add("output_code_proba", OutputCodeClassifier(GaussianNB(), code_size=3, random_state=1), grid_classes())
    add("output_code_strings",
        make_pipeline(churn_columns(), OutputCodeClassifier(LinearSVC(), code_size=4, random_state=9)), churn_three(),
        extra=unseen)
    # Target encoders: the model is fitted on encoded labels, and the file
    # names the original ones.
    add("label_encoder_logistic", make_pipeline(StandardScaler(), LogisticRegression()), iris_named(),
        target=LabelEncoder())
    add("label_binarizer_binary", make_pipeline(StandardScaler(), LogisticRegression()), cancer_named(),
        target=LabelBinarizer())
    add("label_binarizer_mlp", make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(8,), max_iter=500,
                                                                             random_state=0)), iris_named(),
        target=LabelBinarizer())
    add("multilabel_binarizer_ovr", OneVsRestClassifier(LogisticRegression(max_iter=1000)), tagged(),
        target=MultiLabelBinarizer())
    add("label_encoders_per_output", MultiOutputClassifier(DecisionTreeClassifier(max_depth=3, random_state=0)),
        two_labels(), target=[LabelEncoder(), LabelEncoder()])
    add("regressor_chain_ridge", RegressorChain(Ridge(), order=[1, 0]), two_targets())
    add("regressor_chain_forest", RegressorChain(RandomForestRegressor(n_estimators=8, max_depth=4, random_state=0)),
        two_targets())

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

    # Feature selectors: the columns they keep. A leading selector's dropped
    # columns are left out of the file.
    add("variance_threshold", VarianceThreshold(threshold=0.5), with_missing())
    # Without missing values, so scikit-learn's inverse_transform (which
    # refuses NaN) runs: the dropped columns come back as zeros there.
    add("variance_threshold_scaler", make_pipeline(VarianceThreshold(threshold=0.5), StandardScaler()), cancer())
    add("select_k_best_logistic", make_pipeline(SelectKBest(k=6), StandardScaler(), LogisticRegression()), cancer())
    add(
        "select_from_model",
        make_pipeline(
            StandardScaler(),
            SelectFromModel(LinearSVC(penalty="l1", dual=False, C=0.05, random_state=0)),
            LogisticRegression(),
        ),
        cancer(),
    )
    add(
        "select_from_model_allows_nan",
        make_pipeline(
            SelectFromModel(RandomForestClassifier(n_estimators=10, random_state=0), max_features=3, threshold=-np.inf),
            HistGradientBoostingClassifier(max_iter=10, random_state=0),
        ),
        with_missing(),
    )
    add("rfe", make_pipeline(StandardScaler(), RFE(LinearSVC(random_state=0), n_features_to_select=5), Ridge()), diabetes())
    add(
        "sequential_feature_selector",
        make_pipeline(SequentialFeatureSelector(LinearRegression(), n_features_to_select=3, cv=2), LinearRegression()),
        diabetes(),
    )
    add(
        "select_percentile_in_column_transformer",
        make_pipeline(
            ColumnTransformer(
                [
                    ("num", make_pipeline(StandardScaler(), SelectPercentile(percentile=50)), [0, 1, 2, 3, 4, 5]),
                    ("rest", GenericUnivariateSelect(mode="k_best", param=2), [6, 7, 8, 9]),
                ]
            ),
            Ridge(),
        ),
        diabetes(),
    )

    # Whole pipelines with missing values.
    add(
        "pipeline_impute_scale_logistic",
        make_pipeline(SimpleImputer(add_indicator=True), StandardScaler(), LogisticRegression(max_iter=1000)),
        with_missing(),
    )
    add(
        "pipeline_impute_gradient_boosting",
        make_pipeline(SimpleImputer(strategy="median"), GradientBoostingClassifier(n_estimators=10, random_state=0)),
        with_missing(),
    )
    add(
        "pipeline_scale_isolation_forest",
        make_pipeline(StandardScaler(), IsolationForest(n_estimators=10, random_state=0)),
        diabetes(),
    )
    add(
        "pipeline_nested",
        make_pipeline(make_pipeline(SimpleImputer(strategy="median"), RobustScaler()), Ridge()),
        (with_missing()[0], with_missing()[1].astype(float)),
    )

    # Text: CountVectorizer's word analyzer into the estimators text models
    # use, alone (transform), and beside other columns.
    add("count_logistic", make_pipeline(CountVectorizer(), LogisticRegression(max_iter=1000)), messages(),
        extra=unseen_text)
    # Counts into a scaler: scikit-learn multiplies a sparse matrix's stored
    # values by 1 / scale_, where it divides a dense one.
    add("count_standard_scaler", make_pipeline(CountVectorizer(), StandardScaler(with_mean=False)), messages())
    add("count_max_abs_scaler_logistic",
        make_pipeline(CountVectorizer(), MaxAbsScaler(), LogisticRegression(max_iter=1000)), messages(),
        extra=unseen_text)
    add("count_bigrams_stop_nb",
        make_pipeline(CountVectorizer(ngram_range=(1, 2), stop_words="english"), MultinomialNB()), messages(),
        extra=unseen_text)
    add("count_binary_bernoulli", make_pipeline(CountVectorizer(binary=True), BernoulliNB()), messages(),
        extra=unseen_text)
    add("count_ngrams_cased_svc",
        make_pipeline(CountVectorizer(ngram_range=(2, 3), token_pattern=r"(?u)\b\w+\b", lowercase=False),
                      LinearSVC(random_state=0)),
        messages(), extra=unseen_text)
    add("count_stop_list_complement",
        make_pipeline(CountVectorizer(stop_words=["the", "a", "my", "is"], max_features=30, min_df=2), ComplementNB()),
        messages(), extra=unseen_text)
    add("count_forest",
        make_pipeline(CountVectorizer(max_features=40), RandomForestClassifier(n_estimators=10, max_depth=6,
                                                                               random_state=0)),
        messages(), extra=unseen_text)
    add("count_transform", CountVectorizer(ngram_range=(1, 2)), messages(), extra=unseen_text)
    add("tfidf_logistic", make_pipeline(TfidfVectorizer(), LogisticRegression(max_iter=1000)), messages(),
        extra=unseen_text)
    add("tfidf_l1_sublinear_svc",
        make_pipeline(TfidfVectorizer(norm="l1", sublinear_tf=True, ngram_range=(1, 2)), LinearSVC(random_state=0)),
        messages(), extra=unseen_text)
    add("tfidf_no_idf_nb", make_pipeline(TfidfVectorizer(use_idf=False, norm=None, binary=True), MultinomialNB()),
        messages(), extra=unseen_text)
    add("tfidf_unsmoothed_stop_logistic",
        make_pipeline(TfidfVectorizer(smooth_idf=False, stop_words="english"), LogisticRegression(max_iter=1000)),
        messages(),
        extra=unseen_text)
    add("tfidf_transform", TfidfVectorizer(ngram_range=(1, 2)), messages(), extra=unseen_text)
    add("count_tfidf_transformer_sgd",
        make_pipeline(CountVectorizer(), TfidfTransformer(sublinear_tf=True), SGDClassifier(random_state=0)),
        messages(), extra=unseen_text)
    add("tfidf_forest",
        make_pipeline(TfidfVectorizer(max_features=40), RandomForestClassifier(n_estimators=10, max_depth=6,
                                                                               random_state=0)),
        messages(), extra=unseen_text)
    add("tfidf_column_transformer",
        make_pipeline(
            ColumnTransformer([
                ("text", TfidfVectorizer(ngram_range=(1, 2)), "message"),
                ("plan", OneHotEncoder(handle_unknown="ignore"), ["plan"]),
            ]),
            LogisticRegression(max_iter=1000)),
        messages_frame(), extra=unseen_text)
    add("hashing_logistic", make_pipeline(HashingVectorizer(n_features=2**12), LogisticRegression(max_iter=1000)),
        messages(), extra=unseen_text)
    # 64 columns: terms collide, some with opposite signs (a stored 0, which
    # binary turns into 1).
    add("hashing_collisions_binary_svc",
        make_pipeline(HashingVectorizer(n_features=64, binary=True, norm="l1", ngram_range=(1, 2)),
                      LinearSVC(random_state=0)),
        messages(), extra=unseen_text)
    add("hashing_unsigned_nb",
        make_pipeline(HashingVectorizer(n_features=2**10, alternate_sign=False, norm=None, stop_words="english"),
                      MultinomialNB()),
        messages(), extra=unseen_text)
    add("hashing_tfidf_sgd",
        make_pipeline(HashingVectorizer(n_features=2**11, ngram_range=(1, 2), alternate_sign=False, norm=None),
                      TfidfTransformer(sublinear_tf=True),
                      SGDClassifier(random_state=0)),
        messages(), extra=unseen_text)
    # Two sparse steps of different widths, each before a dense one: the
    # dense buffer a sparse row is written into must be all zeros.
    add("sparse_widths",
        make_pipeline(SelectKBest(f_regression, k=3), Binarizer(threshold=0.3), TfidfTransformer(), PolynomialFeatures(),
                      TfidfTransformer(), StandardScaler(with_mean=False)),
        sparse_counts())
    # The default 2^20 columns, written out in full for the tree.
    add("hashing_default_tree", make_pipeline(HashingVectorizer(), DecisionTreeClassifier(max_depth=6, random_state=0)),
        messages(), extra=unseen_text)
    add("hashing_transform", HashingVectorizer(n_features=2**8, norm=None), messages(), extra=unseen_text)
    # FeatureHasher (0.20): dicts, lists of names, lists of pairs, a column of
    # lists in a ColumnTransformer; names the model never saw.
    add("feature_hasher_dict", make_pipeline(FeatureHasher(n_features=2**10), LogisticRegression(max_iter=1000)),
        dicts(), extra=unseen_dicts)
    add("feature_hasher_string",
        make_pipeline(FeatureHasher(n_features=2**8, input_type="string", alternate_sign=False), MultinomialNB()),
        token_lists(), extra=unseen_tokens)
    add("feature_hasher_pair", make_pipeline(FeatureHasher(n_features=2**6, input_type="pair"), LinearSVC(random_state=0)),
        pair_rows(), extra=unseen_pairs)
    add("feature_hasher_column",
        make_pipeline(
            ColumnTransformer([("tags", FeatureHasher(n_features=2**8, input_type="string"), "tags")],
                              remainder=StandardScaler()),
            LogisticRegression(max_iter=1000)),
        tags_frame(), extra=lambda X: X.iloc[:3].assign(tags=unseen_tokens(None)[:3]))
    add("feature_hasher_transform", FeatureHasher(n_features=2**6), dicts(), extra=unseen_dicts_with_nan)
    add("hashing_column_transformer",
        make_pipeline(
            ColumnTransformer([
                ("text", HashingVectorizer(n_features=2**10), "message"),
                ("plan", OneHotEncoder(handle_unknown="ignore"), ["plan"]),
            ]),
            LogisticRegression(max_iter=1000)),
        messages_frame(), extra=unseen_text)
    add("count_column_transformer",
        make_pipeline(
            ColumnTransformer([
                ("text", CountVectorizer(), "message"),
                ("plan", OneHotEncoder(handle_unknown="ignore"), ["plan"]),
                ("spend", StandardScaler(), ["spend"]),
            ]),
            LogisticRegression(max_iter=1000)),
        messages_frame(), extra=unseen_text)

    # Nearest neighbours: brute force over the stored points. Sample rows
    # include held-out rows (halves()); rows sklearn's rounding can't settle
    # (a tie at the k-th neighbour or on the radius) aren't compared.
    def neighbours(name, model, data, far=None, packed=False):
        train, held = halves(data)
        extra = held if far is None else (lambda X: stack(held(X), X.iloc[:3] * 0 + far))
        add(name, model, train, extra=extra, packed=packed)

    neighbours("knn_classifier", KNeighborsClassifier(), iris())
    neighbours("knn_classifier_distance_manhattan",
               make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=7, weights="distance", metric="manhattan")),
               cancer())
    neighbours("knn_classifier_cosine", KNeighborsClassifier(n_neighbors=6, metric="cosine", weights="distance"), cancer())
    neighbours("knn_classifier_minkowski_p3", KNeighborsClassifier(n_neighbors=4, p=3, weights="distance"), iris())
    neighbours("knn_classifier_chebyshev", KNeighborsClassifier(n_neighbors=8, metric="chebyshev"), iris())
    # Ensembles pass their members' unsettled rows on.
    neighbours("voting_knn",
               VotingClassifier([("knn", KNeighborsClassifier()), ("lr", LogisticRegression(max_iter=1000))],
                                voting="soft"),
               grid_classes())
    neighbours("one_vs_rest_knn", OneVsRestClassifier(KNeighborsClassifier(n_neighbors=4)), grid_classes())
    neighbours("knn_regressor", KNeighborsRegressor(), diabetes())
    neighbours("knn_regressor_distance", KNeighborsRegressor(n_neighbors=10, weights="distance"), diabetes())
    neighbours("knn_regressor_brute_scaled",
               make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=3, weights="distance", algorithm="brute")),
               diabetes())
    neighbours("radius_classifier",
               make_pipeline(StandardScaler(), RadiusNeighborsClassifier(radius=4.0, outlier_label="most_frequent")),
               cancer(), far=1e4)
    neighbours("radius_classifier_distance", RadiusNeighborsClassifier(radius=0.8, weights="distance", outlier_label=2),
               iris(), far=50.0)
    neighbours("radius_regressor", RadiusNeighborsRegressor(radius=0.1), diabetes(), far=5.0)
    neighbours("radius_regressor_distance_manhattan",
               RadiusNeighborsRegressor(radius=0.25, weights="distance", metric="manhattan"), diabetes())
    # LocalOutlierFactor(novelty=True): far rows are outliers.
    neighbours("local_outlier_factor", LocalOutlierFactor(novelty=True), cancer(), far=1e4)
    neighbours("local_outlier_factor_scaled_manhattan",
               make_pipeline(StandardScaler(), LocalOutlierFactor(n_neighbors=10, metric="manhattan", novelty=True,
                                                                  contamination=0.1)),
               cancer(), far=30.0)
    neighbours("local_outlier_factor_cosine", LocalOutlierFactor(n_neighbors=15, metric="cosine", novelty=True),
               diabetes())

    # NearestNeighbors: kneighbors and radius_neighbors (task "neighbors").
    # Every metric, trees and brute force (Euclidean and cosine through
    # BLAS), iris's duplicate rows for points at the same distance, and
    # radii that take a few to a few dozen points.
    neighbours("nearest_neighbors", NearestNeighbors(), iris())
    neighbours("nearest_neighbors_brute_scaled",
               make_pipeline(StandardScaler(), NearestNeighbors(n_neighbors=8, radius=4.0, algorithm="brute")),
               cancer(), far=30.0)
    neighbours("nearest_neighbors_brute_raw", NearestNeighbors(n_neighbors=3, radius=150.0, algorithm="brute"),
               cancer())
    neighbours("nearest_neighbors_cosine", NearestNeighbors(n_neighbors=4, metric="cosine", radius=0.3), diabetes())
    neighbours("nearest_neighbors_manhattan", NearestNeighbors(n_neighbors=6, metric="manhattan", radius=0.5), iris())
    neighbours("nearest_neighbors_minkowski_p3", NearestNeighbors(n_neighbors=5, p=3, radius=0.08), diabetes())
    neighbours("nearest_neighbors_chebyshev", NearestNeighbors(n_neighbors=7, metric="chebyshev"), iris())

    # Kernel SVMs (libsvm; BLAS dot products, so within the tolerance).
    # probability=True is deprecated in scikit-learn 1.9 but still fitted.
    add("svc_rbf", SVC(), iris())
    add("svc_rbf_probability", SVC(probability=True, random_state=0), iris())
    add("svc_binary_sigmoid_probability",
        make_pipeline(StandardScaler(), SVC(kernel="sigmoid", gamma=0.01, probability=True, random_state=0)), cancer())
    add("svc_poly_ovo", SVC(kernel="poly", degree=3, coef0=1.0, decision_function_shape="ovo"), iris())
    add("svc_linear_break_ties", SVC(kernel="linear", C=0.5, break_ties=True), iris())
    add("nu_svc", NuSVC(nu=0.3, gamma="auto"), iris())
    add("svr_rbf_scaled", make_pipeline(StandardScaler(), SVR(C=50.0, epsilon=2.0)), diabetes())
    add("nu_svr_poly", NuSVR(kernel="poly", degree=2, coef0=0.5, C=100.0), diabetes())
    add("one_class_svm", make_pipeline(StandardScaler(), OneClassSVM(nu=0.1)), cancer(), extra=lambda X: X.iloc[:3] * 3)
    add("sgd_one_class_svm", make_pipeline(StandardScaler(), SGDOneClassSVM(nu=0.1, random_state=0)), cancer(),
        extra=lambda X: X.iloc[:3] * 3)

    # Multi-layer perceptrons (BLAS products, so within the tolerance).
    add("mlp_classifier_relu", MLPClassifier(hidden_layer_sizes=(20, 10), max_iter=500, random_state=0), iris())
    add("mlp_classifier_binary_tanh",
        make_pipeline(StandardScaler(), MLPClassifier(activation="tanh", max_iter=300, random_state=0)), cancer())
    add("mlp_classifier_logistic", MLPClassifier(activation="logistic", max_iter=300, random_state=0), iris())
    add("mlp_classifier_identity", MLPClassifier(activation="identity", max_iter=300, random_state=0), iris())
    add("mlp_regressor_relu",
        make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(50,), max_iter=500, random_state=0)),
        diabetes())
    add("mlp_regressor_two_targets",
        make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(16, 8), activation="tanh", max_iter=500,
                                                     random_state=0)),
        two_targets())

    # XGBoost and LightGBM, from the library's own model: exact, XGBoost in
    # float32 as it computes.
    def ordinal_churn(estimator):
        return make_pipeline(
            ColumnTransformer(
                [("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
                  ["plan", "region", "device", "tier"])],
                remainder="passthrough",
            ),
            estimator,
        )

    if xgboost is not None:
        xgb = dict(n_estimators=40, max_depth=4, random_state=0)
        add("xgb_classifier_binary", xgboost.XGBClassifier(**xgb), cancer(), extra=with_nan, native="json")
        add("xgb_classifier_multiclass", xgboost.XGBClassifier(**xgb), iris(), native="ubj")
        add("xgb_classifier_missing", xgboost.XGBClassifier(**xgb), with_missing())
        add("xgb_regressor", xgboost.XGBRegressor(**xgb), diabetes(), extra=with_nan, native="ubj")
        add("xgb_regressor_poisson", xgboost.XGBRegressor(objective="count:poisson", **xgb), diabetes())
        add("xgb_regressor_gamma", xgboost.XGBRegressor(objective="reg:gamma", **xgb), diabetes())
        add("xgb_regressor_logistic", xgboost.XGBRegressor(objective="reg:logistic", **xgb),
            (cancer()[0], cancer()[1] * 0.8 + 0.1))
        add("xgb_classifier_dart", xgboost.XGBClassifier(booster="dart", rate_drop=0.2, **xgb), cancer(),
            native="json")
        add("xgb_random_forest_classifier", xgboost.XGBRFClassifier(n_estimators=10, max_depth=4, random_state=0),
            iris())
        add("xgb_random_forest_regressor", xgboost.XGBRFRegressor(n_estimators=10, max_depth=4, random_state=0),
            diabetes())
        # XGBClassifier takes the labels 0 to k - 1 only.
        add("xgb_column_transformer", make_pipeline(churn_columns(), xgboost.XGBClassifier(**xgb)),
            (churn()[0], (churn()[1] == "churn").astype(int)), extra=unseen)
        add("xgb_ordinal_churn", ordinal_churn(xgboost.XGBRegressor(**xgb)), churn_regression(), extra=unseen)
        # 0.20: pandas categories (partition splits, and one-hot splits for
        # few categories), several targets (a tree per target, and
        # multi-output trees), multilabel.
        add("xgb_pandas_categories", xgboost.XGBClassifier(enable_categorical=True, max_cat_to_onehot=1, **xgb),
            pandas_categories((churn()[0], (churn()[1] == "churn").astype(int))), extra=missing_categories)
        add("xgb_pandas_categories_onehot", xgboost.XGBRegressor(enable_categorical=True, **xgb),
            pandas_categories(churn_regression()), extra=missing_categories)
        add("xgb_two_targets", xgboost.XGBRegressor(**xgb), two_targets(), extra=with_nan)
        add("xgb_multi_output_tree", xgboost.XGBRegressor(multi_strategy="multi_output_tree", tree_method="hist",
                                                           **xgb), two_targets(), extra=with_nan, native="json")
        add("xgb_multilabel", xgboost.XGBClassifier(**xgb), multilabel())
        add("xgb_multilabel_multi_output_tree",
            xgboost.XGBClassifier(multi_strategy="multi_output_tree", tree_method="hist", **xgb), multilabel())
    if lightgbm is not None:
        lgb = dict(n_estimators=40, num_leaves=15, random_state=0, verbose=-1)
        add("lgbm_classifier_binary", lightgbm.LGBMClassifier(**lgb), cancer(), extra=with_nan, native="txt")
        add("lgbm_classifier_multiclass", lightgbm.LGBMClassifier(**lgb), iris(), native="txt")
        add("lgbm_classifier_multiclassova", lightgbm.LGBMClassifier(objective="multiclassova", **lgb), iris())
        add("lgbm_classifier_missing", lightgbm.LGBMClassifier(**lgb), with_missing())
        add("lgbm_classifier_zero_as_missing", lightgbm.LGBMClassifier(zero_as_missing=True, **lgb), with_missing(),
            extra=lambda X: X.iloc[:5].fillna(0.0) * 0)
        add("lgbm_classifier_no_missing", lightgbm.LGBMClassifier(use_missing=False, **lgb), cancer(), extra=with_nan)
        add("lgbm_regressor", lightgbm.LGBMRegressor(**lgb), diabetes(), extra=with_nan, native="txt")
        add("lgbm_regressor_poisson", lightgbm.LGBMRegressor(objective="poisson", **lgb), diabetes())
        add("lgbm_regressor_sqrt", lightgbm.LGBMRegressor(reg_sqrt=True, **lgb), diabetes())
        add("lgbm_regressor_dart", lightgbm.LGBMRegressor(boosting_type="dart", **lgb), diabetes())
        add("lgbm_regressor_goss", lightgbm.LGBMRegressor(data_sample_strategy="goss", **lgb), diabetes())
        add("lgbm_random_forest",
            lightgbm.LGBMRegressor(boosting_type="rf", bagging_freq=1, bagging_fraction=0.7, **lgb), diabetes(),
            native="txt")
        add("lgbm_categorical", ordinal_churn(lightgbm.LGBMClassifier(categorical_feature=[0, 1, 2, 3], **lgb)), churn(),
            extra=unseen)
        add("lgbm_column_transformer", make_pipeline(churn_columns(), lightgbm.LGBMRegressor(**lgb)),
            churn_regression(), extra=unseen)
        # 0.20: pandas categories (an unseen one is missing, as LightGBM
        # reads it), linear trees (a leaf's plain value for a row with NaN in
        # its features).
        add("lgbm_pandas_categories", lightgbm.LGBMClassifier(min_data_per_group=10, cat_smooth=1, **lgb),
            pandas_categories(churn()), extra=unseen_categories)
        add("lgbm_pandas_categories_regressor", lightgbm.LGBMRegressor(min_data_per_group=10, cat_smooth=1, **lgb),
            pandas_categories(churn_regression()), extra=unseen_categories)
        add("lgbm_linear_tree", lightgbm.LGBMRegressor(linear_tree=True, **lgb), diabetes(), extra=with_nan,
            native="txt")
        add("lgbm_linear_tree_missing", lightgbm.LGBMClassifier(linear_tree=True, **lgb), with_missing())
    # CatBoost, from the library's own JSON model: float features (NaN by
    # nan_mode), non-symmetric trees, each loss's outputs; categorical
    # features as one-hot tests and as CTRs of every type the CPU trains,
    # with unseen categories; behind other steps.
    if catboost is not None:
        cb = dict(iterations=40, depth=4, random_seed=0, verbose=0, thread_count=1, allow_writing_files=False)
        cats = ["plan", "region", "device", "tier"]
        churned = catboost_churn((churn()[0], (churn()[1] == "churn").astype(int)))
        add("catboost_regressor", catboost.CatBoostRegressor(**cb), diabetes(), extra=with_nan, native="json")
        add("catboost_regressor_missing", catboost.CatBoostRegressor(**cb), diabetes_missing())
        add("catboost_regressor_nan_max", catboost.CatBoostRegressor(nan_mode="Max", **cb), diabetes_missing())
        add("catboost_regressor_depthwise", catboost.CatBoostRegressor(grow_policy="Depthwise", **cb),
            diabetes_missing())
        add("catboost_regressor_lossguide", catboost.CatBoostRegressor(grow_policy="Lossguide", num_leaves=12, **cb),
            diabetes(), extra=with_nan)
        add("catboost_regressor_poisson", catboost.CatBoostRegressor(loss_function="Poisson", **cb), diabetes())
        add("catboost_regressor_quantile", catboost.CatBoostRegressor(loss_function="Quantile:alpha=0.8", **cb),
            diabetes())
        add("catboost_two_targets", catboost.CatBoostRegressor(loss_function="MultiRMSE", **cb), two_targets(),
            extra=with_nan)
        add("catboost_classifier_binary", catboost.CatBoostClassifier(**cb), cancer_named(), extra=with_nan,
            native="json")
        add("catboost_classifier_missing", catboost.CatBoostClassifier(**cb), with_missing())
        add("catboost_classifier_multiclass", catboost.CatBoostClassifier(**cb), iris_named(), native="json")
        add("catboost_classifier_one_vs_all", catboost.CatBoostClassifier(loss_function="MultiClassOneVsAll", **cb),
            iris())
        add("catboost_classifier_lossguide", catboost.CatBoostClassifier(grow_policy="Lossguide", **cb), iris())
        add("catboost_categories", catboost.CatBoostClassifier(cat_features=cats, **cb), churned,
            extra=catboost_unseen, native="json")
        add("catboost_categories_one_hot", catboost.CatBoostClassifier(cat_features=cats, one_hot_max_size=8, **cb),
            churned, extra=catboost_unseen)
        add("catboost_categories_regressor", catboost.CatBoostRegressor(cat_features=cats, **cb),
            catboost_churn(churn_regression()), extra=catboost_unseen)
        add("catboost_categories_multiclass", catboost.CatBoostClassifier(cat_features=cats, **cb),
            catboost_churn(churn_three()), extra=catboost_unseen)
        add("catboost_categories_depthwise",
            catboost.CatBoostClassifier(cat_features=cats, grow_policy="Depthwise", **cb), churned,
            extra=catboost_unseen)
        add("catboost_ctr_buckets",
            catboost.CatBoostRegressor(cat_features=cats, simple_ctr=["Buckets:TargetBorderCount=3"],
                                       combinations_ctr=["Buckets:TargetBorderCount=3"], **cb),
            catboost_churn(churn_regression()), extra=catboost_unseen)
        add("catboost_ctr_borders",
            catboost.CatBoostRegressor(cat_features=cats, simple_ctr=["Borders:TargetBorderCount=3"],
                                       combinations_ctr=["Borders:TargetBorderCount=3"], **cb),
            catboost_churn(churn_regression()), extra=catboost_unseen)
        add("catboost_ctr_mean",
            catboost.CatBoostClassifier(cat_features=cats, simple_ctr=["BinarizedTargetMeanValue"],
                                        combinations_ctr=["BinarizedTargetMeanValue"], **cb),
            churned, extra=catboost_unseen)
        add("catboost_ctr_counter",
            catboost.CatBoostClassifier(cat_features=cats, simple_ctr=["Counter"], combinations_ctr=["Counter"],
                                        **cb),
            churned, extra=catboost_unseen)
        # Feature combinations: CTRs keyed by several categories, by tests on
        # float features, and by one-hot values.
        deep = {**cb, "depth": 6, "cat_features": ["shop", "item", "day"], "max_ctr_complexity": 4}
        add("catboost_ctr_combinations", catboost.CatBoostRegressor(**deep), shop_sales(), extra=shop_unseen)
        add("catboost_ctr_combinations_one_hot", catboost.CatBoostRegressor(one_hot_max_size=6, **deep),
            shop_sales(), extra=shop_unseen)
        add("catboost_ctr_combinations_classifier", catboost.CatBoostClassifier(one_hot_max_size=3, **deep),
            (shop_sales()[0], (shop_sales()[1] > 0).astype(int)), extra=shop_unseen)
        add("catboost_scaled", make_pipeline(StandardScaler(), catboost.CatBoostRegressor(**cb)), diabetes())

    # Packed arrays (export(..., packed=True), schema_version 2): the same
    # answers from base64 lists. Trees (i32 node indices, f64 thresholds),
    # a coefficient matrix, cluster centres, a TF-IDF's idf and coefficients.
    add("packed_random_forest", RandomForestClassifier(n_estimators=10, max_depth=6, random_state=0), cancer(),
        extra=with_nan, packed=True)
    add("packed_gradient_boosting_regressor",
        GradientBoostingRegressor(n_estimators=10, max_depth=5, random_state=0), diabetes(), packed=True)
    add("packed_hist_gradient_boosting", HistGradientBoostingClassifier(max_iter=20, random_state=0), with_missing(),
        packed=True)
    add("packed_svc", make_pipeline(StandardScaler(), SVC(C=10.0)), cancer(), packed=True)
    add("packed_mlp_classifier",
        make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=300, random_state=0)),
        cancer(), packed=True)
    add("packed_kmeans", KMeans(n_clusters=4, n_init=1, random_state=0), cancer(), packed=True)
    add("packed_tfidf_logistic", make_pipeline(TfidfVectorizer(ngram_range=(1, 2)), LogisticRegression(max_iter=1000)),
        messages(), extra=unseen_text, packed=True)
    neighbours("packed_knn_classifier", make_pipeline(StandardScaler(), KNeighborsClassifier(weights="distance")),
               cancer(), packed=True)
    neighbours("packed_nearest_neighbors", make_pipeline(StandardScaler(), NearestNeighbors(n_neighbors=4, radius=3.0)), cancer(),
               packed=True)
    return out


# Methods the runtime offers beyond a file's output.methods. A file can't
# carry their outputs (a runtime before 0.11 refuses a sample naming a method
# it doesn't know), so scikit-learn's go in <name>.expected.json beside the
# fixture, which test/cpp adds to the sample. JSON as Python writes it:
# -Infinity for log(0), NaN as null.
EXTRA_METHODS = ("predict_log_proba",)
NAIVE_BAYES = ("GaussianNB", "MultinomialNB", "BernoulliNB", "ComplementNB", "CategoricalNB")


def _cell(v):
    # A category comes back as its string; missing (None or NaN) as null.
    if v is None or (isinstance(v, (float, np.floating)) and np.isnan(v)):
        return None
    if isinstance(v, str):
        return v
    return float(v)


def _inverse_input(model, rows, doc=None):
    # transform's output, as the sample holds it: the input inverse_transform
    # is checked on. None where the runtime has no inverse_transform though
    # scikit-learn has one: text vectorizers (their inverse gives term
    # lists) and encoders with infrequent categories.
    steps = [s for _, s in model.steps] if hasattr(model, "steps") else [model]
    for step in steps:
        if isinstance(step, (CountVectorizer, TfidfVectorizer)):
            return None
        if getattr(step, "infrequent_categories_", None) and any(c is not None for c in step.infrequent_categories_):
            return None
    if doc is not None and any(step["type"] in ROW_BY_ROW for step in doc["steps"]):
        # Batched, scikit-learn's NMF transform differs from the sample's
        # (one row at a time).
        return np.array(doc["sample"]["outputs"]["transform"], dtype=float)
    Xt = model.transform(rows)
    return Xt.toarray() if hasattr(Xt, "toarray") else np.asarray(Xt)


# The steps the exporter's sample scores one row at a time (scikit-learn's
# batched NMF transform differs).
ROW_BY_ROW = ("NMF", "MiniBatchNMF")

TREE_STEPS = ("DecisionTreeClassifier", "DecisionTreeRegressor", "ExtraTreeClassifier", "ExtraTreeRegressor",
              "RandomForestClassifier", "RandomForestRegressor", "ExtraTreesClassifier", "ExtraTreesRegressor")


def _decision_paths(model, rows, doc):
    # decision_path of the final step, after any preprocessing, as the
    # runtime writes it: per tree, the nodes from the root in a slot of the
    # tree's depth + 1, padded with -1. None unless the file's final step is
    # a decision tree or a forest of them (a multi-output tree is written as
    # one tree per target, which has none).
    if doc["steps"][-1]["type"] not in TREE_STEPS:
        return None
    final, Xt = _final_and_input(model, rows)
    trees = list(final.estimators_) if hasattr(final, "estimators_") else [final]
    indicator = final.decision_path(Xt)
    if isinstance(indicator, tuple):
        indicator, ptr = indicator
    else:
        ptr = [0, indicator.shape[1]]
    indicator = indicator.tocsr()
    leaves = np.asarray(final.apply(Xt)).reshape(indicator.shape[0], len(trees))
    paths = []
    for r in range(indicator.shape[0]):
        nodes = sorted(indicator.indices[indicator.indptr[r]:indicator.indptr[r + 1]])
        row = []
        for t, tree in enumerate(trees):
            path = [int(n - ptr[t]) for n in nodes if ptr[t] <= n < ptr[t + 1]]
            if path[-1] != leaves[r][t]:
                # Before scikit-learn 1.8, decision_path sent a missing value
                # the other way from apply and predict; the runtime follows
                # predict, as scikit-learn does since.
                return None
            row += path + [-1] * (tree.tree_.max_depth + 1 - len(path))
        paths.append(row)
    return paths


def expected_outputs(model, rows, doc):
    out = {}
    paths = _decision_paths(model, rows, doc)
    if paths is not None:
        out["decision_path"] = paths
    if doc["steps"][-1]["type"] in ("KNeighborsClassifier", "KNeighborsRegressor", "LocalOutlierFactor"):
        out["kneighbors"] = kneighbors_output(model, rows).tolist()
    if doc["steps"][-1]["type"] in ("RadiusNeighborsClassifier", "RadiusNeighborsRegressor", "NearestNeighbors"):
        out["radius_neighbors"] = radius_neighbors_output(model, rows)
    if "GradientBoosting" in doc["steps"][-1]["type"] or doc["steps"][-1]["type"].startswith("AdaBoost"):
        final = _final_and_input(model, rows)[0]
        for method in STAGED_METHODS:
            if hasattr(final, method):
                out[method] = staged_output(model, rows, method)
    if doc["steps"][-1]["type"] == "RandomTreesEmbedding":
        # apply, which only the step has (not a pipeline): the runtime runs
        # the steps before it.
        final, Xt = _final_and_input(model, rows)
        out["apply"] = np.asarray(final.apply(Xt), dtype=float).tolist()
    if doc["steps"][-1]["type"] in NAIVE_BAYES:
        # Pipelines don't pass predict_joint_log_proba on; the runtime does.
        final, Xt = _final_and_input(model, rows)
        values = np.asarray(final.predict_joint_log_proba(Xt), dtype=float)
        out["predict_joint_log_proba"] = [[None if np.isnan(v) else float(v) for v in row] for row in values]
    # predict(return_std=True) and return_cov=True (a pipeline passes them
    # to its last step), which the runtime offers as predict_std and
    # predict_cov; predict_cov's row i is its covariance with each row.
    last = doc["steps"][-1]
    if last["type"] == "GaussianProcessRegressor" or (last["type"] in ("BayesianRidge", "ARDRegression") and last.get("std")):
        std = np.asarray(model.predict(rows, return_std=True)[1], dtype=float)
        out["predict_std"] = std.reshape(len(std), -1).tolist()
        if last["type"] == "GaussianProcessRegressor":
            cov = np.asarray(model.predict(rows, return_cov=True)[1], dtype=float)
            out["predict_cov"] = cov.reshape(len(cov), -1).tolist()
    # A MultiOutputClassifier runs predict and predict_proba only. A
    # ClassifierChain has predict_log_proba, np.log(predict_proba), when its
    # members have predict_proba (scikit-learn offers it either way).
    final_type = doc["steps"][-1]["type"]
    no_extra = final_type == "MultiOutputClassifier" or (
        final_type == "ClassifierChain" and "predict_proba" not in doc["output"]["methods"]
    )
    for method in EXTRA_METHODS:
        if hasattr(model, method) and not no_extra:
            if any(step["type"] in ROW_BY_ROW for step in doc["steps"]):
                values = np.vstack([np.atleast_2d(getattr(model, method)(take(rows, [i])))
                                    for i in range(len(rows))]).astype(float)
            else:
                values = np.asarray(getattr(model, method)(rows), dtype=float)
            out[method] = [[None if np.isnan(v) else float(v) for v in row] for row in values.reshape(len(values), -1)]
    # inverse_transform, of scikit-learn's transform output for the sample.
    # SimpleImputer has the method but raises without add_indicator.
    # Only a model of transformers has it in the runtime.
    # Only a model of transformers has it in the runtime; a DictVectorizer's
    # gives dicts keyed by output column, not rows, and the runtime has none.
    if (
        hasattr(model, "inverse_transform")
        and hasattr(model, "transform")
        and doc["output"]["task"] == "transform"
        and doc["steps"][0]["type"] != "DictVectorizer"
    ):
        Xt = _inverse_input(model, rows, doc)
        if Xt is not None:
            try:
                values = model.inverse_transform(Xt)
            except ValueError:
                values = None
            if values is not None:
                values = values.toarray() if hasattr(values, "toarray") else np.asarray(values, dtype=object)
                values = values.reshape(len(values), -1)
                # The file's features: a leading selector's dropped columns
                # are left out of it (and are zeros in scikit-learn's output).
                features = [f["name"] for f in doc["input"]["features"]]
                if len(features) != values.shape[1]:
                    names = list(model.feature_names_in_)
                    values = values[:, [names.index(f) for f in features]]
                out["inverse_transform"] = [[_cell(v) for v in row] for row in values]
    score = score_output(model, rows, doc)
    if score is not None:
        out["score"] = score
    return out


SCORED_CLUSTERERS = ("KMeans", "MiniBatchKMeans", "BisectingKMeans", "GaussianMixture", "BayesianGaussianMixture")
GLMS = ("PoissonRegressor", "GammaRegressor", "TweedieRegressor")


def scored(doc):
    """Whether the runtime offers score (0.20): Model.cpp's deriveMethods()."""
    last, task = doc["steps"][-1], doc["output"]["task"]
    if task == "classification":
        return last.get("scoring") is None
    if task == "regression":
        return last["type"] not in GLMS or last.get("power") is not None
    if task == "clustering":
        return last["type"] in SCORED_CLUSTERERS
    if task == "anomaly_detection":
        return last["type"] == "EllipticEnvelope"
    return task in ("density", "covariance")


def score_targets(model, rows, doc):
    """Targets for score: the model's own predictions with every third row
    wrong (another class, or a value moved by a fraction of the spread), so
    accuracy and R^2 are neither 0 nor 1. None where score takes no y."""
    task = doc["output"]["task"]
    if task not in ("classification", "regression", "anomaly_detection"):
        return None
    pred = np.asarray(model.predict(rows))
    if doc["steps"][-1]["type"] == "CatBoostClassifier":
        pred = pred.reshape(-1)  # CatBoost gives several classes' labels as a column
    if task == "anomaly_detection":
        return np.where(np.arange(len(pred)) % 3 == 0, -pred, pred)
    if task == "classification":
        # As objects: a fixed-width string array would cut a longer label short.
        y = pred.astype(object) if pred.dtype.kind in "US" else pred.copy()
        first = y if y.ndim == 1 else y[:, 0]
        classes = getattr(_final_and_input(model, rows)[0], "classes_", None)
        if y.ndim > 1 and isinstance(classes, list):
            options = list(classes[0])  # several outputs: each its own classes
        elif y.ndim > 1:
            options = [0, 1]  # multilabel: a 0/1 column per label
        else:
            options = list(classes) if classes is not None else list(dict.fromkeys(first.tolist()))
        for i in range(0, len(first), 3):
            if first[i] in options:
                first[i] = options[(options.index(first[i]) + 1) % len(options)]
        return y
    pred = pred.astype(float)
    last = doc["steps"][-1]
    if last["type"] in GLMS:  # targets in its loss's range (y >= 0, or y > 0 from power 2)
        factor = 0.75 + 0.125 * (np.arange(len(pred)) % 5)
        y = pred * factor
        if 1 <= last.get("power", 0) < 2:
            y[::4] = 0.0
        return y
    spread = np.std(pred, axis=0) + 1.0
    shift = ((np.arange(len(pred)) * 7) % 5 - 2) / 4.0
    return pred + (shift if pred.ndim == 1 else shift[:, None]) * spread


def _app_labels(model, rows, doc, y):
    """y as the app passes it: the file's labels. A model exported with a
    target_encoder= was fitted on encoded labels, which the file's classes
    decode: such a label is written as the class at its index."""
    classes = doc["output"].get("classes")
    nested = bool(classes) and isinstance(classes[0], list)
    fitted = getattr(_final_and_input(model, rows)[0], "classes_", None) if classes else None

    def label(v, k):
        known = classes[k] if nested else classes
        if known is None or _cell(v) in known or fitted is None:
            return _cell(v)
        own = list(fitted[k] if nested else fitted)
        return known[own.index(v)]

    return [label(v, 0) if np.ndim(v) == 0 else [label(c, k) for k, c in enumerate(v)] for v in y]


def score_output(model, rows, doc):
    """scikit-learn's score on the sample: {"y", "value"} and, where score
    takes sample_weight, {"weights", "weighted"}."""
    if not scored(doc) or not hasattr(model, "score"):
        return None
    if not _catboost_categories(model):  # CatBoost takes a whole-number category as it is
        rows = _scored_sample(rows, pd)  # as the sample's outputs: whole numbers as float64
    if _gpc_factor_needs_cleaning(model):
        model = _clean_gpc(model)  # as the exporter scores it (and the runtime computes)
    y = score_targets(model, rows, doc)
    # A CatBoost regressor with several targets: CatBoost's own score pools
    # them; the runtime gives scikit-learn's R^2, each target's, averaged.
    pooled = doc["steps"][-1]["type"] == "CatBoostRegressor" and doc["output"].get("targets", 1) > 1
    try:
        value = float(r2_score(y, model.predict(rows)) if pooled else model.score(rows, y))
    except (ValueError, TypeError) as e:  # what scikit-learn itself refuses
        print(f"  score skipped ({doc['steps'][-1]['type']}): {e}")
        return None
    # NaN (scikit-learn's own, e.g. a sum over -inf and +inf densities) as
    # null, as elsewhere in the file.
    out = {"y": None if y is None else _app_labels(model, rows, doc, y), "value": _cell(value)}
    # With sample_weight where the final step's own score names it (a
    # wrapper such as RANSACRegressor refuses it without metadata routing).
    final = model.steps[-1][1] if hasattr(model, "steps") else model
    if "sample_weight" in inspect.signature(final.score).parameters:
        w = 1.0 + (np.arange(len(rows)) % 3)
        out["weights"] = w.tolist()
        out["weighted"] = _cell(float(model.score(rows, y, sample_weight=w)))
    return out


# Fixtures also written as binary files (<name>.lkb, 0.19), one of each kind
# of model (trees, boosters, neighbours, a packed file, text, nested and
# 3-D arrays): learnkit_test checks each against its JSON, bit for bit. The
# Python tests convert every fixture, in a temporary folder.
BINARY = (
    "random_forest_classifier",
    "random_forest_missing",
    "random_forest_string_labels",
    "extra_trees_regressor",
    "gradient_boosting_multiclass",
    "hist_gradient_boosting_categorical",
    "xgb_classifier_multiclass",
    "lgbm_classifier_multiclass",
    "catboost_categories",
    "mlp_classifier_relu",
    "svc_rbf_probability",
    "tfidf_logistic",
    "column_transformer_ordinal_forest",
    "knn_classifier",
    "nearest_neighbors_brute_raw",
    "gaussian_mixture_full",
    "gaussian_process_regressor",
    "gaussian_process_classifier",
    "kmeans",
    "one_hot_encoder_infrequent",
)


def generate(out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in [*out_dir.glob("*.lk.json"), *out_dir.glob("*.lkb"), *out_dir.glob("*.model.*"),
                *out_dir.glob("*.expected.json")]:
        old.unlink()
    names = []
    with warnings.catch_warnings():
        # Convergence warnings from the small max_iter defaults, and the
        # imputer's warning about the empty column, are expected here.
        warnings.simplefilter("ignore")
        for name, model, (X, y), extra, packed, native, target in fixtures():
            final = model.steps[-1][1] if hasattr(model, "steps") else model
            if isinstance(target, list):  # an encoder (or None) per output
                y = np.column_stack([y[:, k] if t is None else t.fit_transform(y[:, k]) for k, t in enumerate(target)])
            elif target is not None:
                y = target.fit_transform(y)
            model.fit(X, None if isinstance(final, (IsolationForest, LocalOutlierFactor, OneClassSVM)) else y)
            rows = sample_rows(model, X, extra(X) if extra else None,
                               spread=not getattr(extra, "replaces_sample", False))
            doc = export(model, out_dir / f"{name}.lk.json", sample=rows, packed=packed, target_encoder=target)
            if name in BINARY:
                (out_dir / f"{name}.lkb").write_bytes(to_binary(doc))
            expected = expected_outputs(model, rows, doc)
            if expected:
                (out_dir / f"{name}.expected.json").write_text(json.dumps(expected, separators=(",", ":")) + "\n")
            if packed and doc["schema_version"] != 2:
                raise SystemExit(f"{name}: nothing was packed")
            if native:
                path = str(out_dir / f"{name}.model.{native}")
                if type(final).__name__.startswith("CatBoost"):
                    final.save_model(path, format="json")
                    # CatBoost stamps each file with a new id and the time:
                    # blanked, so that the file is the same from run to run.
                    text = Path(path).read_text()
                    for key in ("model_guid", "train_finish_time"):
                        text, found = re.subn(rf'("{key}":\s*")[^"]*"', r'\1"', text)
                        assert found == 1, f"{name}: CatBoost's JSON has {found} {key} fields"
                    Path(path).write_text(text)
                else:
                    booster = final.booster_ if hasattr(final, "booster_") else final.get_booster()
                    booster.save_model(path)
            names.append(name)
    # XGBoost's and LightGBM's fixtures are skipped where they aren't installed.
    missing = {n for n in set(BINARY) - set(names) if not n.startswith(("xgb_", "lgbm_", "catboost_"))}
    if missing:
        raise SystemExit(f"BINARY names fixtures that don't exist: {sorted(missing)}")
    return names


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=ROOT / "test" / "fixtures", help="output directory")
    args = parser.parse_args(argv)
    names = generate(args.out)
    print(f"wrote {len(names)} fixtures to {args.out}")


if __name__ == "__main__":
    sys.exit(main())

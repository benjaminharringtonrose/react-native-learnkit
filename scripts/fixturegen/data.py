"""The data the fixtures are fitted on, and the sample rows each file carries."""

import inspect
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer, load_diabetes, load_iris
from sklearn.compose import make_column_transformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ROOT = Path(__file__).resolve().parents[2]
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


def survival():
    """diabetes as survival times for Cox regression: every third row
    censored (a negative time, as XGBoost's survival:cox takes it)."""
    X, y = diabetes()
    return X, np.where(np.arange(len(y)) % 3 == 0, -y, y)


def ranking(binary=False):
    """diabetes as a ranking task: each row's relevance is its target's
    quintile (0 to 4; 0 or 1 when binary, above the median), in queries of
    consecutive rows. (X, relevance) and the query of each row, for the
    rankers' fit (qid, group or group_id)."""
    X, y = diabetes()
    relevance = (y > np.median(y)).astype(int) if binary else np.searchsorted(np.quantile(y, [0.2, 0.4, 0.6, 0.8]), y)
    query = np.arange(len(y)) // 14
    return (X, relevance), query


def query_sizes(query):
    """The size of each query, in order, as LightGBM's group takes them."""
    return np.bincount(query).tolist()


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


def two_labels_sparse():
    """two_labels(numbers=True) with y as a sparse matrix (a DummyClassifier
    then predicts sparsely)."""
    import scipy.sparse as sparse

    X, y = two_labels(numbers=True)
    return X, sparse.csc_matrix(y)


def multilabel(n=300, labels=4, seed=3):
    """make_multilabel_classification: count-like features, 0/1 per label."""
    from sklearn.datasets import make_multilabel_classification

    X, Y = make_multilabel_classification(n_samples=n, n_features=8, n_classes=labels, n_labels=2, random_state=seed)
    return pd.DataFrame(X, columns=[f"f{i}" for i in range(8)]), Y


def multilabel_constant():
    """multilabel() with a label no row has and one every row has: one-vs-rest
    fits each such column a _ConstantPredictor."""
    X, Y = multilabel()
    Y = Y.copy()
    Y[:, 1] = 0
    return X, np.column_stack([Y, np.ones(len(Y), dtype=int)])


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


def places():
    """Latitude and longitude in radians (haversine's columns) around three
    cities, the class the nearest; seeded, so the fixtures repeat."""
    rng = np.random.default_rng(7)
    centres = np.radians([[51.5, -0.1], [40.7, -74.0], [-33.9, 151.2]])
    labels = rng.integers(0, 3, 240)
    X = centres[labels] + rng.normal(scale=0.08, size=(240, 2))
    return pd.DataFrame(X, columns=["lat", "lon"]), pd.Series(labels, name="city")


def halves(data):
    """Fit on the even rows; `extra` adds 20 odd rows, which aren't training
    points (a neighbours model's sample rows from X are their own nearest
    neighbour, at distance 0)."""
    X, y = data
    held = X.iloc[1::2]
    return (X.iloc[::2], y.iloc[::2] if hasattr(y, "iloc") else y[::2]), lambda _: held.iloc[np.linspace(0, len(held) - 1, 20).astype(int)]


def held_out(data, rows=30):
    """For plain arrays, as halves(): fit on the even rows and score only
    odd ones, which aren't training points."""
    X, y = data
    held = X[1::2][np.linspace(0, len(X[1::2]) - 1, rows).astype(int)]

    def extra(_):
        return held

    extra.replaces_sample = True
    return (X[::2], y[::2]), extra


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


def as_arrays(data):
    """data as writable numpy arrays: scikit-learn's chi2 kernels can't take
    the read-only arrays pandas 3 gives for a DataFrame."""
    X, y = data
    return X.to_numpy(copy=True), y.to_numpy(copy=True)


def binary_features(n=240, width=24, seed=11):
    """0/1 columns (and some other nonzero values, which the boolean metrics
    read as true) in three groups, each with its own likely columns: the
    boolean and Hamming metrics' data."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 3, n)
    odds = rng.uniform(0.1, 0.9, (3, width))
    X = (rng.random((n, width)) < odds[y]).astype(np.float64)
    X[rng.random((n, width)) < 0.05] *= 2.5
    return pd.DataFrame(X, columns=[f"f{j}" for j in range(width)]), pd.Series(y, name="group")


def precomputed(data):
    """data as precomputed Euclidean distances: training rows (the even
    ones) by their distances to each other, and an extra that gives 20 odd
    rows by their distances to the training rows."""
    from sklearn.metrics import pairwise_distances

    X, y = data
    train, held = X.iloc[::2], X.iloc[1::2]
    held = held.iloc[np.linspace(0, len(held) - 1, 20).astype(int)]
    columns = [f"to{i}" for i in range(len(train))]
    D = pd.DataFrame(pairwise_distances(train), columns=columns)
    ys = y.iloc[::2].reset_index(drop=True)

    def extra(_):
        return pd.DataFrame(pairwise_distances(held, train), columns=columns)

    return (D, ys), extra


def with_missing(seed=0, rate=0.15):
    """Breast cancer data with values knocked out at random."""
    X, y = cancer()
    rng = np.random.default_rng(seed)
    X = X.mask(rng.random(X.shape) < rate)
    return X, y


def missing_as(value):
    """with_missing() with its missing values written as a number, as
    XGBoost's missing= marks them."""
    X, y = with_missing(seed=5)
    return X.fillna(value), y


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


def sparse_classes():
    """sparse_counts() in three classes, by the target's thirds."""
    X, y = sparse_counts()
    return X, np.digitize(y, np.quantile(y, [1 / 3, 2 / 3]))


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


def flagged():
    """churn() with boolean columns (on iOS, on a trial) and a boolean target
    (whether they left): numpy compares booleans as 0 and 1."""
    X, y = churn()
    X = X.drop(columns=["user_id"]).assign(
        ios=X["device"] == "ios", trial=X["plan"].isin(["free"]) & (X["visits"] < 4), spend=X["spend"].fillna(0)
    )
    return X, (y == "churn").to_numpy()


def one_class():
    """flagged()'s numbers, every row labelled "stay": a classifier fitted on
    one class predicts it for every row."""
    X, y = flagged()
    return X[["tier", "age", "spend", "visits"]], np.full(len(y), "stay", dtype=object)


def flagged_two():
    """flagged() with a second boolean target: whether they visit often."""
    X, y = flagged()
    return X, np.column_stack([y, (X["visits"] > 4).to_numpy()])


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


def tagged_dicts(n=300, seed=24):
    """dicts() with a "tags" key holding lists of strings (0.22): repeats,
    an empty list, a single string (a list of one to scikit-learn), or left
    out."""
    rng = np.random.default_rng(seed)
    X, y = dicts(n, seed)
    tags = ["new", "sale", "gift", "bulk", "promo"]
    for i, row in enumerate(X):
        u = rng.random()
        if u < 0.15:
            continue
        if u < 0.25:
            row["tags"] = str(rng.choice(tags))
        else:
            row["tags"] = [str(t) for t in rng.choice(tags, int(rng.integers(0, 4)))]
        y[i] ^= int("sale" in row["tags"])
    return X, y


def unseen_tags(X):
    """Rows with unknown and repeated tags, an empty list, None and no tags."""
    return np.array([{"city": "rome", "age": 30.0, "tags": ["unknown", "sale", "sale"]}, {"age": 50.0, "tags": []},
                     {"city": "paris", "tags": None}, {"tags": ("gift", "promo", "gift")}, {}], dtype=object)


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


def accented_text(X):
    """unseen_text(), and texts that accent stripping changes: the training
    words with and without their accents, combining accents, compatibility
    forms, Hangul and Greek."""
    rows = list(unseen_text(np.array([""], dtype=object))) + [
        "REMBOURSÉ remboursé rembourse", "Rückerstattung ruckerstattung", "cafe\u0301 café cafe", "naïve naive",
        "ﬁne Ångström ǅ", "한국어 배송", "ΕΠΙΣΤΡΟΦΉ ἐπιστροφή", "Ⅻ ① ｶﾌｪ", "\u0301\u0302 alone"]
    return np.array(rows, dtype=object)


def spaced_text(X):
    """unseen_text(), and texts whose whitespace the character analyzers
    collapse (a run of two or more becomes one space; a lone tab or newline
    stays): leading, trailing, mixed and only whitespace."""
    rows = list(unseen_text(np.array([""], dtype=object))) + [
        "  refund   my\t\torder  ", "where\nis\u3000\u3000it", "\t", "a", "ab cd", "x\u2028\u2028y z"]
    return np.array(rows, dtype=object)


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
    if scores is not None and len(getattr(model, "classes_", ())) == 1:
        scores = None  # fitted on one class: predict gives it whatever the scores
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


# The churn data's ColumnTransformer: imputed and one-hot categories, scaled numbers.
def churn_columns(scaler=None):
    return make_column_transformer(
        (
            make_pipeline(SimpleImputer(strategy="constant", fill_value="none"), OneHotEncoder(handle_unknown="ignore")),
            ["plan", "region", "device"],
        ),
        (OneHotEncoder(), ["tier"]),
        (make_pipeline(SimpleImputer(strategy="median"), scaler or StandardScaler()), ["age", "spend", "visits"]),
    )


# Sample rows for the neighbour-based transforms and models.
def nudged(X):
    # Rows near the training points but on none.
    return X.iloc[::4] * 1.02 + X.std() * 0.05

# Only these: a training row is its own neighbour, at a distance
# scikit-learn's BLAS leaves a little above 0, which the checks that
# don't skip unsettled rows would see.
nudged.replaces_sample = True

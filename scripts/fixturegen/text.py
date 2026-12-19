"""Text vectorizers, FeatureHasher, and sparse rows into dense steps."""

from sklearn.ensemble import RandomForestClassifier
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction import DictVectorizer, FeatureHasher
from sklearn.feature_extraction.text import (
    CountVectorizer, HashingVectorizer, TfidfTransformer, TfidfVectorizer,
)
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.naive_bayes import BernoulliNB, ComplementNB, MultinomialNB
from sklearn.pipeline import make_pipeline, make_union
from sklearn.preprocessing import (
    Binarizer, MaxAbsScaler, OneHotEncoder, PolynomialFeatures, RobustScaler, StandardScaler,
)
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

from .data import (
    dicts, messages, messages_frame, pair_rows, sparse_counts, tags_frame, token_lists, unseen_dicts,
    accented_text, spaced_text, unseen_dicts_with_nan, unseen_pairs, unseen_text, unseen_tokens,
)


def add_fixtures(add):
    """Text vectorizers, FeatureHasher, and sparse rows into dense steps."""
    # 0.22: float32 output (dtype=np.float32), held to float32's precision.
    import numpy as np
    f32 = dict(dtype=np.float32)
    add("tfidf_float32_transform", TfidfVectorizer(sublinear_tf=True, **f32), messages(), extra=unseen_text)
    add("tfidf_float32_logistic", make_pipeline(TfidfVectorizer(**f32), LogisticRegression(max_iter=1000)),
        messages(), extra=unseen_text)
    add("count_float32_nb", make_pipeline(CountVectorizer(**f32), MultinomialNB()), messages(), extra=unseen_text)
    add("hashing_float32_transform", HashingVectorizer(n_features=2**8, **f32), messages(), extra=unseen_text)
    add("tfidf_float32_l1_transform", TfidfVectorizer(norm="l1", **f32), messages(), extra=unseen_text)
    add("count_float32_tfidf_transformer", make_pipeline(CountVectorizer(**f32), TfidfTransformer(norm="l1")),
        messages(), extra=unseen_text)
    add("feature_hasher_float32", FeatureHasher(n_features=2**4, input_type="pair", **f32), pair_rows(),
        extra=unseen_pairs)
    add("dict_vectorizer_float32", DictVectorizer(sparse=False, **f32), dicts(seed=26), extra=unseen_dicts)
    add("dict_vectorizer_float32_logistic",
        make_pipeline(DictVectorizer(**f32), StandardScaler(with_mean=False), LogisticRegression(max_iter=2000)),
        dicts(seed=27), extra=unseen_dicts)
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
    # 0.22: character n-grams, of the whole text (char) or of each word padded
    # with spaces (char_wb), after lowercasing; runs of whitespace collapse.
    add("count_char_transform", CountVectorizer(analyzer="char", ngram_range=(1, 3)), messages(), extra=spaced_text)
    add("count_char_wb_transform", CountVectorizer(analyzer="char_wb", ngram_range=(2, 4)), messages(),
        extra=spaced_text)
    add("tfidf_char_wb_logistic",
        make_pipeline(TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True),
                      LogisticRegression(max_iter=2000)),
        messages(), extra=spaced_text)
    add("tfidf_char_cased_nb",
        make_pipeline(TfidfVectorizer(analyzer="char", ngram_range=(3, 3), lowercase=False, min_df=2),
                      MultinomialNB()),
        messages(), extra=spaced_text)
    # 0.22: strip_accents after lowercasing, "unicode" (NFKD without its
    # combining characters) or "ascii" (NFKD's ASCII characters), with words
    # and with characters.
    add("count_strip_unicode_logistic",
        make_pipeline(CountVectorizer(strip_accents="unicode"), LogisticRegression(max_iter=1000)), messages(),
        extra=accented_text)
    add("tfidf_strip_ascii_transform", TfidfVectorizer(strip_accents="ascii", ngram_range=(1, 2)), messages(),
        extra=accented_text)
    add("count_char_wb_strip_unicode_transform",
        CountVectorizer(analyzer="char_wb", strip_accents="unicode", ngram_range=(2, 3)), messages(),
        extra=accented_text)
    add("hashing_strip_ascii_nb",
        make_pipeline(HashingVectorizer(strip_accents="ascii", alternate_sign=False, n_features=2**10),
                      MultinomialNB()),
        messages(), extra=accented_text)
    # 0.22: other token patterns, a subset of re (TokenPattern in cpp/Text.h):
    # whitespace-separated tokens, letters only, words with punctuation as
    # tokens of their own, hashtags.
    add("count_pattern_nonspace_transform", CountVectorizer(token_pattern=r"\S+", lowercase=False), messages(),
        extra=spaced_text)
    add("tfidf_pattern_letters_logistic",
        make_pipeline(TfidfVectorizer(token_pattern=r"(?u)\b[^\d\W]{2,}\b", ngram_range=(1, 2)),
                      LogisticRegression(max_iter=1000)),
        messages(), extra=accented_text)
    add("count_pattern_punctuation_nb",
        make_pipeline(CountVectorizer(token_pattern=r"\w+|[^\w\s]"), MultinomialNB()), messages(), extra=spaced_text)
    add("hashing_pattern_tags_transform",
        HashingVectorizer(token_pattern=r"[#@]?\w+'?\w*", n_features=2**8, strip_accents="ascii"), messages(),
        extra=spaced_text)
    # 0.22: groups (one capturing: the token is its text), lookarounds,
    # anchors and lazy repeats.
    add("count_pattern_group_transform", CountVectorizer(token_pattern=r"(?u)\b(\w\w+)(?:'s)?\b"), messages(),
        extra=spaced_text)
    add("tfidf_pattern_lookaround_logistic",
        make_pipeline(TfidfVectorizer(token_pattern=r"(?<![\d.])\b[a-z]+(?:-[a-z]+)*\b(?!')", ngram_range=(1, 2)),
                      LogisticRegression(max_iter=1000)),
        messages(), extra=spaced_text)
    add("count_pattern_lazy_nb",
        make_pipeline(CountVectorizer(token_pattern=r"^\w+|\w{2,}?(?=\W|$)|[!?]"), MultinomialNB()), messages(),
        extra=spaced_text)
    add("hashing_pattern_named_group_transform",
        HashingVectorizer(token_pattern=r"(?:#|@)?(?P<tag>\w\w+)",
                          n_features=2**8), messages(), extra=spaced_text)
    add("hashing_char_wb_svc",
        make_pipeline(HashingVectorizer(analyzer="char_wb", ngram_range=(1, 3), n_features=2**10),
                      LinearSVC(random_state=0)),
        messages(), extra=spaced_text)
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

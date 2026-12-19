"""What each input column of a model holds (`input_kinds`, `input_categories`, `dict_keys`): numbers,
categories, text, dicts or hashed samples, read from the first steps."""

import numpy as np
from ..errors import ExportError
from ._base import _category_value, _column_kind, _is_nan
from .catboost import CATBOOST, catboost_categorical
from .ensembles import ENSEMBLES, ensemble_members
from .pipelines import _column_transformer_branches, _feature_union_branches, flatten
from .preprocessing import SELECTORS, selector_support
from .text import VECTORIZERS


# ---------------------------------------------------------------------------
# Input kinds: what each input column of a step holds. The first step that
# reads a column decides the type of the input feature ("number",
# "category", or "unused" for a column a ColumnTransformer drops).
# ---------------------------------------------------------------------------


def dict_keys(step):
    """A fitted DictVectorizer's keys, as the model's input features: (keys,
    kinds, categories, columns), with columns (key index, string or None)
    per output column. A feature name holding the separator is a key's
    string ("key=value", split at the first separator); any other is a key's
    number. scikit-learn writes both the same way, so a key that holds the
    separator can't be told apart and is refused where it shows."""
    sep = step.separator
    if not isinstance(sep, str) or not sep:
        raise ExportError("DictVectorizer.separator must be a non-empty string", reason="invalid")
    if np.dtype(step.dtype) != np.float64:
        raise ExportError(
            f"DictVectorizer(dtype={np.dtype(step.dtype).name}) is not supported: the runtime writes float64 (use the "
            "default dtype)", reason="not_yet"
        )
    by_column = sorted(step.vocabulary_.items(), key=lambda kv: kv[1])
    if [c for _, c in by_column] != list(range(len(by_column))):
        raise ExportError("DictVectorizer.vocabulary_ doesn't number its columns 0 to n - 1", reason="invalid")
    keys, kinds, categories, columns, index = [], [], [], [], {}
    for name, _ in by_column:
        if not isinstance(name, str):
            raise ExportError(
                f"DictVectorizer key {name!r} is not a string; the runtime's rows are keyed by strings",
                reason="limit",
            )
        key, value = (name.split(sep, 1) + [None])[:2] if sep in name else (name, None)
        kind = "number" if value is None else "category"
        if key not in index:
            index[key] = len(keys)
            keys.append(key)
            kinds.append(kind)
            categories.append([])
        k = index[key]
        if kinds[k] != kind:
            raise ExportError(
                f"DictVectorizer key {key!r} held numbers and strings in fitting; the runtime takes one type per key "
                f"(or the key holds the separator {sep!r})", reason="limit"
            )
        if value is not None:
            categories[k].append(value)
        columns.append((k, value))
    return keys, kinds, categories, columns


def input_kinds(step, after=()):
    """The kinds of `step`'s input columns, or None to read them all as numbers.
    `after` is the steps that follow it, which decide what a column a
    ColumnTransformer passes through holds."""
    name = type(step).__name__
    if name in VECTORIZERS:
        return ["text"]
    if name == "FeatureHasher":
        return ["hashed"]
    if name == "DictVectorizer":
        return dict_keys(step)[1]
    if name in CATBOOST:
        # A categorical feature is a string in the app: CatBoost hashes its
        # text (a whole number as its digits).
        categorical = set(catboost_categorical(step))
        if not categorical:
            return None
        return ["category" if j in categorical else "number" for j in range(len(step.feature_names_))]
    if name in ("OneHotEncoder", "OrdinalEncoder", "TargetEncoder"):
        return [_column_kind(c, f"{name}.categories_[{j}]") for j, c in enumerate(step.categories_)]
    if name == "MissingIndicator":
        # A string missing value (0.22): its columns hold strings. With NaN
        # it reads either ("either"): another branch reading the column
        # decides, numbers when none does.
        return ["category" if isinstance(step.missing_values, str) else "either"] * step.n_features_in_
    if name == "SimpleImputer":
        stats = np.asarray(step.statistics_)
        if stats.dtype != object:
            return None
        return [_column_kind([v], f"SimpleImputer.statistics_[{j}]") for j, v in enumerate(stats)]
    if name in SELECTORS:
        # A leading selector's dropped columns are left out of the file, so
        # an app needn't supply them.
        kinds = ["unused"] * step.n_features_in_
        for c in selector_support(step):
            kinds[c] = "number"
        return kinds
    if name in ENSEMBLES:
        # Every member reads every column; a column is a category if any
        # member's first step reads it as one.
        if not hasattr(step, "n_features_in_"):
            return None  # members that don't record it (IsotonicRegression): the export says so
        kinds = ["number"] * step.n_features_in_
        for _, member in ensemble_members(step):
            steps = flatten(member)
            inner = input_kinds(steps[0]) if steps else None
            for j, k in enumerate(inner or []):
                if k == "category":
                    kinds[j] = "category"
        return kinds
    if name == "FeatureUnion":
        # Every branch reads every column; a column is a category or text
        # if a branch's first step reads it so, and must not be read as
        # another kind by another. A column a branch leaves unused (its
        # ColumnTransformer drops it) says nothing.
        branches = [(b, input_kinds(s[0], s[1:]) if s else None) for b, s in _feature_union_branches(step)]
        if any(inner == ["text"] for _, inner in branches):
            # Text vectorizers (scikit-learn gives this union no
            # n_features_in_): every branch reads the one text column.
            for branch, inner in branches:
                if inner != ["text"]:
                    raise ExportError(
                        f"FeatureUnion: {branch!r} doesn't read text, but other transformers do; the runtime "
                        "takes one type per column", reason="limit"
                    )
            return ["text"]
        read = [None] * step.n_features_in_
        for branch, inner in branches:
            for c in range(step.n_features_in_):
                if inner is not None and inner[c] == "unused":
                    continue
                kind = inner[c] if inner is not None else "number"
                if kind == "either":
                    continue
                if read[c] is not None and read[c][0] != kind:
                    raise ExportError(
                        f"FeatureUnion: column {c} is read as {read[c][0]} by {read[c][1]!r} and as {kind} by "
                        f"{branch!r}; the runtime takes one type per column", reason="limit"
                    )
                read[c] = (kind, branch)
        return [r[0] if r else "number" for r in read]
    if name == "ColumnTransformer":
        # Each column as its branches read it: one that passes it through
        # gives it the kind the next step reads its output column as. Two
        # branches that read one column as different kinds can't both run.
        after = list(after)
        downstream = input_kinds(after[0], after[1:]) if after else None
        read = [None] * step.n_features_in_  # (kind, branch) per column, None where no branch says
        used = [False] * step.n_features_in_
        for branch, steps, columns in _column_transformer_branches(step):
            inner = input_kinds(steps[0], steps[1:]) if steps else None
            start = step.output_indices_[branch].start
            for k, c in enumerate(columns):
                used[c] = True
                if steps:
                    # A selector inside a branch still needs every branch column.
                    kind = inner[k] if inner and inner[k] != "unused" else "number"
                elif downstream and start + k < len(downstream) and downstream[start + k] in ("category", "text"):
                    kind = downstream[start + k]
                else:
                    continue  # passed through to numbers, or to a step that reads anything
                if kind == "either":
                    continue  # a MissingIndicator on NaN: another branch decides
                if read[c] is not None and read[c][0] != kind:
                    column = step.feature_names_in_[c] if hasattr(step, "feature_names_in_") else f"x{c}"
                    raise ExportError(
                        f"ColumnTransformer: column {str(column)!r} is read as {read[c][0]} by {read[c][1]!r} and "
                        f"as {kind} by {branch!r}; the runtime takes one type per column", reason="limit"
                    )
                read[c] = (kind, branch)
        # build_document leaves the unused columns out.
        return [("unused" if not used[c] else read[c][0] if read[c] else "number") for c in range(len(read))]
    pre = getattr(step, "_preprocessor", None)
    if pre is not None:
        return input_kinds(pre)
    return None


def input_categories(steps):
    """The category strings each input column of a chain of `steps` is known
    to take (an encoder's categories_, seen through the steps before it), or
    None per column where there are none. None for the whole chain when no
    encoder reads its columns. The file lists them so an app can offer them,
    as in a picker; the runtime doesn't need them."""
    if not steps:
        return None
    first, rest = steps[0], steps[1:]
    if type(first).__name__ == "DictVectorizer":
        return [cats or None for cats in dict_keys(first)[2]]
    name = type(first).__name__
    if name in ("OneHotEncoder", "OrdinalEncoder", "TargetEncoder"):
        out = []
        for j, cats in enumerate(first.categories_):
            values = [_category_value(c, f"{name}.categories_[{j}]") for c in cats]
            strings = [v for v in values if isinstance(v, str)]
            out.append(strings or None)
        return out
    if name == "SimpleImputer":
        later = input_categories(rest)
        if later is None:
            return None
        # Columns whose statistic is NaN are dropped unless keep_empty_features.
        keep = bool(getattr(first, "keep_empty_features", False))
        out, k = [], 0
        for v in np.asarray(first.statistics_, dtype=object):
            if keep or not _is_nan(v):
                out.append(later[k] if k < len(later) else None)
                k += 1
            else:
                out.append(None)
        return out
    if name in ENSEMBLES:
        out = [None] * first.n_features_in_
        for _, member in ensemble_members(first):
            inner = input_categories(flatten(member))
            for j, cats in enumerate(inner or []):
                if cats and out[j] is None:
                    out[j] = cats
        return out if any(out) else None
    if name == "FeatureUnion":
        if not hasattr(first, "n_features_in_"):
            return None  # text: no categories
        out = [None] * first.n_features_in_
        for _, branch in _feature_union_branches(first):
            for c, cats in enumerate(input_categories(branch) or []):
                if cats and out[c] is None:
                    out[c] = cats
        return out if any(out) else None
    if name == "ColumnTransformer":
        out = [None] * first.n_features_in_
        for _, branch, columns in _column_transformer_branches(first):
            inner = input_categories(branch)
            if inner:
                for k, c in enumerate(columns):
                    out[c] = inner[k]
        return out if any(out) else None
    pre = getattr(first, "_preprocessor", None)
    if pre is not None:
        return input_categories([pre])
    return None

"""Target decoders: a LabelEncoder, LabelBinarizer or MultiLabelBinarizer
passed with a model fitted on the labels they encoded, so the file names the
original labels. They aren't pipeline steps: they turn y into what the model
was fitted on, and the file needs only the way back."""

import numpy as np

from .errors import ExportError


def _labels(values, what):
    out = []
    for v in np.asarray(values).tolist():
        if isinstance(v, bool) or not isinstance(v, (str, int, float)):
            raise ExportError(f"{what} must be strings or numbers (got {v!r})", reason="invalid")
        out.append(v)
    return out


def _relabel(classes, labels, encoded, what):
    """`classes` (a model's classes_, as written) with each `encoded[i]`
    replaced by `labels[i]`, and the mapping."""
    mapping = {}
    for e, label in zip(encoded, labels):
        mapping[e] = label
    missing = [c for c in classes if c not in mapping]
    if missing:
        raise ExportError(
            f"{what}: the model has class {missing[0]!r}, which the encoder doesn't produce",
            reason="invalid",
        )
    return [mapping[c] for c in classes], mapping


def _one(encoder, classes, what):
    """A single output's classes, decoded: (new classes, mapping), or None
    when this encoder names outputs instead (an indicator per class)."""
    name = type(encoder).__name__
    if name == "LabelEncoder":
        labels = _labels(encoder.classes_, f"{what}: LabelEncoder.classes_")
        return _relabel(classes, labels, list(range(len(labels))), what)
    if name == "LabelBinarizer" and len(encoder.classes_) <= 2 and encoder.y_type_ == "binary":
        # One column: neg_label for classes_[0], pos_label for classes_[1].
        labels = _labels(encoder.classes_, f"{what}: LabelBinarizer.classes_")
        return _relabel(classes, labels, [encoder.neg_label, encoder.pos_label], what)
    raise ExportError(
        f"{what}: a {name} that writes a column per class (multiclass or multilabel) names a multilabel model's "
        "outputs; this model has one output", reason="invalid"
    )


def decode(output, sample, encoder):
    """Applies `encoder` to the document's `output` (and `sample`, if any):
    output.classes become the original labels, or for a model fitted on an
    indicator column per label, output.names names each output."""
    if output["task"] != "classification":
        raise ExportError("target_encoder is for classifiers: the model's task is " + output["task"], reason="invalid")
    classes = output["classes"]
    per_output = bool(classes) and isinstance(classes[0], list)
    predict = sample["outputs"].get("predict") if sample is not None else None

    if isinstance(encoder, (list, tuple)):
        if not per_output:
            raise ExportError(
                "target_encoder is a list, but the classifier has one output: pass the encoder itself",
                reason="invalid",
            )
        if len(encoder) != len(classes):
            raise ExportError(
                f"target_encoder lists {len(encoder)} encoders for the classifier's {len(classes)} outputs",
                reason="invalid",
            )
        maps = []
        for k, (enc, cls) in enumerate(zip(encoder, classes)):
            if enc is None:
                maps.append(None)
                continue
            classes[k], mapping = _one(enc, cls, f"target_encoder[{k}]")
            maps.append(mapping)
        if predict is not None:
            for row in predict:
                for k, mapping in enumerate(maps):
                    if mapping is not None:
                        row[k] = mapping[row[k]]
        return

    name = type(encoder).__name__
    if name == "MultiLabelBinarizer" or (name == "LabelBinarizer" and encoder.y_type_ != "binary"):
        # A column per label (or class): the model is multilabel, and each
        # output is that label.
        labels = _labels(encoder.classes_, f"{name}.classes_")
        if not per_output or any(c != [0, 1] for c in classes) or len(classes) != len(labels):
            raise ExportError(
                f"{name} writes a 0/1 column for each of its {len(labels)} classes; the model must be fitted on them "
                "(a multilabel model with that many outputs)", reason="invalid"
            )
        output["names"] = labels
        return
    if per_output:
        raise ExportError(f"a {name} decodes one output; pass a list of encoders, one per output", reason="invalid")
    output["classes"], mapping = _one(encoder, classes, "target_encoder")
    if predict is not None:
        sample["outputs"]["predict"] = [mapping[v] for v in predict]

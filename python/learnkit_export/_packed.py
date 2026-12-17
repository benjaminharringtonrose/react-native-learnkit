"""Packed arrays (schema_version 2): a long list of numbers written as base64
of little-endian values, which the runtime decodes into exactly the numbers
the plain list would have parsed to (cpp/Packed.h, docs/model-format.md).

    {"packed": "f64", "shape": [n], "base64": "..."}        a list
    {"packed": "i32", "shape": [rows, cols], "base64": "..."}  a matrix

Lists of whole numbers that fit in int32 are written as i32, others as f64.
A list holding None (NaN, or a missing category), a bool, or a whole number
past 2**53 (which float64 can't hold) stays as it is, and so does a list
that would come out longer packed: small whole numbers, such as a tree's
node indices, are shorter as JSON. Loading time follows the file's length,
so a packed list is only worth it when it is shorter.
"""

import base64
import json
import numbers

import numpy as np

# Lists shorter than this stay plain: packing saves nothing worth the
# unreadable file.
PACK_MIN = 32

_INT32 = (-(2**31), 2**31 - 1)
_EXACT = 2**53


def _kind(values):
    """'i32' or 'f64' for a list of numbers, or None if it can't be packed."""
    whole = True
    for v in values:
        if isinstance(v, (bool, np.bool_)) or not isinstance(v, numbers.Real):
            return None
        if isinstance(v, numbers.Integral):
            if not _INT32[0] <= v <= _INT32[1]:
                whole = False
                if abs(v) > _EXACT:
                    return None
        else:
            whole = False
    return "i32" if whole else "f64"


def _packed(values, shape, kind, plain):
    """The packed form of `values`, or None if it isn't shorter than `plain`
    (the list as it would be written)."""
    dtype = "<i4" if kind == "i32" else "<f8"
    data = np.asarray(values, dtype=dtype).tobytes()
    packed = {"packed": kind, "shape": shape, "base64": base64.b64encode(data).decode("ascii")}
    plain_length = len(json.dumps(plain, separators=(",", ":"), allow_nan=False))
    return packed if len(packed["base64"]) + 40 < plain_length else None


def _as_matrix(value):
    """A list of equally long lists of numbers, packed; None if it isn't one."""
    if not value or not all(isinstance(row, list) and row for row in value):
        return None
    width = len(value[0])
    if any(len(row) != width for row in value) or len(value) * width < PACK_MIN:
        return None
    kinds = {_kind(row) for row in value}
    if None in kinds:
        return None
    kind = "f64" if "f64" in kinds else "i32"
    return _packed([v for row in value for v in row], [len(value), width], kind, value)


def pack_arrays(value):
    """`value` (the steps, or any part of them) with its long lists of numbers
    packed, and how many it packed. Returns new containers; leaves `value`
    alone."""
    count = 0

    def walk(v):
        nonlocal count
        if isinstance(v, dict):
            return {k: walk(x) for k, x in v.items()}
        if not isinstance(v, list):
            return v
        if len(v) >= PACK_MIN:
            kind = _kind(v)
            packed = _packed(v, [len(v)], kind, v) if kind is not None else None
            if packed is not None:
                count += 1
                return packed
        matrix = _as_matrix(v)
        if matrix is not None:
            count += 1
            return matrix
        return [walk(x) for x in v]

    return walk(value), count

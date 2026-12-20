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


# --- Binary files (.lkb, 0.19) ------------------------------------------------

BINARY_MAGIC = b"LKB1"
# Lists shorter than this stay in the JSON header: each raw array costs a
# small object there, and short lists parse quickly anyway.
RAW_MIN = 16
_RAW_DTYPES = {"i8": "<i1", "i16": "<i2", "i32": "<i4", "f32": "<f4", "f64": "<f8"}


def _raw_kind(values, kind):
    """The narrowest element type that holds `values` exactly."""
    a = np.asarray(values, dtype=np.float64)
    if kind == "i32":
        low, high = a.min(), a.max()
        if -(2**7) <= low and high < 2**7:
            return "i8"
        if -(2**15) <= low and high < 2**15:
            return "i16"
        return "i32"
    with np.errstate(over="ignore"):
        if np.array_equal(a.astype(np.float32).astype(np.float64), a):
            return "f32"
    return "f64"


def to_binary(document: dict) -> bytes:
    """The bytes of a binary model file (.lkb) for `document` (a dict from
    build_document): "LKB1", the JSON header's length (uint32, little-endian),
    the header, zeros to a multiple of 8 bytes, then a buffer that holds the
    steps' lists of numbers in the narrowest type that keeps each exactly
    (int8, int16, int32, float32 or float64). The header is the document with
    each such list replaced by {"raw", "shape", "offset"}. It loads faster
    than JSON: react-native-learnkit 0.19 or later."""
    chunks = []
    size = 0

    def put(values, shape, kind):
        nonlocal size
        raw_kind = _raw_kind(values, kind)
        data = np.asarray(values, dtype=np.float64).astype(_RAW_DTYPES[raw_kind]).tobytes()
        pad = (-size) % 8  # every array starts at a multiple of 8
        chunks.append(b"\0" * pad)
        size += pad
        ref = {"raw": raw_kind, "shape": shape, "offset": size}
        chunks.append(data)
        size += len(data)
        return ref

    def matrix(v):
        if not v or not all(isinstance(row, list) and row for row in v):
            return None
        width = len(v[0])
        if any(len(row) != width for row in v) or len(v) * width < RAW_MIN:
            return None
        kinds = {_kind(row) for row in v}
        if None in kinds:
            return None
        return put([x for row in v for x in row], [len(v), width], "f64" if "f64" in kinds else "i32")

    def walk(v):
        if isinstance(v, dict):
            if "packed" in v:  # a packed array: its values, raw
                values = np.frombuffer(base64.b64decode(v["base64"]), dtype=_RAW_DTYPES[v["packed"]])
                kind = "i32" if v["packed"] == "i32" else "f64"
                return put(values.astype(np.float64).tolist(), list(v["shape"]), kind)
            return {k: walk(x) for k, x in v.items()}
        if not isinstance(v, list):
            return v
        if len(v) >= RAW_MIN:
            kind = _kind(v)
            if kind is not None:
                return put(v, [len(v)], kind)
        m = matrix(v)
        if m is not None:
            return m
        return [walk(x) for x in v]

    header = dict(document)
    header["steps"] = walk(document["steps"])
    if size:
        # Runtimes unpack the steps' arrays from schema_version 2 (packed).
        from ._format import PACKED_SCHEMA_VERSION

        header["schema_version"] = max(header["schema_version"], PACKED_SCHEMA_VERSION)
    text = json.dumps(header, separators=(",", ":"), allow_nan=False).encode("utf-8")
    start = 8 + len(text)
    return b"".join([BINARY_MAGIC, len(text).to_bytes(4, "little"), text, b"\0" * ((-start) % 8), *chunks])

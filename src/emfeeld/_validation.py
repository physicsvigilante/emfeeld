"""Shared strict JSON, numeric, vector, and record-ID validation helpers.

Internal plumbing shared across electrostatic, magnetostatic, Lorentz, and
conductor-image modules. Preserves exact strict-JSON semantics (no bool/string
coercion, no NaN/Inf, no duplicate object keys, no silent subnormal underflow).
"""
from __future__ import annotations

import math
import re

import numpy as np

ID_PATTERN = r"[A-Za-z][A-Za-z0-9_.-]{0,63}"


def float_token(token: str) -> float:
    """Reject non-finite float tokens and nonzero tokens that underflow to 0.0."""
    val = float(token)
    # JSON has already validated the grammar. Inspect the significand rather
    # than parsing an exponent that may exceed even Decimal's range.
    if not math.isfinite(val) or (
        val == 0 and any(c in "123456789" for c in token.lower().partition("e")[0])
    ):
        raise ValueError("JSON number not representable as float64: " + token)
    return val


def no_duplicate_pairs(pairs):
    """JSON object_pairs_hook that refuses duplicate object keys."""
    result = {}
    for k, v in pairs:
        if k in result:
            raise ValueError("duplicate JSON key: " + k)
        result[k] = v
    return result


def contains_raw_bool(value) -> bool:
    """Reject Python/NumPy booleans before NumPy upcasts mixed vectors.

    An existing integer ndarray cannot reveal whether its maker previously
    converted a boolean; this protects direct public probe entry points.
    """
    if isinstance(value, (bool, np.bool_)):
        return True
    if isinstance(value, np.ndarray):
        if value.dtype.kind == "b":
            return True
        if value.dtype.kind == "O":
            return any(contains_raw_bool(item) for item in value.flat)
        return False
    if isinstance(value, (list, tuple)):
        return any(contains_raw_bool(item) for item in value)
    return False


def number(value, name: str) -> float:
    """Validate a finite JSON int/float (never bool or string)."""
    if type(value) not in (int, float):
        raise ValueError(name + " must be a finite JSON number, not bool or string")
    try:
        v = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(name + " is not representable as a number") from exc
    if not math.isfinite(v):
        raise ValueError(name + " must be finite")
    return v


def vec3(value, name: str, limit: float) -> tuple[float, float, float]:
    """Validate a bounded finite 3-vector of JSON numbers."""
    if type(value) not in (list, tuple) or len(value) != 3:
        raise ValueError(name + " must be a three-vector")
    a = tuple(number(x, name) for x in value)
    if any(abs(x) > limit for x in a):
        raise ValueError(name + " outside bounded lesson domain")
    return a


def check_keys(record, required, context: str) -> None:
    """Require that a mapping contains the exact expected key set."""
    if not isinstance(record, dict) or set(record) != set(required):
        raise ValueError(f"{context} requires exactly: {', '.join(required)}")


def records(model: dict, key: str):
    """Yield (id, record) from a required nonempty list with unique valid IDs."""
    items = model[key]
    if not isinstance(items, list) or not items:
        raise ValueError(f"{key} must be a nonempty array")
    seen = set()
    for record in items:
        ident = record.get("id") if isinstance(record, dict) else None
        if not isinstance(ident, str) or not re.fullmatch(ID_PATTERN, ident):
            raise ValueError(f"{key} id must match {ID_PATTERN}")
        if ident in seen:
            raise ValueError(f"duplicate {key} id: {ident}")
        seen.add(ident)
        yield ident, record


def optional_records(model: dict, key: str):
    """Yield (id, record) from an optional list with unique valid IDs."""
    items = model.get(key, [])
    if not isinstance(items, list):
        raise ValueError(f"{key} must be an array")
    seen = set()
    for record in items:
        ident = record.get("id") if isinstance(record, dict) else None
        if not isinstance(ident, str) or not re.fullmatch(ID_PATTERN, ident):
            raise ValueError(f"{key} id must match {ID_PATTERN}")
        if ident in seen:
            raise ValueError(f"duplicate {key} id: {ident}")
        seen.add(ident)
        yield ident, record

"""Strict data-only JSON reader and saved-evidence report writer for verification scripts.

Imports no physics solvers or field evaluators. Uses emfeeld.output_safety only
for the shared saved-evidence preflight before writing verification reports.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
from typing import Any


def _finite_float(token: str) -> float:
    value = float(token)
    significand = token.lower().partition("e")[0]
    if not math.isfinite(value) or (value == 0 and any(c in "123456789" for c in significand)):
        raise ValueError("JSON number not representable as finite float64: " + token)
    return value


def _no_duplicate_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _no_nonfinite_constant(token: str):
    raise ValueError(f"nonfinite JSON token: {token}")


def read_strict_json(path: str | Path) -> Any:
    """Parse UTF-8 JSON with duplicate-key, nonfinite-constant, and float64-range checks."""
    raw = Path(path).read_bytes()
    return json.loads(
        raw.decode("utf-8"),
        object_pairs_hook=_no_duplicate_keys,
        parse_float=_finite_float,
        parse_constant=_no_nonfinite_constant,
    )


def exact_json_equal(actual: Any, expected: Any) -> bool:
    """Recursive equality that never allows Python bool to equal 0/1/0.0/1.0."""
    if isinstance(actual, bool) or isinstance(expected, bool):
        return type(actual) is type(expected) and actual == expected
    if isinstance(actual, (int, float)) and isinstance(expected, (int, float)):
        return actual == expected
    if isinstance(actual, list) and isinstance(expected, list):
        return len(actual) == len(expected) and all(
            exact_json_equal(a, b) for a, b in zip(actual, expected)
        )
    if isinstance(actual, dict) and isinstance(expected, dict):
        return set(actual) == set(expected) and all(
            exact_json_equal(actual[k], expected[k]) for k in actual
        )
    return type(actual) is type(expected) and actual == expected


def protect_report_output(path: str | Path) -> Path:
    """Run shared saved-evidence preflight before writing a verification report."""
    target = Path(path)
    try:
        from emfeeld.output_safety import protect_saved_evidence
    except ImportError:
        src = str(Path(__file__).resolve().parents[1] / "src")
        if src not in sys.path:
            sys.path.insert(0, src)
        from emfeeld.output_safety import protect_saved_evidence
    protect_saved_evidence(target)
    return target


def write_report_json(path: str | Path, data: Any) -> None:
    """Verify saved-evidence safety and write a new JSON report exclusively."""
    target = protect_report_output(path)
    with target.open("x", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, allow_nan=False)
        handle.write("\n")

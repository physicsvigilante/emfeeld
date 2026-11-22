"""Strict data-only JSON reader and saved-evidence report writer for verification scripts.

Never imports the emfeeld package or any physics solver. Loads
src/emfeeld/output_safety.py directly by file path via importlib so the shared
saved-evidence preflight runs without initializing emfeeld.__init__.
"""
from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path
from typing import Any

_SAFETY_MOD = None


def _finite_float(token: str) -> float:
    value = float(token)
    significand = token.lower().partition("e")[0]
    if not math.isfinite(value) or (value == 0 and any(c in "123456789" for c in significand)):
        raise ValueError("JSON number not representable as finite float64: " + token)
    return value


def _finite_int(token: str) -> int:
    value = int(token)
    try:
        as_float = float(value)
    except OverflowError as exc:
        raise ValueError("JSON integer outside finite float64 range: " + token) from exc
    if not math.isfinite(as_float):
        raise ValueError("JSON integer outside finite float64 range: " + token)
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
        parse_int=_finite_int,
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


def _check_finite_number(value: Any, name: str) -> None:
    if type(value) not in (int, float) or not math.isfinite(float(value)):
        raise ValueError(f"{name} must be a finite non-boolean JSON number")


def _check_finite_vector(value: Any, name: str, size: int = 3) -> None:
    if not isinstance(value, list) or len(value) != size:
        raise ValueError(f"{name} must be a length-{size} numeric array")
    for idx, item in enumerate(value):
        _check_finite_number(item, f"{name}[{idx}]")


def validate_scene_numbers(scene: Any) -> None:
    """Reject boolean or nonfinite values in physical numeric positions of a scene dict."""
    if not isinstance(scene, dict):
        raise ValueError("scene must be a JSON object")
    for group in ("sources", "particles"):
        rows = scene.get(group, [])
        if not isinstance(rows, list):
            raise ValueError(f"scene.{group} must be an array")
        for i, row in enumerate(rows):
            if not isinstance(row, dict):
                raise ValueError(f"scene.{group}[{i}] must be an object")
            for key, value in row.items():
                if group == "sources" and key == "type":
                    continue
                label = f"scene.{group}[{i}].{key}"
                if isinstance(value, list):
                    _check_finite_vector(value, label, len(value))
                else:
                    _check_finite_number(value, label)
    if "duration_s" in scene:
        _check_finite_number(scene["duration_s"], "scene.duration_s")
    if "samples" in scene and type(scene["samples"]) is not int:
        raise ValueError("scene.samples must be a non-boolean integer")
    if "bounds_m" in scene:
        _check_finite_vector(scene["bounds_m"], "scene.bounds_m", 6)


_NUMERIC_OBS_FIELDS = (
    "position_m", "from_m", "to_m", "test_charge_C", "test_mass_kg",
    "sample_index", "time_s", "max_time_error_s", "max_step_s",
    "min_normal_speed_m_s", "min_radial_speed_m_s",
    "min_distance_m", "min_radial_acceleration_m_s2",
)


def _check_numeric_value(value: Any, name: str) -> None:
    if isinstance(value, list):
        for idx, item in enumerate(value):
            _check_numeric_value(item, f"{name}[{idx}]")
    else:
        _check_finite_number(value, name)


def validate_packet_and_result_numbers(packet: Any, report: Any) -> None:
    """Validate scene, observation request, and result numeric fields against bool/nonfinite values."""
    if not isinstance(packet, dict) or not isinstance(report, dict):
        raise ValueError("packet and report must be JSON objects")
    if not exact_json_equal(report.get("input"), packet):
        raise AssertionError("native report input disagrees with retained packet")
    validate_scene_numbers(packet.get("scene"))
    obs_list = packet.get("observations", [])
    if not isinstance(obs_list, list):
        raise ValueError("packet.observations must be an array")
    for i, req in enumerate(obs_list):
        if not isinstance(req, dict):
            raise ValueError(f"packet.observations[{i}] must be an object")
        for key in _NUMERIC_OBS_FIELDS:
            if key in req:
                _check_numeric_value(req[key], f"packet.observations[{i}].{key}")
    res_list = report.get("results", [])
    if not isinstance(res_list, list):
        raise ValueError("report.results must be an array")
    for i, row in enumerate(res_list):
        if not isinstance(row, dict):
            raise ValueError(f"report.results[{i}] must be an object")
        for key in ("position_m", "from_m", "to_m", "time_s", "sample_index", "test_charge_C", "test_mass_kg"):
            if key in row and row[key] is not None:
                _check_numeric_value(row[key], f"report.results[{i}].{key}")
        if row.get("status") == "ok" and "value" in row and row["value"] is not None:
            _check_numeric_value(row["value"], f"report.results[{i}].value")


def protect_report_output(path: str | Path) -> Path:
    """Run shared saved-evidence preflight without importing the emfeeld package."""
    global _SAFETY_MOD
    target = Path(path)
    if _SAFETY_MOD is None:
        safety_path = Path(__file__).resolve().parents[1] / "src" / "emfeeld" / "output_safety.py"
        spec = importlib.util.spec_from_file_location("_emfeeld_output_safety_standalone", safety_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _SAFETY_MOD = mod
    _SAFETY_MOD.protect_saved_evidence(target)
    return target


def write_report_json(path: str | Path, data: Any) -> None:
    """Verify saved-evidence safety and write a new JSON report exclusively."""
    target = protect_report_output(path)
    with target.open("x", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, allow_nan=False)
        handle.write("\n")

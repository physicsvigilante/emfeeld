"""Renderer-neutral presentation data for Lorentz-motion trajectories.

Pure Python + NumPy only (no PyVista/VTK imports and no ODE solving).
Consumes a saved `lorentz_motion` report dict/file (and optional hash-verified
source model for schematic source cues) and prepares immutable display data.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from .wire_magnetism import _float_token, _no_duplicate_pairs

PALETTE = (
    "#1f77b4",
    "#d62728",
    "#2ca02c",
    "#9467bd",
    "#ff7f0e",
    "#17becf",
    "#8c564b",
    "#e377c2",
)
VALID_ROW_STATUSES = ("ok", "domain_error", "nonrelativistic_error", "numerical_error")


@dataclass(frozen=True)
class TrajectoryVisual:
    id: str
    mass_kg: float
    charge_C: float
    positions_m: np.ndarray
    velocities_m_s: np.ndarray
    kinetic_J: np.ndarray
    potential_J: np.ndarray
    max_speed_over_c: float | None
    normalized_energy_drift: float | None
    color: str
    marker_radius_m: float


@dataclass(frozen=True)
class FailedTrajectoryNote:
    id: str
    status: str
    reason: str


@dataclass(frozen=True)
class SchematicSource:
    domain: str
    id: str
    kind: str
    origin_m: tuple[float, float, float] | None = None
    end_m: tuple[float, float, float] | None = None
    direction: tuple[float, float, float] | None = None
    radius_m: float | None = None
    magnitude: float | None = None
    signed_strength: float | None = None


@dataclass(frozen=True)
class LorentzFrame:
    index: int
    time_s: float
    positions_m: tuple[tuple[float, float, float], ...]
    speeds_m_s: tuple[float, ...]
    kinetic_J: tuple[float, ...]
    potential_J: tuple[float, ...]


@dataclass(frozen=True)
class LorentzPresentation:
    title: str
    source_mode: str
    report_status: str
    input_sha256: str
    time_s: np.ndarray
    duration_s: float
    samples: int
    bounds_m: tuple[float, float, float, float, float, float]
    trajectories: tuple[TrajectoryVisual, ...]
    failed_trajectories: tuple[FailedTrajectoryNote, ...]
    sources: tuple[SchematicSource, ...]
    assumptions: str

    def frame(self, index: int) -> LorentzFrame:
        if type(index) is not int or not 0 <= index < self.samples:
            raise ValueError(f"frame index must be an integer in 0..{self.samples - 1}")
        positions = tuple(tuple(float(c) for c in tr.positions_m[index]) for tr in self.trajectories)
        speeds = tuple(float(np.linalg.norm(tr.velocities_m_s[index])) for tr in self.trajectories)
        kinetics = tuple(float(tr.kinetic_J[index]) for tr in self.trajectories)
        potentials = tuple(float(tr.potential_J[index]) for tr in self.trajectories)
        return LorentzFrame(
            index=index,
            time_s=float(self.time_s[index]),
            positions_m=positions,
            speeds_m_s=speeds,
            kinetic_J=kinetics,
            potential_J=potentials,
        )


def parse_strict_json(raw: bytes) -> dict:
    obj = json.loads(
        raw.decode("utf-8"),
        object_pairs_hook=_no_duplicate_pairs,
        parse_float=_float_token,
        parse_constant=_float_token,
    )
    if not isinstance(obj, dict):
        raise ValueError("JSON document must be an object")
    return obj


def _finite_number(value, name: str) -> float:
    if type(value) not in (int, float):
        raise ValueError(f"{name} must be a finite JSON number")
    try:
        v = float(value)
    except (OverflowError, ValueError) as exc:
        raise ValueError(f"{name} must fit a finite float64 value") from exc
    if not math.isfinite(v):
        raise ValueError(f"{name} must be finite")
    return v


def _optional_finite_number(value, name: str) -> float | None:
    if value is None:
        return None
    return _finite_number(value, name)


def _finite_array(value, shape_tail, name: str) -> np.ndarray:
    if type(value) is not list or not value:
        raise ValueError(f"{name} must be a nonempty array")
    if shape_tail is None:
        cleaned = [_finite_number(item, f"{name}[{i}]") for i, item in enumerate(value)]
        arr = np.asarray(cleaned, dtype=float)
    else:
        cleaned = []
        for i, row in enumerate(value):
            if type(row) is not list or len(row) != shape_tail:
                raise ValueError(f"{name}[{i}] must be a length-{shape_tail} array")
            cleaned.append([_finite_number(c, f"{name}[{i}][{j}]") for j, c in enumerate(row)])
        arr = np.asarray(cleaned, dtype=float)
    arr.flags.writeable = False
    return arr


def _normalize(vec) -> tuple[tuple[float, float, float] | None, float]:
    arr = tuple(_finite_number(c, "vector component") for c in vec)
    mag = math.hypot(*arr)
    if not math.isfinite(mag) or mag == 0.0:
        return None, 0.0
    return tuple(c / mag for c in arr), mag


def _req_vec3(rec, key):
    val = rec.get(key)
    if type(val) not in (list, tuple) or len(val) != 3:
        raise ValueError(f"{key} must be a three-vector")
    return tuple(_finite_number(c, key) for c in val)


def _opt_vec3(rec, key, default: tuple[float, float, float]):
    if key not in rec:
        return default
    return _req_vec3(rec, key)


def _extract_sources(source_model: dict | None) -> tuple[SchematicSource, ...]:
    if source_model is None:
        return ()
    if not isinstance(source_model, dict):
        raise ValueError("source_model must be a JSON object")
    if source_model.get("model_version") != 1 or source_model.get("kind") != "lorentz_motion":
        raise ValueError("source_model must be a lorentz_motion model_version 1 document")
    mag_list = source_model.get("magnetic_sources")
    elec_list = source_model.get("electric_sources")
    if not isinstance(mag_list, list) or not isinstance(elec_list, list):
        raise ValueError("source_model must contain magnetic_sources and electric_sources arrays")
    out: list[SchematicSource] = []
    for rec in mag_list:
        if not isinstance(rec, dict):
            raise ValueError("magnetic_sources entry must be an object")
        kind = rec.get("type")
        ident = str(rec.get("id", ""))
        if kind == "infinite_straight_wire":
            origin = _req_vec3(rec, "origin_m")
            direction, _ = _normalize(_req_vec3(rec, "axis_direction"))
            current = _finite_number(rec.get("current_A"), "current_A")
            out.append(
                SchematicSource(
                    domain="magnetic",
                    id=ident,
                    kind=kind,
                    origin_m=origin,
                    direction=direction,
                    signed_strength=current,
                )
            )
        elif kind == "finite_straight_wire_segment":
            start = _req_vec3(rec, "start_m")
            end = _req_vec3(rec, "end_m")
            diff = tuple(b - a for a, b in zip(start, end))
            direction, length = _normalize(diff)
            if direction is None or length == 0.0:
                raise ValueError("finite_straight_wire_segment endpoints must be distinct")
            current = _finite_number(rec.get("current_A"), "current_A")
            out.append(
                SchematicSource(
                    domain="magnetic",
                    id=ident,
                    kind=kind,
                    origin_m=start,
                    end_m=end,
                    direction=direction,
                    signed_strength=current,
                )
            )
        elif kind == "circular_current_loop":
            center = _req_vec3(rec, "center_m")
            normal, n_len = _normalize(_req_vec3(rec, "normal"))
            if normal is None or n_len == 0.0:
                raise ValueError("circular_current_loop normal must be nonzero")
            radius = _finite_number(rec.get("radius_m"), "radius_m")
            if radius <= 0.0:
                raise ValueError("circular_current_loop radius_m must be positive")
            current = _finite_number(rec.get("current_A"), "current_A")
            out.append(
                SchematicSource(
                    domain="magnetic",
                    id=ident,
                    kind=kind,
                    origin_m=center,
                    direction=normal,
                    radius_m=radius,
                    signed_strength=current,
                )
            )
        elif kind == "uniform_magnetic_field":
            direction, mag = _normalize(_req_vec3(rec, "B_T"))
            out.append(
                SchematicSource(
                    domain="magnetic",
                    id=ident,
                    kind=kind,
                    direction=direction,
                    magnitude=mag,
                )
            )
    for rec in elec_list:
        if not isinstance(rec, dict):
            raise ValueError("electric_sources entry must be an object")
        kind = rec.get("type")
        ident = str(rec.get("id", ""))
        if kind == "uniform":
            direction, mag = _normalize(_req_vec3(rec, "field_N_C"))
            out.append(
                SchematicSource(
                    domain="electric",
                    id=ident,
                    kind=kind,
                    direction=direction,
                    magnitude=mag,
                )
            )
        elif kind == "point":
            origin = _opt_vec3(rec, "center_m", (0.0, 0.0, 0.0))
            out.append(SchematicSource(domain="electric", id=ident, kind=kind, origin_m=origin))
        elif kind == "solid_sphere":
            origin = _opt_vec3(rec, "center_m", (0.0, 0.0, 0.0))
            radius = _finite_number(rec.get("radius_m"), "radius_m")
            if radius <= 0:
                raise ValueError("solid_sphere radius_m must be positive")
            out.append(SchematicSource(domain="electric", id=ident, kind=kind, origin_m=origin, radius_m=radius))
        elif kind == "line":
            origin = _opt_vec3(rec, "center_m", (0.0, 0.0, 0.0))
            direction, _ = _normalize(_opt_vec3(rec, "direction", (0.0, 0.0, 1.0)))
            out.append(
                SchematicSource(domain="electric", id=ident, kind=kind, origin_m=origin, direction=direction)
            )
    return tuple(out)


def _source_framing_points(sources: tuple[SchematicSource, ...]) -> list[np.ndarray]:
    points: list[np.ndarray] = []
    for src in sources:
        if src.kind == "finite_straight_wire_segment" and src.origin_m is not None and src.end_m is not None:
            points.append(np.asarray([src.origin_m, src.end_m], dtype=float))
        elif (
            src.kind == "circular_current_loop"
            and src.origin_m is not None
            and src.direction is not None
            and src.radius_m is not None
        ):
            o = np.asarray(src.origin_m, dtype=float)
            n = np.asarray(src.direction, dtype=float)
            ref = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
            u = np.cross(n, ref)
            u = u / np.linalg.norm(u)
            v = np.cross(n, u)
            r = float(src.radius_m)
            points.append(np.asarray([o + r * u, o - r * u, o + r * v, o - r * v], dtype=float))
        elif src.domain == "electric" and src.kind == "point" and src.origin_m is not None:
            points.append(np.asarray([src.origin_m], dtype=float))
        elif (
            src.domain == "electric"
            and src.kind == "solid_sphere"
            and src.origin_m is not None
            and src.radius_m is not None
        ):
            o = np.asarray(src.origin_m, dtype=float)
            r = float(src.radius_m)
            points.append(np.asarray([o - r, o + r], dtype=float))
    return points


def _compute_bounds(
    position_arrays: list[np.ndarray],
    sources: tuple[SchematicSource, ...] = (),
) -> tuple[tuple[float, float, float, float, float, float], float]:
    all_arrays = list(position_arrays) + _source_framing_points(sources)
    stacked = np.vstack(all_arrays)
    lo = np.min(stacked, axis=0)
    hi = np.max(stacked, axis=0)
    spans = hi - lo
    max_span = float(np.max(spans))
    base_pad = max(0.12 * max_span, 0.5) if max_span > 0 else 1.0
    bounds = []
    for axis in range(3):
        if spans[axis] > 0:
            pad = max(0.1 * float(spans[axis]), 0.05 * base_pad)
        else:
            pad = 0.5 * base_pad
        bounds.extend([float(lo[axis] - pad), float(hi[axis] + pad)])
    overall_span = max(bounds[1] - bounds[0], bounds[3] - bounds[2], bounds[5] - bounds[4])
    return tuple(bounds), float(overall_span)


def prepare_from_report(
    report: dict,
    *,
    source_model: dict | None = None,
    source_model_raw: bytes | None = None,
    source_mode: str = "recorded",
    title: str = "Lorentz Motion V1",
) -> LorentzPresentation:
    """Validate a saved/evaluated lorentz_motion report and build display data without solving."""
    if not isinstance(report, dict):
        raise ValueError("lorentz_motion report must be a JSON object")
    if type(report.get("report_version")) is not int or report.get("report_version") != 1:
        raise ValueError("unsupported lorentz_motion report_version")
    if report.get("kind") != "lorentz_motion":
        raise ValueError("expected report kind lorentz_motion")

    input_sha = report.get("input_sha256")
    if not isinstance(input_sha, str) or len(input_sha) != 64:
        raise ValueError("report missing valid input_sha256")

    if source_model_raw is not None:
        actual_sha = hashlib.sha256(source_model_raw).hexdigest()
        if actual_sha != input_sha:
            raise ValueError("supplied --model file SHA-256 does not match report input_sha256")
        if source_model is None:
            source_model = parse_strict_json(source_model_raw)

    raw_rows = report.get("trajectories")
    if not isinstance(raw_rows, list) or not raw_rows:
        raise ValueError("report trajectories must be a nonempty array")

    seen_ids = set()
    ok_rows = []
    failed: list[FailedTrajectoryNote] = []
    for row in raw_rows:
        if not isinstance(row, dict):
            raise ValueError("trajectory entry must be an object")
        ident = row.get("id")
        if not isinstance(ident, str) or not ident or ident in seen_ids:
            raise ValueError(f"invalid or duplicate trajectory id: {ident!r}")
        seen_ids.add(ident)
        status = row.get("status")
        if status not in VALID_ROW_STATUSES:
            raise ValueError(f"unsupported trajectory status in {ident}: {status!r}")
        if status == "ok":
            ok_rows.append(row)
        else:
            failed.append(FailedTrajectoryNote(id=ident, status=status, reason=str(row.get("reason", ""))))

    expected_status = "ok" if len(ok_rows) == len(raw_rows) else ("partial" if ok_rows else "failed")
    report_status = report.get("status")
    if report_status != expected_status:
        raise ValueError(f"inconsistent report status {report_status!r}; expected {expected_status!r}")
    if not ok_rows:
        raise ValueError("recorded lorentz_motion report has no successful trajectories to display")

    ref_time = None
    parsed_ok = []
    for row in ok_rows:
        ident = row["id"]
        t = _finite_array(row.get("time_s"), None, f"{ident}.time_s")
        if len(t) < 2 or t[0] != 0.0 or np.any(np.diff(t) <= 0):
            raise ValueError(f"{ident}.time_s must start at 0.0 with at least two strictly increasing values")
        if ref_time is None:
            ref_time = t
        elif not np.array_equal(t, ref_time):
            raise ValueError(f"{ident}.time_s does not match other saved trajectories")
        pos = _finite_array(row.get("position_m"), 3, f"{ident}.position_m")
        vel = _finite_array(row.get("velocity_m_s"), 3, f"{ident}.velocity_m_s")
        kin = _finite_array(row.get("kinetic_J"), None, f"{ident}.kinetic_J")
        pot = _finite_array(row.get("potential_J"), None, f"{ident}.potential_J")
        n = len(t)
        if len(pos) != n or len(vel) != n or len(kin) != n or len(pot) != n:
            raise ValueError(f"{ident} trajectory arrays have mismatched lengths")
        if np.any(kin < 0):
            raise ValueError(f"{ident}.kinetic_J contains negative values")
        mass_kg = _finite_number(row.get("mass_kg"), f"{ident}.mass_kg")
        if mass_kg <= 0:
            raise ValueError(f"{ident}.mass_kg must be positive")
        charge_C = _finite_number(row.get("charge_C"), f"{ident}.charge_C")
        max_beta = _optional_finite_number(row.get("max_speed_over_c"), f"{ident}.max_speed_over_c")
        norm_drift = _optional_finite_number(row.get("normalized_energy_drift"), f"{ident}.normalized_energy_drift")
        parsed_ok.append((ident, mass_kg, charge_C, pos, vel, kin, pot, max_beta, norm_drift))

    sources = _extract_sources(source_model)
    bounds_m, span = _compute_bounds([item[3] for item in parsed_ok], sources)
    marker_radius = 0.022 * span
    visuals = tuple(
        TrajectoryVisual(
            id=ident,
            mass_kg=mass_kg,
            charge_C=charge_C,
            positions_m=pos,
            velocities_m_s=vel,
            kinetic_J=kin,
            potential_J=pot,
            max_speed_over_c=max_beta,
            normalized_energy_drift=norm_drift,
            color=PALETTE[idx % len(PALETTE)],
            marker_radius_m=marker_radius,
        )
        for idx, (ident, mass_kg, charge_C, pos, vel, kin, pot, max_beta, norm_drift) in enumerate(parsed_ok)
    )
    duration_s = float(ref_time[-1] - ref_time[0])
    if not math.isfinite(duration_s) or duration_s <= 0:
        raise ValueError("trajectory time span must be finite and positive")

    return LorentzPresentation(
        title=title,
        source_mode=source_mode,
        report_status=report_status,
        input_sha256=input_sha,
        time_s=ref_time,
        duration_s=duration_s,
        samples=len(ref_time),
        bounds_m=bounds_m,
        trajectories=visuals,
        failed_trajectories=tuple(failed),
        sources=sources,
        assumptions=str(report.get("assumptions", "")),
    )


def load_recorded_report(report_path: Path, *, model_path: Path | None = None) -> LorentzPresentation:
    """Load a saved lorentz_motion report JSON for read-only display without solving."""
    raw_report = Path(report_path).read_bytes()
    report = parse_strict_json(raw_report)
    model_raw = Path(model_path).read_bytes() if model_path is not None else None
    return prepare_from_report(
        report,
        source_model_raw=model_raw,
        source_mode="recorded",
        title=f"Lorentz Motion (recorded) — {Path(report_path).name}",
    )

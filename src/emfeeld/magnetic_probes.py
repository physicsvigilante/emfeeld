"""Static magnetic source composition and point probes, in world coordinates."""
from dataclasses import dataclass
from decimal import Decimal, localcontext
from fractions import Fraction
import hashlib
import json
import math
import re

import numpy as np
from scipy.constants import c, epsilon_0, mu_0

from .fields import DomainError
from .scene import source_from_dict

from .circular_loop_source import CircularCurrentLoop, _dec_to_float_checked as _loop_dec_to_float
from .observations import ID_PATTERN
from .wire_magnetism import InfiniteStraightWire, WireAxisError, _float_token, _no_duplicate_pairs, _number, _vec
from .wire_segment import FiniteStraightWireSegment


@dataclass(frozen=True)
class UniformMagneticField:
    B_T: tuple

    def __post_init__(self):
        object.__setattr__(self, "B_T", _vec(self.B_T, "B_T", math.inf))

    def field_at(self, position_m):
        return self.B_T

    def field_at_decimal(self, exact_point, min_prec: int = 64):
        return tuple(Decimal.from_float(float(x)) for x in self.B_T)


SOURCE_TYPES = {
    "infinite_straight_wire": (InfiniteStraightWire, ("origin_m", "axis_direction", "current_A")),
    "finite_straight_wire_segment": (FiniteStraightWireSegment, ("start_m", "end_m", "current_A")),
    "circular_current_loop": (CircularCurrentLoop, ("center_m", "normal", "radius_m", "current_A")),
    "uniform_magnetic_field": (UniformMagneticField, ("B_T",)),
}


def _keys(record, required, context):
    if not isinstance(record, dict) or set(record) != set(required):
        raise ValueError(f"{context} requires exactly: {', '.join(required)}")


def _records(model, key):
    records = model[key]
    if not isinstance(records, list) or not records:
        raise ValueError(f"{key} must be a nonempty array")
    seen = set()
    for record in records:
        ident = record.get("id") if isinstance(record, dict) else None
        if not isinstance(ident, str) or not re.fullmatch(ID_PATTERN, ident):
            raise ValueError(f"{key} id must match {ID_PATTERN}")
        if ident in seen:
            raise ValueError(f"duplicate {key} id: {ident}")
        seen.add(ident)
        yield ident, record


def _component_sum(values):
    try:
        return math.fsum(values)
    except OverflowError:
        # An intermediate sum may overflow even if the final sum is finite.
        return float(sum(map(Fraction.from_float, values)))


def _canonical_loop_key(loop: CircularCurrentLoop) -> tuple:
    """Exact algebraic equivalence key for coincident, collinear-normal circular loops."""
    c_frac = tuple(Fraction(x) for x in loop.center_m)
    r_frac = Fraction(loop.radius_m)
    n_frac = tuple(Fraction(x) for x in loop.normal)
    # Normalize normal vector rationally by its first nonzero coordinate (preserving exact direction & sign).
    for comp in n_frac:
        if comp != 0:
            sign = 1 if comp > 0 else -1
            scale = abs(comp)
            canon_n = tuple(x / scale for x in n_frac)
            if sign < 0:
                canon_n = tuple(-x for x in canon_n)
            return (c_frac, r_frac, canon_n), sign
    return (c_frac, r_frac, n_frac), 1


def _algebraically_cancel_sources(active_pairs: list[tuple], axis: int) -> list[tuple]:
    """Remove provably exact-zero source groups (coincident collinear loops and exact-zero uniforms)."""
    loop_groups: dict[tuple, list[tuple[CircularCurrentLoop, float, int]]] = {}
    uniforms: list[tuple[UniformMagneticField, float]] = []
    others: list[tuple] = []
    for src, val in active_pairs:
        if isinstance(src, CircularCurrentLoop):
            key, sign = _canonical_loop_key(src)
            loop_groups.setdefault(key, []).append((src, val, sign))
        elif isinstance(src, UniformMagneticField):
            uniforms.append((src, val))
        else:
            others.append((src, val))
    remaining = list(others)
    for items in loop_groups.values():
        net_i = sum((Fraction(src.current_A) * sign for src, _, sign in items), Fraction(0))
        if net_i != 0:
            remaining.extend((src, val) for src, val, _ in items)
    if uniforms:
        net_u = sum((Fraction.from_float(u.B_T[axis]) for u, _ in uniforms), Fraction(0))
        if net_u != 0:
            remaining.extend(uniforms)
    return remaining


def _refine_cancelled_loop_total(sources, position, exact_position, float_totals, vectors):
    """Refine cancelled multi-source magnetic totals involving CircularCurrentLoop."""
    axes_to_refine: dict[int, list] = {}
    reconstructed_axes: dict[int, float] = {}
    for axis, (tot, comp) in enumerate(zip(float_totals, zip(*vectors))):
        # Skip axes with no nonzero CircularCurrentLoop contribution BEFORE any magnitude math.
        active_pairs = [(src, v) for (_, src), v in zip(sources, comp) if v != 0.0]
        if not active_pairs or not any(isinstance(src, CircularCurrentLoop) for src, _ in active_pairs):
            continue
        mag_frac = sum((abs(Fraction.from_float(v)) for _, v in active_pairs), Fraction(0))
        if abs(Fraction.from_float(tot)) * 2 >= mag_frac:
            continue
        reduced = _algebraically_cancel_sources(active_pairs, axis)
        if not reduced:
            reconstructed_axes[axis] = 0.0
            continue
        if len(reduced) == 1:
            reconstructed_axes[axis] = reduced[0][1]
            continue
        surv_tot = _component_sum([v for _, v in reduced])
        surv_mag = sum((abs(Fraction.from_float(v)) for _, v in reduced), Fraction(0))
        if abs(Fraction.from_float(surv_tot)) * 2 >= surv_mag:
            reconstructed_axes[axis] = surv_tot
            continue
        if all(hasattr(src, "field_at_decimal") for src, _ in reduced):
            axes_to_refine[axis] = [src for src, _ in reduced]
        else:
            # Non-decimal surviving source present: evaluate ULP budget strictly over surviving sources.
            ulp_err = sum((Fraction.from_float(math.ulp(abs(v))) for _, v in reduced), Fraction(0))
            if surv_tot == 0.0 or ulp_err * 100_000_000 > abs(Fraction.from_float(surv_tot)):
                raise ValueError("unresolved_total_field_cancellation")
            reconstructed_axes[axis] = surv_tot
    if not axes_to_refine and not reconstructed_axes:
        return float_totals

    out = list(float_totals)
    for ax, val in reconstructed_axes.items():
        out[ax] = val
    if not axes_to_refine:
        return out

    pt_exact = (
        tuple(exact_position)
        if exact_position is not None
        else tuple(Fraction(float(x)) for x in position)
    )
    resolved: dict[int, float] = {}
    for prec in (128, 256, 512):
        pending = [ax for ax in axes_to_refine if ax not in resolved]
        if not pending:
            break
        cache: dict[int, tuple[Decimal, Decimal, Decimal]] = {}
        with localcontext() as ctx:
            ctx.prec = prec
            scale = Decimal(10) ** (prec - 20)
            for ax in pending:
                dec_vals = []
                for src in axes_to_refine[ax]:
                    key = id(src)
                    if key not in cache:
                        cache[key] = src.field_at_decimal(pt_exact, min_prec=prec)
                    dec_vals.append(cache[key][ax])
                tot_d = sum(dec_vals, Decimal(0))
                mag_d = sum((abs(v) for v in dec_vals), Decimal(0))
                if tot_d != 0 and abs(tot_d) * scale >= mag_d:
                    resolved[ax] = _loop_dec_to_float(tot_d)
    if len(resolved) != len(axes_to_refine):
        raise ValueError("unresolved_total_field_cancellation")
    for ax, val in resolved.items():
        out[ax] = val
    return out


def _probe(ident, position, sources, *, electric=False, exact_position=None):
    unit_key = "E_N_C" if electric else "B_T"
    total_key = "total_" + unit_key
    contributions = []
    vectors = []
    for source_id, source in sources:
        try:
            if electric:
                with np.errstate(all="raise"):
                    sample = source.field(position)
            elif exact_position is not None and hasattr(source, "field_at_exact"):
                sample = source.field_at_exact(exact_position)
            else:
                sample = source.field_at(position)
            vector = list(map(float, sample))
            if not all(map(math.isfinite, vector)):
                raise FloatingPointError("nonfinite field")
        except WireAxisError:
            result = {unit_key: None, "status": "domain_error", "reason": "on_or_unresolved_near_wire_axis"}
        except DomainError as exc:
            result = {unit_key: None, "status": "domain_error", "reason": str(exc)}
        except (ValueError, FloatingPointError, OverflowError):
            result = {unit_key: None, "status": "numerical_error", "reason": "unrepresentable_source_field"}
        else:
            vectors.append(vector)
            result = {unit_key: vector, "status": "ok"}
        contributions.append(dict(source_id=source_id, **result))

    row = dict(probe_id=ident, position_m=position, contributions=contributions)
    row[total_key] = None
    failures = {c["status"] for c in contributions if c["status"] != "ok"}
    if failures:
        row["status"] = "domain_error" if "domain_error" in failures else "numerical_error"
    elif not vectors:
        row[total_key] = [0.0, 0.0, 0.0]
        row["status"] = "ok"
    else:
        try:
            totals = [_component_sum(component) for component in zip(*vectors)]
            if (
                not electric
                and len(vectors) > 1
                and any(isinstance(src, CircularCurrentLoop) for _, src in sources)
            ):
                totals = _refine_cancelled_loop_total(sources, position, exact_position, totals, vectors)
            row[total_key] = totals
            row["status"] = "ok"
        except (OverflowError, ValueError):
            row.update(status="numerical_error", reason="unrepresentable_total_field")
    return row


def _magnetic_force(field, charge, velocity):
    # Use the recorded binary64 total as the input. Multiplying the charge
    # after a rounded cross product can erase a finite final force component.
    vx, vy, vz = map(Fraction, velocity)
    bx, by, bz = map(Fraction, field)
    cross = (vy*bz - vz*by, vz*bx - vx*bz, vx*by - vy*bx)
    return [Fraction(charge) * x for x in cross]


def _force_result(components, *, key="force_N", reason="unrepresentable_force"):
    try:
        values = [float(x) for x in components]
    except OverflowError:
        return {key: None, "status": "numerical_error", "reason": reason}
    tolerance = Fraction(8 * math.ulp(1.))
    if any(abs(Fraction(v) - x) > abs(x) * tolerance for x, v in zip(components, values)):
        return {key: None, "status": "numerical_error", "reason": reason}
    return {"status": "ok", key: values}


def _wire_force_observation(ident, wire_id, wire, distance_m, position, position_exact, external_sources):
    external = _probe(ident, position, external_sources, exact_position=position_exact)
    row = dict(
        id=ident,
        wire_id=wire_id,
        axis_distance_m=distance_m,
        position_m=list(position),
        tangent=list(wire.axis_direction),
        current_A=wire.current_A,
        excluded_source_id=wire_id,
        external_contributions=external["contributions"],
        external_B_T=external["total_B_T"],
        external_B_status=external["status"],
    )
    field = external["total_B_T"]
    if field is None:
        reason = external.get("reason", "unavailable_external_field")
        if reason == "unrepresentable_total_field":
            reason = "unrepresentable_external_field"
        return dict(row, status=external["status"], force_per_length_N_per_m=None, reason=reason)
    components = _magnetic_force(field, wire.current_A, wire.axis_direction)
    return dict(row, **_force_result(components, key="force_per_length_N_per_m",
                                     reason="unrepresentable_force_per_length"))


def _force_observation(ident, probe, charge, velocity, electric=None):
    row = dict(id=ident, probe_id=probe["probe_id"], charge_C=charge, velocity_m_s=velocity)
    magnetic = probe["total_B_T"]
    m = None if magnetic is None else _magnetic_force(magnetic, charge, velocity)
    bm = (dict(status=probe["status"], force_N=None, reason="unavailable_probe_field")
          if m is None else _force_result(m))
    if electric is None:
        return dict(row, **bm)
    field = electric["total_E_N_C"]
    e = None if field is None else [Fraction(charge) * Fraction(x) for x in field]
    ef = (dict(status=electric["status"], force_N=None, reason="unavailable_probe_field")
          if e is None else _force_result(e))
    row.update(electric=ef, magnetic=bm)
    if ef["status"] != "ok" or bm["status"] != "ok":
        status = "domain_error" if "domain_error" in (ef["status"], bm["status"]) else "numerical_error"
        return dict(row, status=status, force_N=None, reason="unavailable_force_contribution")
    return dict(row, **_force_result([x + y for x, y in zip(e, m)]))


def evaluate(raw: bytes):
    """Validate the complete authored model before evaluating any probe."""
    model = json.loads(raw.decode("utf-8"), object_pairs_hook=_no_duplicate_pairs,
                       parse_float=_float_token, parse_constant=_float_token)
    version = model.get("model_version") if isinstance(model, dict) else None
    if type(version) is not int or version not in (1, 2, 3, 4):
        raise ValueError("unsupported magnetic model_version")
    if version == 4:
        keys = ("model_version", "kind", "sources", "wire_force_observations")
    else:
        keys = ("model_version", "kind", "sources", "probes")
        if version >= 2:
            keys += ("force_observations",)
        if version == 3:
            keys += ("electric_sources",)
    _keys(model, keys, "field model")
    kind_name = "static_electromagnetic_field" if version == 3 else "static_magnetic_field"
    if model["kind"] != kind_name:
        raise ValueError(f"expected kind {kind_name}")
    sources = []
    for ident, record in _records(model, "sources"):
        kind = record.get("type")
        if not isinstance(kind, str) or kind not in SOURCE_TYPES:
            raise ValueError(f"unsupported magnetic source type for {ident}")
        factory, params = SOURCE_TYPES[kind]
        _keys(record, ("id", "type", *params), ident)
        sources.append((ident, factory(**{k: record[k] for k in params})))
    if version == 4:
        sources_by_id = dict(sources)
        wire_requests = []
        for ident, record in _records(model, "wire_force_observations"):
            _keys(record, ("id", "wire_id", "axis_distance_m"), ident)
            wire_id = record["wire_id"]
            if not isinstance(wire_id, str) or wire_id not in sources_by_id:
                raise ValueError(f"unknown wire_id in {ident}")
            wire = sources_by_id[wire_id]
            if not isinstance(wire, InfiniteStraightWire):
                raise ValueError(f"wire_id in {ident} must reference an infinite_straight_wire source")
            distance = _number(record["axis_distance_m"], "axis_distance_m")
            if abs(distance) > 1e5:
                raise ValueError("axis_distance_m outside bounded coordinate range")
            position_exact = tuple(Fraction(o) + Fraction(distance) * Fraction(t)
                                   for o, t in zip(wire.origin_m, wire.axis_direction))
            if any(abs(x) > 100_000 for x in position_exact):
                raise ValueError("wire observation position_m outside bounded coordinate range")
            position = tuple(float(x) for x in position_exact)
            if any(not math.isfinite(x) or abs(x) > 1e5 for x in position):
                raise ValueError("wire observation position_m outside bounded coordinate range")
            wire_requests.append((ident, wire_id, wire, distance, position, position_exact))
        wire_rows = [
            _wire_force_observation(
                ident, wire_id, wire, distance, position, position_exact,
                [(sid, src) for sid, src in sources if sid != wire_id],
            )
            for ident, wire_id, wire, distance, position, position_exact in wire_requests
        ]
        good = sum(row["status"] == "ok" for row in wire_rows)
        return dict(
            report_version=version,
            kind=model["kind"],
            input_sha256=hashlib.sha256(raw).hexdigest(),
            mu_0_T_m_per_A=mu_0,
            wire_force_observations=wire_rows,
            status="ok" if good == len(wire_rows) else ("partial" if good else "failed"),
        )
    electric_sources = []
    if version == 3:
        magnetic_ids = {ident for ident, _ in sources}
        for ident, record in _records(model, "electric_sources"):
            if ident in magnetic_ids:
                raise ValueError(f"duplicate source id across field domains: {ident}")
            args = {key: value for key, value in record.items() if key != "id"}
            with np.errstate(all="raise"):
                try:
                    source = source_from_dict("electric", args)
                except (FloatingPointError, OverflowError) as exc:
                    raise ValueError(f"unrepresentable electric source {ident}") from exc
            electric_sources.append((ident, source))
    probes = []
    for ident, record in _records(model, "probes"):
        _keys(record, ("id", "position_m"), ident)
        probes.append((ident, _vec(record["position_m"], "position_m", 1e5)))
    requests = []
    if version >= 2:
        probe_ids = {ident for ident, _ in probes}
        for ident, record in _records(model, "force_observations"):
            _keys(record, ("id", "probe_id", "charge_C", "velocity_m_s"), ident)
            ref = record["probe_id"]
            if not isinstance(ref, str) or ref not in probe_ids:
                raise ValueError(f"unknown probe_id in {ident}")
            charge = _number(record["charge_C"], "charge_C")
            velocity = _vec(record["velocity_m_s"], "velocity_m_s", c)
            if sum(Fraction(v)**2 for v in velocity) >= Fraction(c)**2:
                raise ValueError("test charge speed must be below the speed of light")
            requests.append((ident, ref, charge, velocity))

    rows = [_probe(ident, p, sources) for ident, p in probes]
    report = dict(report_version=version, kind=model["kind"], input_sha256=hashlib.sha256(raw).hexdigest(),
                  mu_0_T_m_per_A=mu_0, probes=rows)
    electric_by_id = {}
    if version == 3:
        electric_rows = [_probe(ident, p, electric_sources, electric=True) for ident, p in probes]
        electric_by_id = {row["probe_id"]: row for row in electric_rows}
        report.update(electric_probes=electric_rows, epsilon_0_F_per_m=epsilon_0)
    observations = []
    if version >= 2:
        by_id = {row["probe_id"]: row for row in rows}
        observations = [_force_observation(ident, by_id[ref], q, v, electric_by_id.get(ref)) for ident, ref, q, v in requests]
        report["force_observations"] = observations
    results = [*rows, *electric_by_id.values(), *observations]
    good = sum(row["status"] == "ok" for row in results)
    report["status"] = "ok" if good == len(results) else ("partial" if good else "failed")
    return report

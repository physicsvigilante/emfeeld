"""Nonrelativistic test-charge trajectories in static prescribed E and B fields.

Static vacuum fields only: fixed sources have no backreaction, test charges do
not interact with each other, no radiation reaction or relativistic dynamics,
and no collision/stop-surface handling. Magnetic fields do zero work and have
no scalar potential; potential energy U(r) = q * V_electric(r) (zero when no
electric sources are present).
"""
from __future__ import annotations

from fractions import Fraction
import hashlib
import json
import math
import platform
import re

import numpy as np
import scipy
from scipy.constants import c, epsilon_0, mu_0
from scipy.integrate import solve_ivp

from ._validation import (
    ID_PATTERN,
    check_keys as _keys,
    float_token as _float_token,
    no_duplicate_pairs as _no_duplicate_pairs,
    number as _number,
    records as _records,
    vec3 as _vec,
)
from .circular_loop_source import CircularCurrentLoop
from .dynamics import Particle, Trajectory, kinetic_energy_array, scaled_potential_array
from .fields import DomainError, Field, Superposition, scalar
from .magnetic_probes import (
    SOURCE_TYPES,
    UniformMagneticField,
    _component_sum,
    _refine_cancelled_loop_total,
)
from .scene import source_from_dict
from .wire_magnetism import InfiniteStraightWire, WireAxisError

MODEL_VERSION = 1
KIND = "lorentz_motion"
MAX_SAMPLES = 20001
MAX_COORD_M = 1e5
ASSUMPTIONS = (
    "static prescribed vacuum fields; nonrelativistic independent test charges; "
    "no backreaction, radiation, collisions, or particle-particle interaction; "
    "static magnetic field does zero work"
)

_C_FRACTION = Fraction(c)
_C2_FRACTION = _C_FRACTION * _C_FRACTION
_MIN_RTOL = 100.0 * float(np.finfo(float).eps)
_TIME_REQUIRED = ("duration_s", "samples")
_TIME_OPTIONAL = ("rtol", "position_atol_m", "velocity_atol_m_s", "max_step_s")


class NonrelativisticLimitError(RuntimeError):
    """Test-charge speed reached or exceeded the speed of light c."""


def _check_subluminal(velocity, context="velocity_m_s"):
    if not all(math.isfinite(float(v)) for v in velocity):
        raise ValueError(f"{context} must be finite")
    if sum(Fraction(float(v)) ** 2 for v in velocity) >= _C2_FRACTION:
        raise NonrelativisticLimitError(f"{context} must remain strictly below the speed of light c")


def _total_magnetic_field(magnetic_sources, position):
    pos = tuple(float(x) for x in position)
    if not all(math.isfinite(x) for x in pos):
        raise FloatingPointError("nonfinite position during magnetic field evaluation")
    vectors = []
    for source in magnetic_sources:
        if hasattr(source, "field_at_unbounded"):
            sample = source.field_at_unbounded(pos)
        else:
            sample = source.field_at(pos)
        vec = [float(x) for x in sample]
        if not all(math.isfinite(x) for x in vec):
            raise FloatingPointError("nonfinite magnetic field")
        vectors.append(vec)
    try:
        total = [_component_sum(comp) for comp in zip(*vectors)]
        if len(vectors) > 1:
            tagged = [(f"m{i}", src) for i, src in enumerate(magnetic_sources)]
            total = _refine_cancelled_loop_total(tagged, pos, None, total, vectors)
    except (OverflowError, ValueError) as exc:
        raise FloatingPointError("unrepresentable total magnetic field") from exc
    if not all(math.isfinite(x) for x in total):
        raise FloatingPointError("nonfinite total magnetic field")
    return np.asarray(total, dtype=float)


_ACCEL_TOL = Fraction(8 * math.ulp(1.0))


def _lorentz_acceleration(q_over_m_frac: Fraction, velocity, b_field, e_field=None):
    """Compute (q/m)(E + v x B) in exact Fractions before final float64 conversion.

    Avoids intermediate q/m underflow/overflow when the combined acceleration is
    representable, and raises FloatingPointError rather than silently collapsing
    a nonzero acceleration component to zero or overflowing.
    """
    vx, vy, vz = (Fraction(float(x)) for x in velocity)
    bx, by, bz = (Fraction(float(x)) for x in b_field)
    cross = (vy * bz - vz * by, vz * bx - vx * bz, vx * by - vy * bx)
    if e_field is not None:
        ex, ey, ez = (Fraction(float(x)) for x in e_field)
        total = (ex + cross[0], ey + cross[1], ez + cross[2])
    else:
        total = cross
    accel = [0.0, 0.0, 0.0]
    for idx, comp in enumerate(total):
        exact = q_over_m_frac * comp
        try:
            val = float(exact)
        except OverflowError as exc:
            raise FloatingPointError("unrepresentable Lorentz acceleration") from exc
        if not math.isfinite(val):
            raise FloatingPointError("nonfinite Lorentz acceleration")
        if exact and abs(Fraction(val) - exact) > abs(exact) * _ACCEL_TOL:
            raise FloatingPointError("nonzero Lorentz acceleration component lost precision")
        accel[idx] = val
    return np.asarray(accel, dtype=float)


_MAGNETIC_SOURCE_CLASSES = tuple(factory for factory, _ in SOURCE_TYPES.values())


def _validate_magnetic_sources(magnetic_sources):
    sources = tuple(magnetic_sources)
    if not sources:
        raise ValueError("magnetic_sources must be nonempty")
    for src in sources:
        if not isinstance(src, _MAGNETIC_SOURCE_CLASSES):
            raise ValueError(f"unsupported magnetic source: {type(src).__name__}")
    return sources


def integrate_lorentz(
    magnetic_sources,
    particle: Particle,
    times,
    *,
    electric_model: Field | None = None,
    rtol: float = 1e-10,
    position_atol_m: float = 1e-9,
    velocity_atol_m_s: float = 1e-9,
    max_step_s: float = np.inf,
) -> Trajectory:
    """Integrate nonrelativistic Lorentz motion d²r/dt² = (q/m)(E + v × B) with DOP853."""
    sources = _validate_magnetic_sources(magnetic_sources)
    if not isinstance(particle, Particle):
        raise ValueError("particle must be a Particle instance")
    if electric_model is not None:
        if (
            getattr(electric_model, "kind", None) != "electric"
            or not callable(getattr(electric_model, "field", None))
            or not callable(getattr(electric_model, "potential", None))
        ):
            raise ValueError("electric_model must be an electric Field or None")
        if not getattr(electric_model, "trajectory_safe", False):
            raise ValueError("shell/plane electric trajectory crossings are not yet qualified")

    t = np.asarray(times, dtype=float)
    if t.ndim != 1 or len(t) < 2 or not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
        raise ValueError("times must be at least two finite, strictly increasing values")

    rtol = scalar(rtol, "rtol", positive=True)
    if rtol < _MIN_RTOL:
        raise ValueError(f"rtol must be at least {_MIN_RTOL:.3e} (SciPy DOP853 float64 floor)")
    atol = [scalar(position_atol_m, "position_atol_m", positive=True)] * 3
    atol += [scalar(velocity_atol_m_s, "velocity_atol_m_s", positive=True)] * 3
    if max_step_s != np.inf:
        max_step_s = scalar(max_step_s, "max_step_s", positive=True)

    _check_subluminal(particle.velocity_m_s, "initial velocity_m_s")
    initial = np.array((*particle.position_m, *particle.velocity_m_s), dtype=float)
    q_over_m_frac = Fraction(particle.charge_C) / Fraction(particle.mass_kg)

    # Validate initial fields/potentials before entering the ODE solver.
    b0 = _total_magnetic_field(sources, initial[:3])
    e0 = None
    if electric_model is not None:
        with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
            e0 = electric_model.field(initial[:3])
            v0 = electric_model.potential(initial[:3])
        if not np.isfinite(e0).all() or not np.isfinite(v0).all():
            raise FloatingPointError("nonfinite initial electric field or potential")
    _lorentz_acceleration(q_over_m_frac, initial[3:], b0, e0)

    def rhs(_t, state):
        if not np.isfinite(state).all():
            raise FloatingPointError("nonfinite ODE state")
        r = state[:3]
        v = state[3:]
        _check_subluminal(v, "velocity_m_s")
        b = _total_magnetic_field(sources, r)
        e = None
        if electric_model is not None:
            with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
                e = electric_model.field(r)
            if not np.isfinite(e).all():
                raise FloatingPointError("nonfinite electric field")
        accel = _lorentz_acceleration(q_over_m_frac, v, b, e)
        return np.concatenate((v, accel))

    solution = solve_ivp(
        rhs,
        (t[0], t[-1]),
        initial,
        t_eval=t,
        method="DOP853",
        rtol=rtol,
        atol=atol,
        max_step=max_step_s,
    )
    if not solution.success:
        raise RuntimeError(f"trajectory integration failed: {solution.message}")
    if not np.isfinite(solution.y).all():
        raise RuntimeError("trajectory integration produced nonfinite state values")

    r, v = solution.y[:3].T, solution.y[3:].T
    for vel in v:
        _check_subluminal(vel, "sampled velocity_m_s")

    try:
        kinetic = kinetic_energy_array(particle.mass_kg, v)
        if electric_model is not None:
            with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
                pot_vals = electric_model.potential(r)
            potential = scaled_potential_array(particle.charge_C, pot_vals)
        else:
            potential = np.zeros(len(solution.t), dtype=float)
    except FloatingPointError as exc:
        raise RuntimeError(f"trajectory energies are nonfinite; {exc}") from exc
    if not np.isfinite(kinetic).all() or not np.isfinite(potential).all():
        raise RuntimeError("trajectory energies are nonfinite; check units and parameter scales")
    return Trajectory(solution.t, r, v, kinetic, potential, solution.nfev)


def _parse_time(record):
    if not isinstance(record, dict):
        raise ValueError("time must be a JSON object")
    keys = set(record)
    allowed = set(_TIME_REQUIRED) | set(_TIME_OPTIONAL)
    if not set(_TIME_REQUIRED).issubset(keys) or not keys.issubset(allowed):
        raise ValueError(
            f"time requires {', '.join(_TIME_REQUIRED)} and accepts only optional {', '.join(_TIME_OPTIONAL)}"
        )
    duration_s = _number(record["duration_s"], "duration_s")
    if duration_s <= 0:
        raise ValueError("duration_s must be positive")
    samples = record["samples"]
    if type(samples) is not int or not 2 <= samples <= MAX_SAMPLES:
        raise ValueError(f"samples must be an integer in 2..{MAX_SAMPLES}")
    rtol = _number(record["rtol"], "rtol") if "rtol" in record else 1e-10
    position_atol_m = _number(record["position_atol_m"], "position_atol_m") if "position_atol_m" in record else 1e-9
    velocity_atol_m_s = (
        _number(record["velocity_atol_m_s"], "velocity_atol_m_s") if "velocity_atol_m_s" in record else 1e-9
    )
    max_step_s = _number(record["max_step_s"], "max_step_s") if "max_step_s" in record else duration_s / 200.0
    for name, val in [
        ("rtol", rtol),
        ("position_atol_m", position_atol_m),
        ("velocity_atol_m_s", velocity_atol_m_s),
        ("max_step_s", max_step_s),
    ]:
        if val <= 0:
            raise ValueError(f"{name} must be positive")
    if rtol < _MIN_RTOL:
        raise ValueError(f"rtol must be at least {_MIN_RTOL:.3e} (SciPy DOP853 float64 floor)")
    return dict(
        duration_s=duration_s,
        samples=samples,
        rtol=rtol,
        position_atol_m=position_atol_m,
        velocity_atol_m_s=velocity_atol_m_s,
        max_step_s=max_step_s,
    )


def validate_model(model: dict):
    """Validate a lorentz_motion dict without running any ODE integration."""
    if not isinstance(model, dict):
        raise ValueError("lorentz_motion model must be a JSON object")
    version = model.get("model_version")
    if type(version) is not int or version != MODEL_VERSION:
        raise ValueError("unsupported lorentz_motion model_version")
    _keys(
        model,
        ("model_version", "kind", "magnetic_sources", "electric_sources", "particles", "time"),
        "lorentz_motion model",
    )
    if model["kind"] != KIND:
        raise ValueError(f"expected kind {KIND}")

    magnetic_sources = []
    magnetic_ids = set()
    for ident, record in _records(model, "magnetic_sources"):
        kind = record.get("type")
        if not isinstance(kind, str) or kind not in SOURCE_TYPES:
            raise ValueError(f"unsupported magnetic source type for {ident}")
        factory, params = SOURCE_TYPES[kind]
        _keys(record, ("id", "type", *params), ident)
        magnetic_sources.append(factory(**{k: record[k] for k in params}))
        magnetic_ids.add(ident)

    raw_electric = model["electric_sources"]
    if not isinstance(raw_electric, list):
        raise ValueError("electric_sources must be an array")
    electric_list = []
    electric_ids = set()
    for record in raw_electric:
        ident = record.get("id") if isinstance(record, dict) else None
        if not isinstance(ident, str) or not re.fullmatch(ID_PATTERN, ident):
            raise ValueError(f"electric_sources id must match {ID_PATTERN}")
        if ident in electric_ids or ident in magnetic_ids:
            raise ValueError(f"duplicate source id: {ident}")
        electric_ids.add(ident)
        args = {k: v for k, v in record.items() if k != "id"}
        with np.errstate(all="raise"):
            try:
                source = source_from_dict("electric", args)
            except (FloatingPointError, OverflowError) as exc:
                raise ValueError(f"unrepresentable electric source {ident}") from exc
        electric_list.append(source)

    electric_model = Superposition(electric_list) if electric_list else None
    if electric_model is not None and not electric_model.trajectory_safe:
        raise ValueError("shell/plane electric trajectory crossings are not yet qualified")

    particles = []
    for ident, record in _records(model, "particles"):
        _keys(record, ("id", "mass_kg", "charge_C", "position_m", "velocity_m_s"), ident)
        mass_kg = _number(record["mass_kg"], "mass_kg")
        if mass_kg <= 0:
            raise ValueError(f"mass_kg in {ident} must be positive")
        charge_C = _number(record["charge_C"], "charge_C")
        position_m = _vec(record["position_m"], "position_m", MAX_COORD_M)
        velocity_m_s = _vec(record["velocity_m_s"], "velocity_m_s", c)
        try:
            _check_subluminal(velocity_m_s, f"velocity_m_s in {ident}")
        except NonrelativisticLimitError as exc:
            raise ValueError(str(exc)) from exc
        particles.append((ident, Particle(mass_kg, position_m, velocity_m_s, charge_C)))

    time_cfg = _parse_time(model["time"])
    return magnetic_sources, electric_model, particles, time_cfg


def evaluate(raw: bytes) -> dict:
    """Validate a Lorentz-motion JSON packet and integrate all named test particles."""
    model = json.loads(
        raw.decode("utf-8"),
        object_pairs_hook=_no_duplicate_pairs,
        parse_float=_float_token,
        parse_constant=_float_token,
    )
    magnetic_sources, electric_model, particles, time_cfg = validate_model(model)
    times = np.linspace(0.0, time_cfg["duration_s"], time_cfg["samples"])

    rows = []
    for ident, particle in particles:
        base = dict(id=ident, mass_kg=particle.mass_kg, charge_C=particle.charge_C)
        try:
            traj = integrate_lorentz(
                magnetic_sources,
                particle,
                times,
                electric_model=electric_model,
                rtol=time_cfg["rtol"],
                position_atol_m=time_cfg["position_atol_m"],
                velocity_atol_m_s=time_cfg["velocity_atol_m_s"],
                max_step_s=time_cfg["max_step_s"],
            )
            speeds = np.linalg.norm(traj.velocity_m_s, axis=1)
            max_speed = float(np.max(speeds))
            eb = traj.energy_balance
            max_drift = traj.max_energy_drift_J
            norm_drift = traj.normalized_energy_drift
        except (WireAxisError, DomainError) as exc:
            rows.append(dict(base, status="domain_error", reason=str(exc)))
        except NonrelativisticLimitError as exc:
            rows.append(dict(base, status="nonrelativistic_error", reason=str(exc)))
        except (ValueError, FloatingPointError, OverflowError, RuntimeError) as exc:
            rows.append(dict(base, status="numerical_error", reason=str(exc)))
        else:
            rows.append(
                dict(
                    base,
                    status="ok",
                    evaluations=traj.evaluations,
                    time_s=traj.time_s.tolist(),
                    position_m=traj.position_m.tolist(),
                    velocity_m_s=traj.velocity_m_s.tolist(),
                    kinetic_J=traj.kinetic_J.tolist(),
                    potential_J=traj.potential_J.tolist(),
                    final_position_m=traj.position_m[-1].tolist(),
                    final_velocity_m_s=traj.velocity_m_s[-1].tolist(),
                    max_speed_m_s=max_speed,
                    max_speed_over_c=max_speed / c,
                    max_energy_drift_J=max_drift,
                    normalized_energy_drift=norm_drift,
                    energy_balance=eb,
                )
            )

    good = sum(r["status"] == "ok" for r in rows)
    return dict(
        report_version=MODEL_VERSION,
        kind=KIND,
        input_sha256=hashlib.sha256(raw).hexdigest(),
        constants_SI=dict(mu_0_T_m_per_A=mu_0, epsilon_0_F_per_m=epsilon_0, c_m_per_s=c),
        assumptions=ASSUMPTIONS,
        solver=dict(method="DOP853", **time_cfg),
        versions=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__),
        trajectories=rows,
        status="ok" if good == len(rows) else ("partial" if good else "failed"),
    )

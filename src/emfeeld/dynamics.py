"""Nonrelativistic test particles in one static prescribed field."""
from dataclasses import dataclass
from fractions import Fraction
import math
import numpy as np
from scipy.integrate import solve_ivp
from .fields import Field, scalar, vector
from .energy import energy_balance

_ACCEL_TOL = Fraction(8 * math.ulp(1.0))


def _electric_acceleration(q_over_m_frac: Fraction, field_vec) -> np.ndarray:
    """Compute (q/m) * E in exact Fractions before final float64 conversion.

    Avoids intermediate q/m underflow/overflow when the combined acceleration is
    representable, and raises FloatingPointError rather than silently collapsing
    a nonzero acceleration component to zero or overflowing.
    """
    accel = [0.0, 0.0, 0.0]
    for idx, comp in enumerate(field_vec):
        f_val = float(comp)
        if not math.isfinite(f_val):
            raise FloatingPointError("nonfinite electric field during dynamics")
        exact = q_over_m_frac * Fraction(f_val)
        try:
            val = float(exact)
        except OverflowError as exc:
            raise FloatingPointError("unrepresentable electric acceleration") from exc
        if not math.isfinite(val):
            raise FloatingPointError("nonfinite electric acceleration")
        if exact and abs(Fraction(val) - exact) > abs(exact) * _ACCEL_TOL:
            raise FloatingPointError("nonzero electric acceleration component lost precision")
        accel[idx] = val
    return np.asarray(accel, dtype=float)


def kinetic_energy_array(mass_kg: float, velocities) -> np.ndarray:
    """Compute 0.5 * m * |v|^2 in exact Fractions before final float64 conversion.

    Avoids intermediate 0.5 * m or v^2 underflow/overflow when the final kinetic
    energy is representable, and raises FloatingPointError if a nonzero kinetic
    energy overflows or underflows to zero.
    """
    half_m = Fraction(float(mass_kg)) / 2
    v_arr = np.asarray(velocities, dtype=float)
    out = np.empty(len(v_arr), dtype=float)
    for i, row in enumerate(v_arr):
        vx, vy, vz = (float(x) for x in row)
        if not (math.isfinite(vx) and math.isfinite(vy) and math.isfinite(vz)):
            raise FloatingPointError("nonfinite velocity during kinetic energy calculation")
        v2 = Fraction(vx) * Fraction(vx) + Fraction(vy) * Fraction(vy) + Fraction(vz) * Fraction(vz)
        exact = half_m * v2
        try:
            val = float(exact)
        except OverflowError as exc:
            raise FloatingPointError("unrepresentable kinetic energy") from exc
        if not math.isfinite(val):
            raise FloatingPointError("nonfinite kinetic energy")
        if exact > 0 and val == 0.0:
            raise FloatingPointError("nonzero kinetic energy underflowed to zero")
        out[i] = val
    return out


def scaled_potential_array(coupling: float, potentials) -> np.ndarray:
    """Compute coupling * phi in exact Fractions before final float64 conversion."""
    c_frac = Fraction(float(coupling))
    p_arr = np.asarray(potentials, dtype=float)
    out = np.empty(len(p_arr), dtype=float)
    for i, phi in enumerate(p_arr):
        phi_f = float(phi)
        if not math.isfinite(phi_f):
            raise FloatingPointError("nonfinite potential during energy calculation")
        exact = c_frac * Fraction(phi_f)
        try:
            val = float(exact)
        except OverflowError as exc:
            raise FloatingPointError("unrepresentable potential energy") from exc
        if not math.isfinite(val):
            raise FloatingPointError("nonfinite potential energy")
        if exact != 0 and val == 0.0:
            raise FloatingPointError("nonzero potential energy underflowed to zero")
        out[i] = val
    return out


@dataclass(frozen=True)
class Particle:
    mass_kg: float
    position_m: tuple
    velocity_m_s: tuple
    charge_C: float = 0.0

    def __post_init__(self):
        object.__setattr__(self, "mass_kg", scalar(self.mass_kg, "mass_kg", positive=True))
        object.__setattr__(self, "charge_C", scalar(self.charge_C, "charge_C"))
        object.__setattr__(self, "position_m", vector(self.position_m, "position_m"))
        object.__setattr__(self, "velocity_m_s", vector(self.velocity_m_s, "velocity_m_s"))


@dataclass(frozen=True)
class Trajectory:
    time_s: np.ndarray
    position_m: np.ndarray
    velocity_m_s: np.ndarray
    kinetic_J: np.ndarray
    potential_J: np.ndarray
    evaluations: int

    @property
    def energy_J(self):
        return self.kinetic_J + self.potential_J

    @property
    def max_energy_drift_J(self):
        return float(np.max(np.abs(self.energy_J - self.energy_J[0])))

    @property
    def energy_balance(self):
        """Version 2: energy exchange scale, with explicit finite-precision limits."""
        return energy_balance(self.kinetic_J, self.potential_J)

    @property
    def normalized_energy_drift(self):
        # Version 2; see energy_balance for scale and resolution. Not a pass alone.
        return self.energy_balance['normalized_residual']


def integrate(model: Field, particle: Particle, times, *, rtol=1e-10,
              position_atol_m=1e-9, velocity_atol_m_s=1e-9, max_step_s=np.inf):
    """DOP853. No collisions, backreaction, softening, or discontinuity handling.

    Point/line singularities raise DomainError when evaluated; close encounters
    require convergence tests. Shell/plane dynamics are deliberately not admitted
    until surface-crossing events have been qualified. Fields remain available.
    """
    if not model.trajectory_safe:
        raise ValueError("shell/plane trajectory crossings are not yet qualified")
    t = np.asarray(times, dtype=float)
    if t.ndim != 1 or len(t) < 2 or not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
        raise ValueError("times must be at least two finite, strictly increasing values")
    rtol = scalar(rtol, "rtol", positive=True)
    atol = [scalar(position_atol_m, "position_atol_m", positive=True)] * 3
    atol += [scalar(velocity_atol_m_s, "velocity_atol_m_s", positive=True)] * 3
    if max_step_s != np.inf:
        max_step_s = scalar(max_step_s, "max_step_s", positive=True)
    coupling = particle.charge_C if model.kind == "electric" else particle.mass_kg
    is_electric = model.kind == "electric"
    q_over_m_frac = Fraction(particle.charge_C) / Fraction(particle.mass_kg) if is_electric else Fraction(1)
    initial = np.array((*particle.position_m, *particle.velocity_m_s))
    f0 = model.field(initial[:3])
    model.potential(initial[:3])
    if is_electric:
        _electric_acceleration(q_over_m_frac, f0)

    def rhs(_t, state):
        f_vec = model.field(state[:3])
        accel = _electric_acceleration(q_over_m_frac, f_vec) if is_electric else f_vec
        return np.concatenate((state[3:], accel))

    solution = solve_ivp(rhs, (t[0], t[-1]), initial, t_eval=t, method="DOP853",
                         rtol=rtol, atol=atol, max_step=max_step_s)
    if not solution.success:
        raise RuntimeError(f"trajectory integration failed: {solution.message}")
    if not np.isfinite(solution.y).all():
        raise RuntimeError("trajectory integration produced nonfinite state values")
    r, v = solution.y[:3].T, solution.y[3:].T
    try:
        kinetic = kinetic_energy_array(particle.mass_kg, v)
        potential = scaled_potential_array(coupling, model.potential(r))
    except FloatingPointError as exc:
        raise RuntimeError(f"trajectory energies are nonfinite; {exc}") from exc
    if not np.isfinite(kinetic).all() or not np.isfinite(potential).all():
        raise RuntimeError("trajectory energies are nonfinite; check units and parameter scales")
    return Trajectory(solution.t, r, v, kinetic, potential, solution.nfev)

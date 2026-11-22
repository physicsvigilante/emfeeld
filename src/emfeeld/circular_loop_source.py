"""Exact analytic off-axis and on-axis Biot-Savart magnetic field for a circular DC current loop.

Models an ideal infinitely thin circular filament of radius radius_m centered at
center_m with unit normal along normal (right-hand rule: positive current_A
circulates counterclockwise when viewed from the tip of +normal, producing
magnetic dipole moment m = I * pi * R^2 * n_hat).

Uses 64-digit Decimal Arithmetic-Geometric Mean (AGM) evaluation of complete
elliptic integrals K(m) and E(m) with cancellation-free near-axis (rho/Q < 1e-12)
and far-field dipole (R/Q < 1e-12) branches.
"""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, localcontext
from fractions import Fraction
import math

import numpy as np
from scipy.constants import mu_0

from .wire_magnetism import WireAxisError, _contains_raw_bool, _number, _vec

_PI_DEC = Decimal(
    "3.1415926535897932384626433832795028841971693993751058209749445923"
    "0781640628620899862803482534211706798214808651328230664709384460"
)
_TINY = float(np.finfo(float).tiny)
_SUBNORMAL_TOL_DEC = Decimal(8) * Decimal.from_float(math.ulp(1.0))
_RES_DEC = Decimal(64) * Decimal.from_float(math.ulp(1.0))
_BOUND_M = 1e5
_ASYMPTOTIC_RATIO = Decimal("1e-12")
_AGM_TOL_64 = Decimal("1e-60")
_AGM_TOL_128 = Decimal("1e-122")


def _frac_to_dec(value: Fraction) -> Decimal:
    return Decimal(value.numerator) / Decimal(value.denominator)


def _agm_ke(m_dec: Decimal, one_minus_m_dec: Decimal, tol: Decimal = _AGM_TOL_64) -> tuple[Decimal, Decimal]:
    """Complete elliptic integrals K(m), E(m) in active Decimal context via AGM.

    Takes both m and (1 - m) explicitly so b_0 = sqrt(1 - m) suffers zero
    cancellation as m -> 1 near the circular filament.
    """
    a = Decimal(1)
    b = one_minus_m_dec.sqrt()
    s = m_dec / Decimal(2)
    pow2 = Decimal(1)
    for _ in range(40):
        a_next = (a + b) / Decimal(2)
        b_next = (a * b).sqrt()
        c = (a - b) / Decimal(2)
        a, b = a_next, b_next
        s += pow2 * c * c
        pow2 *= Decimal(2)
        if abs(c) <= tol * a:
            break
    k_val = _PI_DEC / (Decimal(2) * a)
    e_val = k_val * (Decimal(1) - s)
    return k_val, e_val


def _dec_to_float_checked(comp_d: Decimal) -> float:
    if comp_d == 0:
        return 0.0
    val = float(comp_d)
    if not math.isfinite(val):
        raise ValueError("nonrepresentable magnetic field")
    if abs(val) < _TINY:
        if val == 0.0 or abs(Decimal.from_float(val) / comp_d - Decimal(1)) > _SUBNORMAL_TOL_DEC:
            raise ValueError("nonzero magnetic field component lost precision")
    return val


@dataclass(frozen=True)
class CircularCurrentLoop:
    """Ideal infinitely thin circular DC current loop in 3D."""

    center_m: tuple
    normal: tuple
    radius_m: float
    current_A: float

    def __post_init__(self):
        center = _vec(self.center_m, "center_m", _BOUND_M)
        normal = _vec(self.normal, "normal", _BOUND_M)
        n_len = math.hypot(*normal)
        if not 1e-8 <= n_len <= _BOUND_M * 2.0:
            raise ValueError("loop normal must be a resolved nonzero three-vector")
        radius = _number(self.radius_m, "radius_m")
        if not 1e-8 <= radius <= _BOUND_M:
            raise ValueError("radius_m must satisfy 1e-8 <= radius_m <= 1e5")
        c_norm = math.hypot(*center)
        with localcontext() as ctx:
            ctx.prec = 64
            if Decimal.from_float(radius) <= Decimal(4) * _RES_DEC * Decimal.from_float(c_norm):
                raise ValueError("loop radius_m is unresolved relative to center_m")
        current = _number(self.current_A, "current_A")
        if abs(current) > 1e4 or (current != 0.0 and abs(current) < 1e-6):
            raise ValueError("current_A must be zero or 1e-6..1e4 A in magnitude")
        object.__setattr__(self, "center_m", center)
        object.__setattr__(self, "normal", normal)
        object.__setattr__(self, "radius_m", radius)
        object.__setattr__(self, "current_A", current)

    @property
    def unit_normal(self) -> tuple[float, float, float]:
        n_frac = tuple(Fraction(x) for x in self.normal)
        n_sq = sum(c * c for c in n_frac)
        with localcontext() as ctx:
            ctx.prec = 64
            n_norm = _frac_to_dec(n_sq).sqrt()
            return tuple(float(_frac_to_dec(c) / n_norm) for c in n_frac)

    def _evaluate_exact_point(self, exact_point: tuple[Fraction, Fraction, Fraction]) -> tuple[float, float, float]:
        if self.current_A == 0.0:
            return (0.0, 0.0, 0.0)
        c_frac = tuple(Fraction(x) for x in self.center_m)
        n_frac = tuple(Fraction(x) for x in self.normal)
        n_sq = sum(x * x for x in n_frac)
        disp = tuple(pi - ci for pi, ci in zip(exact_point, c_frac))
        dot_dn = sum(di * ni for di, ni in zip(disp, n_frac))

        # Exact perpendicular (cylindrical-radial) vector rho_vec = disp - (disp.n / |n|^2) n
        proj_scale = dot_dn / n_sq
        rho_vec = tuple(di - proj_scale * ni for di, ni in zip(disp, n_frac))
        rho_sq = sum(x * x for x in rho_vec)

        p_norm = math.hypot(*(float(x) for x in exact_point))
        if not math.isfinite(p_norm):
            raise ValueError("nonrepresentable magnetic probe norm")
        c_norm = math.hypot(*self.center_m)

        with localcontext() as ctx:
            ctx.prec = 64
            n_norm = _frac_to_dec(n_sq).sqrt()
            n_unit = tuple(_frac_to_dec(x) / n_norm for x in n_frac)
            z_d = _frac_to_dec(dot_dn) / n_norm
            rho_d = _frac_to_dec(rho_sq).sqrt()
            a_d = Decimal.from_float(self.radius_m)

            # Exact distance from observation point to the circular filament
            dr_d = rho_d - a_d
            alpha_sq = dr_d * dr_d + z_d * z_d
            wire_dist = alpha_sq.sqrt()
            tol = _RES_DEC * (Decimal.from_float(p_norm) + Decimal.from_float(c_norm) + a_d)
            if wire_dist <= tol:
                raise WireAxisError("magnetic field undefined on or numerically unresolved near circular loop filament")

            mu0_d = _frac_to_dec(Fraction(mu_0))
            curr_d = _frac_to_dec(Fraction(self.current_A))
            sum_ra = a_d + rho_d
            q_sq = sum_ra * sum_ra + z_d * z_d
            q_d = q_sq.sqrt()

            if rho_d <= _ASYMPTOTIC_RATIO * q_d:
                # Near-axis / exact on-axis branch (relative error < 1e-24).
                r2_axis = a_d * a_d + z_d * z_d
                r_axis = r2_axis.sqrt()
                bz_d = (mu0_d * curr_d * a_d * a_d) / (Decimal(2) * r2_axis * r_axis)
                if rho_sq == 0 or dot_dn == 0:
                    brho_d = Decimal(0)
                else:
                    brho_d = (
                        Decimal(3) * mu0_d * curr_d * a_d * a_d * z_d * rho_d
                    ) / (Decimal(4) * r2_axis * r2_axis * r_axis)
                if rho_sq == 0 or brho_d == 0:
                    b_vec = tuple(bz_d * nu for nu in n_unit)
                else:
                    rho_unit = tuple(_frac_to_dec(x) / rho_d for x in rho_vec)
                    b_vec = tuple(bz_d * nu + brho_d * ru for nu, ru in zip(n_unit, rho_unit))
            elif a_d <= _ASYMPTOTIC_RATIO * q_d:
                # Far-field magnetic dipole branch (relative error < 1e-24).
                r2_d = rho_d * rho_d + z_d * z_d
                r_d = r2_d.sqrt()
                r3_d = r2_d * r_d
                r5_d = r3_d * r2_d
                # m = I * pi * R^2 * n_hat; B = (mu0 / 4pi) (3 (m.disp) disp / r^5 - m / r^3)
                #   = (mu0 * I * R^2 / 4) * (3 z disp / r^5 - n_hat / r^3)
                pref = (mu0_d * curr_d * a_d * a_d) / Decimal(4)
                disp_d = tuple(_frac_to_dec(x) for x in disp)
                b_vec = tuple(
                    pref * (Decimal(3) * z_d * di / r5_d - nu / r3_d)
                    for di, nu in zip(disp_d, n_unit)
                )
            else:
                # Exact general off-axis Biot-Savart via Decimal AGM.
                # Escalate to 128 digits when m < 1e-12 so even simultaneous small
                # a/Q and rho/Q preserves >= 80 exact digits.
                m_est = (Decimal(4) * a_d * rho_d) / q_sq
                if m_est < _ASYMPTOTIC_RATIO:
                    ctx.prec = 128
                    n_norm = _frac_to_dec(n_sq).sqrt()
                    n_unit = tuple(_frac_to_dec(x) / n_norm for x in n_frac)
                    z_d = _frac_to_dec(dot_dn) / n_norm
                    rho_d = _frac_to_dec(rho_sq).sqrt()
                    dr_d = rho_d - a_d
                    alpha_sq = dr_d * dr_d + z_d * z_d
                    sum_ra = a_d + rho_d
                    q_sq = sum_ra * sum_ra + z_d * z_d
                    q_d = q_sq.sqrt()
                    mu0_d = _frac_to_dec(Fraction(mu_0))
                    curr_d = _frac_to_dec(Fraction(self.current_A))
                    agm_tol = _AGM_TOL_128
                else:
                    agm_tol = _AGM_TOL_64
                m_d = (Decimal(4) * a_d * rho_d) / q_sq
                one_minus_m_d = alpha_sq / q_sq
                k_val, e_val = _agm_ke(m_d, one_minus_m_d, tol=agm_tol)
                pref = (mu0_d * curr_d) / (Decimal(2) * _PI_DEC * q_d)
                bz_d = pref * (k_val + ((a_d * a_d - rho_d * rho_d - z_d * z_d) / alpha_sq) * e_val)
                if dot_dn == 0:
                    brho_d = Decimal(0)
                    b_vec = tuple(bz_d * nu for nu in n_unit)
                else:
                    brho_d = (
                        pref * (z_d / rho_d) * (-k_val + ((a_d * a_d + rho_d * rho_d + z_d * z_d) / alpha_sq) * e_val)
                    )
                    rho_unit = tuple(_frac_to_dec(x) / rho_d for x in rho_vec)
                    b_vec = tuple(bz_d * nu + brho_d * ru for nu, ru in zip(n_unit, rho_unit))

            out = tuple(_dec_to_float_checked(comp) for comp in b_vec)
        return out

    def field_at(self, position_m) -> np.ndarray:
        """Field B in tesla at a bounded finite 3-vector (static probe contract)."""
        if _contains_raw_bool(position_m):
            raise ValueError("magnetic field probes must not contain booleans")
        raw = np.asarray(position_m)
        if raw.dtype.kind not in "fiu":
            raise ValueError("magnetic field probes must be real numeric vectors")
        point = np.asarray(position_m, dtype=float)
        if point.shape != (3,) or not np.isfinite(point).all():
            raise ValueError("magnetic probes must be finite three-vectors")
        if np.max(np.abs(point)) > _BOUND_M:
            raise ValueError("magnetic probe outside bounded coordinate range")
        if self.current_A == 0.0:
            return np.zeros(3, dtype=float)
        exact_point = tuple(Fraction(float(x)) for x in point)
        return np.asarray(self._evaluate_exact_point(exact_point), dtype=float)

    def field_at_exact(self, exact_position_m) -> tuple[float, float, float]:
        """Evaluate B at an exact rational 3-vector within ±1e5 m without float64 pre-rounding."""
        if (
            type(exact_position_m) not in (list, tuple)
            or len(exact_position_m) != 3
            or not all(isinstance(x, Fraction) for x in exact_position_m)
        ):
            raise ValueError("exact magnetic probe must be a three-tuple of Fractions")
        if any(abs(x) > 100_000 for x in exact_position_m):
            raise ValueError("magnetic probe outside bounded coordinate range")
        return self._evaluate_exact_point(tuple(exact_position_m))

    def field_at_unbounded(self, position_m) -> tuple[float, float, float]:
        """Evaluate B at any finite 3-vector without the static probe ±1e5 m range cap."""
        if _contains_raw_bool(position_m):
            raise ValueError("magnetic field probes must not contain booleans")
        raw = np.asarray(position_m)
        if raw.dtype.kind not in "fiu" or raw.shape != (3,):
            raise ValueError("magnetic probes must be finite three-vectors")
        coords = tuple(float(x) for x in raw)
        if not all(math.isfinite(x) for x in coords):
            raise ValueError("magnetic probes must be finite three-vectors")
        if self.current_A == 0.0:
            return (0.0, 0.0, 0.0)
        exact_point = tuple(Fraction(x) for x in coords)
        return self._evaluate_exact_point(exact_point)

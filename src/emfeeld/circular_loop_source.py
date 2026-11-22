"""Exact analytic off-axis and on-axis Biot-Savart magnetic field for a circular DC current loop.

Models an ideal infinitely thin circular filament of radius radius_m centered at
center_m with unit normal along normal (right-hand rule: positive current_A
circulates counterclockwise when viewed from the tip of +normal, producing
magnetic dipole moment m = I * pi * R^2 * n_hat).

Uses adaptive-precision Decimal Arithmetic-Geometric Mean (AGM) evaluation of
complete elliptic integrals K(m) and E(m) (64 -> 128 -> 256 digits) with exact
on-axis (rho = 0) and cancellation-free near-axis (rho/Q <= 1e-20) branches,
never truncating far-field higher-order multipoles.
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
    "9550582231725359408128481117450284102701938521105559644622948954"
    "9303819644288109756659334461284756482337867831652712019091456485"
    "6692346034861045432664821339360726024914127372458700660631558817"
)
_TINY = float(np.finfo(float).tiny)
_SUBNORMAL_TOL_DEC = Decimal(8) * Decimal.from_float(math.ulp(1.0))
_RES_DEC = Decimal(64) * Decimal.from_float(math.ulp(1.0))
_BOUND_M = 1e5
_NEAR_AXIS_RATIO = Decimal("1e-20")
_ADAPTIVE_PRECS = (64, 128, 256)
_GUARD_DIGITS = 20


def _frac_to_dec(value: Fraction) -> Decimal:
    return Decimal(value.numerator) / Decimal(value.denominator)


def _agm_ke(m_dec: Decimal, one_minus_m_dec: Decimal, prec: int) -> tuple[Decimal, Decimal]:
    """Complete elliptic integrals K(m), E(m) in active Decimal context via AGM.

    Takes both m and (1 - m) explicitly so b_0 = sqrt(1 - m) suffers zero
    cancellation as m -> 1 near the circular filament.
    """
    tol = Decimal(10) ** (-(prec - 4))
    a = Decimal(1)
    b = one_minus_m_dec.sqrt()
    s = m_dec / Decimal(2)
    pow2 = Decimal(1)
    for _ in range(64):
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

    def _filament_guard(
        self,
        exact_point: tuple[Fraction, Fraction, Fraction],
        n_unit: tuple[Decimal, Decimal, Decimal],
        rho_vec: tuple[Fraction, Fraction, Fraction],
        rho_sq: Fraction,
        rho_d: Decimal,
        z_d: Decimal,
        a_d: Decimal,
    ) -> Decimal:
        """Check wire-filament singularity using coordinate-wise first-order propagated ULP."""
        dr_d = rho_d - a_d
        alpha_sq = dr_d * dr_d + z_d * z_d
        wire_dist = alpha_sq.sqrt()
        if wire_dist == 0:
            raise WireAxisError("magnetic field undefined on or numerically unresolved near circular loop filament")
        ulp_coords = tuple(
            Decimal.from_float(math.ulp(float(pk))) + Decimal.from_float(math.ulp(ck))
            for pk, ck in zip(exact_point, self.center_m)
        )
        dz_ulp = sum(abs(nu) * uc for nu, uc in zip(n_unit, ulp_coords))
        if rho_sq == 0:
            drho_ulp = Decimal.from_float(math.ulp(self.radius_m))
        else:
            drho_ulp = (
                sum((abs(_frac_to_dec(rk)) / rho_d) * uc for rk, uc in zip(rho_vec, ulp_coords))
                + Decimal.from_float(math.ulp(self.radius_m))
            )
        local_ulp = (abs(dr_d) / wire_dist) * drho_ulp + (abs(z_d) / wire_dist) * dz_ulp
        tol = Decimal(64) * local_ulp
        if wire_dist <= tol:
            raise WireAxisError("magnetic field undefined on or numerically unresolved near circular loop filament")
        return alpha_sq

    def _eval_at_prec(
        self,
        exact_point: tuple[Fraction, Fraction, Fraction],
        n_frac: tuple[Fraction, Fraction, Fraction],
        n_sq: Fraction,
        dot_dn: Fraction,
        rho_vec: tuple[Fraction, Fraction, Fraction],
        rho_sq: Fraction,
        prec: int,
    ) -> tuple[tuple[Decimal, Decimal, Decimal], bool]:
        """Evaluate B in Decimal at `prec` digits; return (b_vec, resolved_flag)."""
        with localcontext() as ctx:
            ctx.prec = prec
            n_norm = _frac_to_dec(n_sq).sqrt()
            n_unit = tuple(_frac_to_dec(x) / n_norm for x in n_frac)
            z_d = _frac_to_dec(dot_dn) / n_norm
            rho_d = _frac_to_dec(rho_sq).sqrt()
            a_d = Decimal.from_float(self.radius_m)

            dr_d = rho_d - a_d
            alpha_sq = dr_d * dr_d + z_d * z_d
            mu0_d = _frac_to_dec(Fraction(mu_0))
            curr_d = _frac_to_dec(Fraction(self.current_A))
            sum_ra = a_d + rho_d
            q_sq = sum_ra * sum_ra + z_d * z_d
            q_d = q_sq.sqrt()

            if rho_sq == 0 or rho_d <= _NEAR_AXIS_RATIO * q_d:
                # Exact on-axis (rho == 0) or near-axis (rho/Q <= 1e-20, relative error < 1e-40).
                r2_axis = a_d * a_d + z_d * z_d
                r_axis = r2_axis.sqrt()
                bz_d = (mu0_d * curr_d * a_d * a_d) / (Decimal(2) * r2_axis * r_axis)
                if rho_sq == 0 or dot_dn == 0:
                    return tuple(bz_d * nu for nu in n_unit), True
                brho_d = (
                    Decimal(3) * mu0_d * curr_d * a_d * a_d * z_d * rho_d
                ) / (Decimal(4) * r2_axis * r2_axis * r_axis)
                rho_unit = tuple(_frac_to_dec(x) / rho_d for x in rho_vec)
                b_vec = tuple(bz_d * nu + brho_d * ru for nu, ru in zip(n_unit, rho_unit))
                scale = Decimal(10) ** (prec - _GUARD_DIGITS)
                for idx in range(3):
                    t1 = abs(bz_d * n_unit[idx])
                    t2 = abs(brho_d * rho_unit[idx])
                    mag = t1 + t2
                    if mag > 0 and (b_vec[idx] == 0 or abs(b_vec[idx]) * scale < mag):
                        return b_vec, False
                return b_vec, True

            # Exact general off-axis Biot-Savart via Decimal AGM (no dipole truncation).
            m_d = (Decimal(4) * a_d * rho_d) / q_sq
            one_minus_m_d = alpha_sq / q_sq
            k_val, e_val = _agm_ke(m_d, one_minus_m_d, prec)
            pref = (mu0_d * curr_d) / (Decimal(2) * _PI_DEC * q_d)
            scale = Decimal(10) ** (prec - _GUARD_DIGITS)

            bz_t1 = k_val
            bz_t2 = ((a_d * a_d - rho_d * rho_d - z_d * z_d) / alpha_sq) * e_val
            bz_br = bz_t1 + bz_t2
            bz_mag = abs(bz_t1) + abs(bz_t2)
            if bz_mag > 0 and (bz_br == 0 or abs(bz_br) * scale < bz_mag):
                return (Decimal(0), Decimal(0), Decimal(0)), False
            bz_d = pref * bz_br

            if dot_dn == 0:
                return tuple(bz_d * nu for nu in n_unit), True

            br_t1 = -k_val
            br_t2 = ((a_d * a_d + rho_d * rho_d + z_d * z_d) / alpha_sq) * e_val
            br_br = br_t1 + br_t2
            br_mag = abs(br_t1) + abs(br_t2)
            if br_mag > 0 and (br_br == 0 or abs(br_br) * scale < br_mag):
                return (Decimal(0), Decimal(0), Decimal(0)), False
            brho_d = pref * (z_d / rho_d) * br_br

            rho_unit = tuple(_frac_to_dec(x) / rho_d for x in rho_vec)
            b_vec = tuple(bz_d * nu + brho_d * ru for nu, ru in zip(n_unit, rho_unit))
            for idx in range(3):
                t1 = abs(bz_d * n_unit[idx])
                t2 = abs(brho_d * rho_unit[idx])
                mag = t1 + t2
                if mag > 0 and (b_vec[idx] == 0 or abs(b_vec[idx]) * scale < mag):
                    return b_vec, False
            return b_vec, True

    def field_at_decimal(
        self,
        exact_point: tuple[Fraction, Fraction, Fraction],
        min_prec: int = 64,
    ) -> tuple[Decimal, Decimal, Decimal]:
        """Evaluate B in high-precision Decimal (>= min_prec digits) at an exact Fraction point."""
        if self.current_A == 0.0:
            return (Decimal(0), Decimal(0), Decimal(0))
        p_norm = math.hypot(*(float(x) for x in exact_point))
        if not math.isfinite(p_norm):
            raise ValueError("nonrepresentable magnetic probe norm")

        c_frac = tuple(Fraction(x) for x in self.center_m)
        n_frac = tuple(Fraction(x) for x in self.normal)
        n_sq = sum(x * x for x in n_frac)
        disp = tuple(pi - ci for pi, ci in zip(exact_point, c_frac))
        dot_dn = sum(di * ni for di, ni in zip(disp, n_frac))
        proj_scale = dot_dn / n_sq
        rho_vec = tuple(di - proj_scale * ni for di, ni in zip(disp, n_frac))
        rho_sq = sum(x * x for x in rho_vec)

        with localcontext() as ctx:
            ctx.prec = 64
            n_norm = _frac_to_dec(n_sq).sqrt()
            n_unit = tuple(_frac_to_dec(x) / n_norm for x in n_frac)
            z_d = _frac_to_dec(dot_dn) / n_norm
            rho_d = _frac_to_dec(rho_sq).sqrt()
            a_d = Decimal.from_float(self.radius_m)
            self._filament_guard(exact_point, n_unit, rho_vec, rho_sq, rho_d, z_d, a_d)

        precs = tuple(p for p in _ADAPTIVE_PRECS if p >= min_prec) or (min_prec,)
        for prec in precs:
            b_vec, resolved = self._eval_at_prec(exact_point, n_frac, n_sq, dot_dn, rho_vec, rho_sq, prec)
            if resolved:
                return b_vec
        raise ValueError("unresolved cancellation in circular_current_loop field")

    def _evaluate_exact_point(self, exact_point: tuple[Fraction, Fraction, Fraction]) -> tuple[float, float, float]:
        if self.current_A == 0.0:
            return (0.0, 0.0, 0.0)
        b_vec = self.field_at_decimal(exact_point, min_prec=64)
        with localcontext() as ctx:
            ctx.prec = 64
            return tuple(_dec_to_float_checked(comp) for comp in b_vec)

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

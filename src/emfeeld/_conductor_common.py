"""Shared exact electrostatic primitives for analytic conductor image solvers."""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, localcontext
from fractions import Fraction
import math

from scipy.constants import epsilon_0

from ._precision import (
    PI_DEC,
    RES_DEC,
    dec_to_float_checked,
    frac_to_dec,
    sum_sqrt_terms_exact,
)

BOUND_M = 1e5


@dataclass(frozen=True)
class FreePointCharge:
    id: str
    position_m: tuple[float, float, float]
    charge_C: float

    @property
    def position_frac(self) -> tuple[Fraction, Fraction, Fraction]:
        return tuple(Fraction(x) for x in self.position_m)


def coulomb_k_dec() -> Decimal:
    """Return 1 / (4 * pi * epsilon_0) in the active Decimal context."""
    return Decimal(1) / (Decimal(4) * PI_DEC * frac_to_dec(Fraction(epsilon_0)))


def unscaled_point_term_exact(
    target_frac: tuple[Fraction, Fraction, Fraction],
    src_frac: tuple[Fraction, Fraction, Fraction],
    charge_C: float,
):
    """Return exact algebraic (c, R) pairs for unscaled (E_x, E_y, E_z, V) = c / sqrt(R)."""
    if charge_C == 0.0:
        zero = (Fraction(0), Fraction(1))
        return (zero, zero, zero), zero
    disp = tuple(ti - si for ti, si in zip(target_frac, src_frac))
    r2 = sum(d * d for d in disp)
    t_norm = math.hypot(*(float(x) for x in target_frac))
    s_norm = math.hypot(*(float(x) for x in src_frac))
    with localcontext() as ctx:
        ctx.prec = 64
        tol = RES_DEC * (Decimal.from_float(t_norm) + Decimal.from_float(s_norm))
        r_d = frac_to_dec(r2).sqrt()
    if r_d <= tol:
        raise ZeroDivisionError("on_or_unresolved_near_free_charge")
    q = Fraction(charge_C)
    e_pairs = tuple((q * d / r2, r2) for d in disp)
    v_pair = (q, r2)
    return e_pairs, v_pair


__all__ = [
    "BOUND_M",
    "FreePointCharge",
    "PI_DEC",
    "RES_DEC",
    "coulomb_k_dec",
    "dec_to_float_checked",
    "frac_to_dec",
    "sum_sqrt_terms_exact",
    "unscaled_point_term_exact",
]

"""Closed-form Biot-Savart magnetic field for a finite straight DC wire segment.

Represents the static vacuum magnetic field contribution of one straight filament
segment from start_m to end_m carrying signed current current_A (positive from
start_m toward end_m). A single open segment does not satisfy steady current
continuity at its endpoints; compose segments into a closed circuit or interpret
the result as one segment's Biot-Savart contribution.
"""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, localcontext
from fractions import Fraction
import math

import numpy as np
from scipy.constants import mu_0

from .wire_magnetism import WireAxisError, _contains_raw_bool, _number, _vec

_PI_DEC = Decimal("3.1415926535897932384626433832795028841971693993751058209749445923")
_TINY = float(np.finfo(float).tiny)
_SUBNORMAL_TOL_DEC = Decimal(8) * Decimal.from_float(math.ulp(1.0))
_RES_FRAC = Fraction(64 * math.ulp(1.0))
_BOUND_M = 1e5


def _frac_to_dec(value: Fraction) -> Decimal:
    return Decimal(value.numerator) / Decimal(value.denominator)


@dataclass(frozen=True)
class FiniteStraightWireSegment:
    """Ideal infinitely thin straight DC wire segment from start_m to end_m."""

    start_m: tuple
    end_m: tuple
    current_A: float

    def __post_init__(self):
        start = _vec(self.start_m, "start_m", _BOUND_M)
        end = _vec(self.end_m, "end_m", _BOUND_M)
        diff = tuple(Fraction(b) - Fraction(a) for a, b in zip(start, end))
        len_sq = sum(x * x for x in diff)
        scale = math.hypot(*start) + math.hypot(*end)
        min_len = max(1e-8, 64.0 * math.ulp(1.0) * scale)
        if len_sq < Fraction(min_len) ** 2:
            raise ValueError("start_m and end_m must define a resolved nonzero wire segment")
        current = _number(self.current_A, "current_A")
        if abs(current) > 1e4 or (current != 0.0 and abs(current) < 1e-6):
            raise ValueError("current_A must be zero or 1e-6..1e4 A in magnitude")
        object.__setattr__(self, "start_m", start)
        object.__setattr__(self, "end_m", end)
        object.__setattr__(self, "current_A", current)

    def _evaluate_exact_point(self, exact_point: tuple[Fraction, Fraction, Fraction]) -> tuple[float, float, float]:
        if self.current_A == 0.0:
            return (0.0, 0.0, 0.0)
        a = tuple(Fraction(x) for x in self.start_m)
        b = tuple(Fraction(x) for x in self.end_m)
        seg = tuple(bi - ai for ai, bi in zip(a, b))
        seg_sq = sum(x * x for x in seg)
        r1 = tuple(pi - ai for pi, ai in zip(exact_point, a))
        r2 = tuple(pi - bi for pi, bi in zip(exact_point, b))
        r1_sq = sum(x * x for x in r1)
        r2_sq = sum(x * x for x in r2)
        cross = (
            seg[1] * r1[2] - seg[2] * r1[1],
            seg[2] * r1[0] - seg[0] * r1[2],
            seg[0] * r1[1] - seg[1] * r1[0],
        )
        cross_sq = sum(x * x for x in cross)

        # Unified exact squared distance from exact_point to the closed segment [a, b].
        dot_seg_r1 = sum(si * ri for si, ri in zip(seg, r1))
        if dot_seg_r1 <= 0:
            seg_dist_sq = r1_sq
        elif dot_seg_r1 >= seg_sq:
            seg_dist_sq = r2_sq
        else:
            seg_dist_sq = cross_sq / seg_sq

        p_norm = math.hypot(*(float(x) for x in exact_point))
        if not math.isfinite(p_norm):
            raise ValueError("nonrepresentable magnetic probe norm")
        endpoint_scale = max(math.hypot(*self.start_m), math.hypot(*self.end_m))
        tol = _RES_FRAC * (Fraction(p_norm) + Fraction(endpoint_scale))
        if seg_dist_sq <= tol * tol:
            raise WireAxisError("magnetic field undefined on or numerically unresolved near wire segment")

        # Point lies on the collinear extension outside the closed segment: exact zero field.
        if cross_sq == 0:
            return (0.0, 0.0, 0.0)

        dot_r1_r2 = sum(x * y for x, y in zip(r1, r2))
        with localcontext() as ctx:
            ctx.prec = 64
            r1_d = _frac_to_dec(r1_sq).sqrt()
            r2_d = _frac_to_dec(r2_sq).sqrt()
            prod_d = r1_d * r2_d
            dot_d = _frac_to_dec(dot_r1_r2)
            # Cancellation-free Hanson-Hirshman denominator: r1*r2 + r1.r2
            if dot_r1_r2 >= 0:
                sum_term = prod_d + dot_d
            else:
                # Conjugate identity: r1*r2 + r1.r2 = |L x r1|^2 / (r1*r2 - r1.r2)
                sum_term = _frac_to_dec(cross_sq) / (prod_d - dot_d)
            coeff_d = (
                _frac_to_dec(Fraction(mu_0)) * _frac_to_dec(Fraction(self.current_A)) / (Decimal(4) * _PI_DEC)
            )
            factor_d = coeff_d * (r1_d + r2_d) / (prod_d * sum_term)

            out = [0.0, 0.0, 0.0]
            for idx, cx in enumerate(cross):
                if cx == 0:
                    continue
                comp_d = factor_d * _frac_to_dec(cx)
                val = float(comp_d)
                if not math.isfinite(val):
                    raise ValueError("nonrepresentable magnetic field")
                if abs(val) < _TINY:
                    if val == 0.0 or abs(Decimal.from_float(val) / comp_d - Decimal(1)) > _SUBNORMAL_TOL_DEC:
                        raise ValueError("nonzero magnetic field component lost precision")
                out[idx] = val
        return (out[0], out[1], out[2])

    def field_at_decimal(self, exact_point: tuple[Fraction, Fraction, Fraction], min_prec: int = 64):
        """High-precision Decimal B vector at exact Fraction coordinates for cancellation refinement."""
        from .circular_loop_source import _PI_DEC as _FULL_PI_DEC

        if self.current_A == 0.0:
            return (Decimal(0), Decimal(0), Decimal(0))
        a = tuple(Fraction(x) for x in self.start_m)
        b = tuple(Fraction(x) for x in self.end_m)
        seg = tuple(bi - ai for ai, bi in zip(a, b))
        seg_sq = sum(x * x for x in seg)
        r1 = tuple(pi - ai for pi, ai in zip(exact_point, a))
        r2 = tuple(pi - bi for pi, bi in zip(exact_point, b))
        r1_sq = sum(x * x for x in r1)
        r2_sq = sum(x * x for x in r2)
        cross = (
            seg[1] * r1[2] - seg[2] * r1[1],
            seg[2] * r1[0] - seg[0] * r1[2],
            seg[0] * r1[1] - seg[1] * r1[0],
        )
        cross_sq = sum(x * x for x in cross)
        dot_seg_r1 = sum(si * ri for si, ri in zip(seg, r1))
        if dot_seg_r1 <= 0:
            seg_dist_sq = r1_sq
        elif dot_seg_r1 >= seg_sq:
            seg_dist_sq = r2_sq
        else:
            seg_dist_sq = cross_sq / seg_sq
        p_norm = math.hypot(*(float(x) for x in exact_point))
        if not math.isfinite(p_norm):
            raise ValueError("nonrepresentable magnetic probe norm")
        endpoint_scale = max(math.hypot(*self.start_m), math.hypot(*self.end_m))
        tol = _RES_FRAC * (Fraction(p_norm) + Fraction(endpoint_scale))
        if seg_dist_sq <= tol * tol:
            raise WireAxisError("magnetic field undefined on or numerically unresolved near wire segment")
        if cross_sq == 0:
            return (Decimal(0), Decimal(0), Decimal(0))
        dot_r1_r2 = sum(x * y for x, y in zip(r1, r2))
        with localcontext() as ctx:
            ctx.prec = max(min_prec, 64) + 20
            r1_d = _frac_to_dec(r1_sq).sqrt()
            r2_d = _frac_to_dec(r2_sq).sqrt()
            prod_d = r1_d * r2_d
            dot_d = _frac_to_dec(dot_r1_r2)
            if dot_r1_r2 >= 0:
                sum_term = prod_d + dot_d
            else:
                sum_term = _frac_to_dec(cross_sq) / (prod_d - dot_d)
            coeff_d = (
                Decimal.from_float(mu_0)
                * Decimal.from_float(self.current_A)
                / (Decimal(4) * _FULL_PI_DEC)
            )
            factor_d = coeff_d * (r1_d + r2_d) / (prod_d * sum_term)
            return tuple(Decimal(0) if cx == 0 else factor_d * _frac_to_dec(cx) for cx in cross)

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

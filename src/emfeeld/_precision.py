"""Shared arbitrary-precision Decimal/Fraction utilities for exact evaluation.

Internal plumbing shared across magnetostatic primitives (infinite wire, finite
segment, circular loop) and analytic conductor image solvers to prevent circular
imports and duplicate precision/radical-cancellation code.
"""
from __future__ import annotations

from decimal import Decimal, localcontext
from fractions import Fraction
import math

PI_DEC = Decimal(
    "3.1415926535897932384626433832795028841971693993751058209749445923"
    "0781640628620899862803482534211706798214808651328230664709384460"
    "9550582231725359408128481117450284102701938521105559644622948954"
    "9303819644288109756659334461284756482337867831652712019091456485"
    "6692346034861045432664821339360726024914127372458700660631558817"
    "4881520920962829254091715364367892590360011330530548820466521384"
    "1469519415116094330572703657595919530921861173819326117931051185"
    "4807446237996274956735188575272489122793818301194912983367336244"
    "0656643086021394946395224737190702179860943702770539217176293176"
)
TINY = float(math.ldexp(1.0, -1022))  # np.finfo(float).tiny
SUBNORMAL_TOL_DEC = Decimal(8) * Decimal.from_float(math.ulp(1.0))
RES_DEC = Decimal(64) * Decimal.from_float(math.ulp(1.0))
ADAPTIVE_PRECS = (64, 160, 360, 720)
GUARD_DIGITS = 20
MAX_EXACT_PAIRWISE_CLASSES = 256


def frac_to_dec(value: Fraction) -> Decimal:
    """Convert an exact Fraction to Decimal in the currently active context."""
    return Decimal(value.numerator) / Decimal(value.denominator)


def dec_to_float_magnetic(comp_d: Decimal) -> float:
    """Convert a Decimal magnetic-field component to binary64 with subnormal guard."""
    if comp_d == 0:
        return 0.0
    val = float(comp_d)
    if not math.isfinite(val):
        raise ValueError("nonrepresentable magnetic field")
    if abs(val) < TINY:
        if val == 0.0 or abs(Decimal.from_float(val) / comp_d - Decimal(1)) > SUBNORMAL_TOL_DEC:
            raise ValueError("nonzero magnetic field component lost precision")
    return val


def dec_to_float_checked(comp_d: Decimal, label: str) -> float:
    """Convert a Decimal physical quantity to binary64, guarding overflow/subnormal loss."""
    if comp_d == 0:
        return 0.0
    val = float(comp_d)
    if not math.isfinite(val):
        raise OverflowError(f"unrepresentable {label}")
    if abs(val) < TINY:
        if val == 0.0 or abs(Decimal.from_float(val) / comp_d - Decimal(1)) > SUBNORMAL_TOL_DEC:
            raise ValueError(f"nonzero {label} component lost precision")
    return val


def exact_sqrt_ratio(r_new: Fraction, r_base: Fraction) -> Fraction | None:
    """Return exact rational sqrt(r_new / r_base) iff r_new / r_base is a rational square."""
    ratio = r_new / r_base
    sn = math.isqrt(ratio.numerator)
    if sn * sn != ratio.numerator:
        return None
    sd = math.isqrt(ratio.denominator)
    if sd * sd != ratio.denominator:
        return None
    return Fraction(sn, sd)


def group_equal_radicals(terms: list[tuple[Fraction, Fraction]]) -> list[tuple[Fraction, Fraction]]:
    """O(M) hash-table merge of terms sharing the exact same rational radicand R."""
    buckets: dict[Fraction, Fraction] = {}
    for coeff, rad_sq in terms:
        if coeff == 0:
            continue
        buckets[rad_sq] = buckets.get(rad_sq, Fraction(0)) + coeff
    return [(rad_sq, total_c) for rad_sq, total_c in buckets.items() if total_c != 0]


def reduce_sqrt_classes(grouped: list[tuple[Fraction, Fraction]]) -> list[tuple[Fraction, Fraction]]:
    """Combine exact rational-square equivalence classes for sum_i c_i / sqrt(R_i).

    By Besicovitch's theorem on linear independence of square roots of rationals,
    the exact sum vanishes if and only if every equivalence class (modulo Q*^2)
    sums to exact Fraction(0).
    """
    classes: list[list[Fraction]] = []  # [base_R, total_c]
    for rad_sq, coeff in grouped:
        if coeff == 0:
            continue
        matched = False
        for entry in classes:
            scale = exact_sqrt_ratio(rad_sq, entry[0])
            if scale is not None:
                entry[1] += coeff / scale
                matched = True
                break
        if not matched:
            classes.append([rad_sq, coeff])
    return [(base_r, total_c) for base_r, total_c in classes if total_c != 0]


def _eval_grouped_at_prec(grouped: list[tuple[Fraction, Fraction]], prec: int) -> tuple[Fraction, Fraction]:
    total = Fraction(0)
    mag = Fraction(0)
    with localcontext() as ctx:
        ctx.prec = prec
        for base_r, total_c in grouped:
            t_dec = frac_to_dec(total_c) / frac_to_dec(base_r).sqrt()
            ft = Fraction(t_dec)
            total += ft
            mag += abs(ft)
    return total, mag


def sum_sqrt_terms_exact(
    term_lists: tuple[list[tuple[Fraction, Fraction]], ...],
    label: str,
) -> tuple[Fraction, ...]:
    """Order-independent O(M) fast-path + exact radical-class fallback sum of c / sqrt(R)."""
    grouped_lists = [group_equal_radicals(terms) for terms in term_lists]
    results: list[Fraction | None] = [Fraction(0) if not grp else None for grp in grouped_lists]
    if all(r is not None for r in results):
        return tuple(results)  # type: ignore[arg-type]

    scale_64 = 10 ** (ADAPTIVE_PRECS[0] - GUARD_DIGITS)
    for idx, grp in enumerate(grouped_lists):
        if results[idx] is not None:
            continue
        total, mag = _eval_grouped_at_prec(grp, ADAPTIVE_PRECS[0])
        if total != 0 and abs(total) * scale_64 >= mag:
            results[idx] = total
    if all(r is not None for r in results):
        return tuple(results)  # type: ignore[arg-type]

    for idx, grp in enumerate(grouped_lists):
        if results[idx] is not None:
            continue
        work = grp
        if len(work) <= MAX_EXACT_PAIRWISE_CLASSES:
            work = reduce_sqrt_classes(work)
            if not work:
                results[idx] = Fraction(0)
                continue
        for prec in ADAPTIVE_PRECS[1:]:
            total, mag = _eval_grouped_at_prec(work, prec)
            if total != 0 and abs(total) * (10 ** (prec - GUARD_DIGITS)) >= mag:
                results[idx] = total
                break
        if results[idx] is None:
            raise ValueError(f"unresolved cancellation in {label}")
    return tuple(results)  # type: ignore[arg-type]

"""Analytic electrostatics of free point charges near an infinite grounded conducting plane.

Uses the exact method of images over an arbitrary superposition of free point
charges located strictly inside the physical vacuum half-space (s > 0):
  - Physical vacuum half-space (s > 0): E and V equal the superposition of all
    free charges and their mirrored opposite-sign mathematical images.
  - Conducting surface (s = 0): equipotential V = 0; vacuum-side limiting normal
    field E(0+) = (sigma / epsilon_0) n_hat; induced surface charge density
    sigma(p) = -(1 / 2pi) sum_i q_i d_i / |p - r_i|^3; total induced charge
    Q_induced = -sum_i q_i.
  - Conductor interior / shielded side (s < 0): E = 0, V = 0 (equilibrium).
    Mathematical image charges are a boundary-value construction valid only in
    the physical half-space; they are never physical charges inside the metal.

No PDE/BEM/FEM solver; static prescribed free charges only.
"""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, localcontext
from fractions import Fraction
import hashlib
import json
import math
import re

from scipy.constants import epsilon_0

from .magnetic_probes import _keys, _records
from .observations import ID_PATTERN
from .wire_magnetism import _float_token, _no_duplicate_pairs, _number, _vec

MODEL_VERSION = 1
KIND = "grounded_conducting_plane"
BOUND_M = 1e5

_PI_DEC = Decimal("3.1415926535897932384626433832795028841971693993751058209749445923")
_TINY = float(math.ldexp(1.0, -1022))  # np.finfo(float).tiny
_SUBNORMAL_TOL_DEC = Decimal(8) * Decimal.from_float(math.ulp(1.0))
_RES_DEC = Decimal(64) * Decimal.from_float(math.ulp(1.0))
_ADAPTIVE_PRECS = (64, 160, 360, 720)
_GUARD_DIGITS = 20
_SURFACE_MEMBERSHIP_REL_TOL = Decimal("1e-9")

ASSUMPTIONS = (
    "infinite ideal grounded conducting plane (V = 0) with prescribed static free point charges "
    "strictly in the physical vacuum half-space (s > 0); mathematical image charges are a "
    "boundary-value construction valid only for s > 0 and do not exist physically inside the "
    "conductor (s < 0, where E = 0 and V = 0); induced charge resides solely on s = 0; "
    "system_interaction_energy_J includes the half-space factor of 1/2 on image interactions."
)


def _frac_to_dec(value: Fraction) -> Decimal:
    return Decimal(value.numerator) / Decimal(value.denominator)


def _dec_to_float_checked(comp_d: Decimal, label: str) -> float:
    if comp_d == 0:
        return 0.0
    val = float(comp_d)
    if not math.isfinite(val):
        raise OverflowError(f"unrepresentable {label}")
    if abs(val) < _TINY:
        if val == 0.0 or abs(Decimal.from_float(val) / comp_d - Decimal(1)) > _SUBNORMAL_TOL_DEC:
            raise ValueError(f"nonzero {label} component lost precision")
    return val


def _exact_sqrt_ratio(r_new: Fraction, r_base: Fraction) -> Fraction | None:
    """Return exact rational sqrt(r_new / r_base) if r_new / r_base is a rational square."""
    ratio = r_new / r_base
    sn = math.isqrt(ratio.numerator)
    if sn * sn != ratio.numerator:
        return None
    sd = math.isqrt(ratio.denominator)
    if sd * sd != ratio.denominator:
        return None
    return Fraction(sn, sd)


_MAX_EXACT_PAIRWISE_CLASSES = 256


def _group_equal_radicals(terms: list[tuple[Fraction, Fraction]]) -> list[tuple[Fraction, Fraction]]:
    """O(M) hash-table merge of terms sharing the exact same rational radicand R."""
    buckets: dict[Fraction, Fraction] = {}
    for coeff, rad_sq in terms:
        if coeff == 0:
            continue
        buckets[rad_sq] = buckets.get(rad_sq, Fraction(0)) + coeff
    return [(rad_sq, total_c) for rad_sq, total_c in buckets.items() if total_c != 0]


def _reduce_sqrt_classes(grouped: list[tuple[Fraction, Fraction]]) -> list[tuple[Fraction, Fraction]]:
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
            scale = _exact_sqrt_ratio(rad_sq, entry[0])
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
            t_dec = _frac_to_dec(total_c) / _frac_to_dec(base_r).sqrt()
            ft = Fraction(t_dec)
            total += ft
            mag += abs(ft)
    return total, mag


def _sum_sqrt_terms_exact(
    term_lists: tuple[list[tuple[Fraction, Fraction]], ...],
    label: str,
) -> tuple[Fraction, ...]:
    """Order-independent O(M) fast-path + exact radical-class fallback sum of c / sqrt(R).

    1. O(M) hash-table merge cancels identical rational radicands immediately.
    2. O(M) 64-digit Decimal evaluation resolves ordinary well-conditioned nonzero
       sums without any pairwise radical scan.
    3. Only unresolved or apparently-zero aggregates invoke exact rational-square
       equivalence-class reduction (bounded by `_MAX_EXACT_PAIRWISE_CLASSES`) and
       adaptive precision escalation through `_ADAPTIVE_PRECS`. A rounded zero is
       never accepted for an unreduced or strictly nonzero aggregate.
    """
    grouped_lists = [_group_equal_radicals(terms) for terms in term_lists]
    results: list[Fraction | None] = [Fraction(0) if not grp else None for grp in grouped_lists]
    if all(r is not None for r in results):
        return tuple(results)  # type: ignore[arg-type]

    # Fast O(M) nonzero path at 64 digits.
    scale_64 = 10 ** (_ADAPTIVE_PRECS[0] - _GUARD_DIGITS)
    for idx, grp in enumerate(grouped_lists):
        if results[idx] is not None:
            continue
        total, mag = _eval_grouped_at_prec(grp, _ADAPTIVE_PRECS[0])
        if total != 0 and abs(total) * scale_64 >= mag:
            results[idx] = total
    if all(r is not None for r in results):
        return tuple(results)  # type: ignore[arg-type]

    # Slow path only for aggregates that cancelled or remained unresolved at 64 digits.
    for idx, grp in enumerate(grouped_lists):
        if results[idx] is not None:
            continue
        work = grp
        if len(work) <= _MAX_EXACT_PAIRWISE_CLASSES:
            work = _reduce_sqrt_classes(work)
            if not work:
                results[idx] = Fraction(0)
                continue
        for prec in _ADAPTIVE_PRECS[1:]:
            total, mag = _eval_grouped_at_prec(work, prec)
            if total != 0 and abs(total) * (10 ** (prec - _GUARD_DIGITS)) >= mag:
                results[idx] = total
                break
        if results[idx] is None:
            raise ValueError(f"unresolved cancellation in {label}")
    return tuple(results)  # type: ignore[arg-type]


@dataclass(frozen=True)
class GroundedPlane:
    """Infinite grounded conducting plane passing through origin_m with physical-side normal."""

    origin_m: tuple[float, float, float]
    normal: tuple[float, float, float]

    def __post_init__(self):
        origin = _vec(self.origin_m, "origin_m", BOUND_M)
        normal = _vec(self.normal, "normal", BOUND_M)
        length = math.hypot(*normal)
        if not 1e-8 <= length <= BOUND_M * 2.0:
            raise ValueError("plane normal must be a resolved nonzero three-vector")
        object.__setattr__(self, "origin_m", origin)
        object.__setattr__(self, "normal", normal)

    @property
    def origin_frac(self) -> tuple[Fraction, Fraction, Fraction]:
        return tuple(Fraction(x) for x in self.origin_m)

    @property
    def normal_frac(self) -> tuple[Fraction, Fraction, Fraction]:
        return tuple(Fraction(x) for x in self.normal)

    @property
    def normal_sq_frac(self) -> Fraction:
        n = self.normal_frac
        return n[0] * n[0] + n[1] * n[1] + n[2] * n[2]

    @property
    def unit_normal(self) -> tuple[float, float, float]:
        with localcontext() as ctx:
            ctx.prec = 64
            norm_d = _frac_to_dec(self.normal_sq_frac).sqrt()
            return tuple(float(_frac_to_dec(c) / norm_d) for c in self.normal_frac)

    def signed_dot_frac(self, point_frac: tuple[Fraction, Fraction, Fraction]) -> Fraction:
        """Exact rational (p - p0) . n_raw."""
        o = self.origin_frac
        n = self.normal_frac
        return sum((pi - oi) * ni for pi, oi, ni in zip(point_frac, o, n))

    def signed_distance_dec(self, point_frac: tuple[Fraction, Fraction, Fraction]) -> Decimal:
        """Signed perpendicular distance s = (p - p0) . n_hat in 64-digit Decimal."""
        dot = self.signed_dot_frac(point_frac)
        with localcontext() as ctx:
            ctx.prec = 64
            return _frac_to_dec(dot) / _frac_to_dec(self.normal_sq_frac).sqrt()

    def reflect_frac(self, point_frac: tuple[Fraction, Fraction, Fraction]) -> tuple[Fraction, Fraction, Fraction]:
        """Exact rational mirror reflection across the plane: r' = r - 2 ((r-p0).n / |n|^2) n."""
        n = self.normal_frac
        n_sq = self.normal_sq_frac
        dot = self.signed_dot_frac(point_frac)
        factor = (2 * dot) / n_sq
        return tuple(pi - factor * ni for pi, ni in zip(point_frac, n))

    def plane_tolerance_dec(self, point_frac: tuple[Fraction, Fraction, Fraction]) -> Decimal:
        """Conservative near-plane exclusion tolerance for general probes and free charges."""
        p_norm = math.hypot(*(float(x) for x in point_frac))
        o_norm = math.hypot(*self.origin_m)
        with localcontext() as ctx:
            ctx.prec = 64
            return _RES_DEC * (Decimal.from_float(p_norm) + Decimal.from_float(o_norm))

    def plane_membership_tolerance_dec(self, point_frac: tuple[Fraction, Fraction, Fraction]) -> Decimal:
        """Stricter affirmative s = 0 membership tolerance for dedicated surface_probes.

        Uses coordinate-wise first-order float64 roundoff propagated along the plane normal
        so translations parallel to the plane do not widen the accepted surface band.
        """
        disp = tuple(pi - oi for pi, oi in zip(point_frac, self.origin_frac))
        with localcontext() as ctx:
            ctx.prec = 64
            n_norm = _frac_to_dec(self.normal_sq_frac).sqrt()
            n_unit = tuple(_frac_to_dec(nk) / n_norm for nk in self.normal_frac)
            normal_ulp = Decimal(0)
            for dk, pk, ok, nk, nu in zip(disp, point_frac, self.origin_m, self.normal, n_unit):
                if nu != 0:
                    ulp_sum = Decimal.from_float(math.ulp(float(pk))) + Decimal.from_float(math.ulp(ok))
                    normal_ulp += abs(nu) * ulp_sum
                if dk != 0:
                    normal_ulp += (abs(_frac_to_dec(dk)) / n_norm) * Decimal.from_float(math.ulp(nk))
            return Decimal(16) * normal_ulp


@dataclass(frozen=True)
class FreePointCharge:
    id: str
    position_m: tuple[float, float, float]
    charge_C: float

    @property
    def position_frac(self) -> tuple[Fraction, Fraction, Fraction]:
        return tuple(Fraction(x) for x in self.position_m)


def _coulomb_k_dec() -> Decimal:
    return Decimal(1) / (Decimal(4) * _PI_DEC * _frac_to_dec(Fraction(epsilon_0)))


def _unscaled_point_term_exact(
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
        tol = _RES_DEC * (Decimal.from_float(t_norm) + Decimal.from_float(s_norm))
        r_d = _frac_to_dec(r2).sqrt()
    if r_d <= tol:
        raise ZeroDivisionError("on_or_unresolved_near_free_charge")
    q = Fraction(charge_C)
    e_pairs = tuple((q * d / r2, r2) for d in disp)
    v_pair = (q, r2)
    return e_pairs, v_pair


def _evaluate_field_probe(
    ident: str,
    position_m: tuple[float, float, float],
    plane: GroundedPlane,
    charges: list[tuple[FreePointCharge, tuple[Fraction, Fraction, Fraction]]],
) -> dict:
    p_frac = tuple(Fraction(x) for x in position_m)
    s_dec = plane.signed_distance_dec(p_frac)
    tol_plane = plane.plane_tolerance_dec(p_frac)
    base = dict(probe_id=ident, position_m=list(position_m), signed_distance_m=float(s_dec))

    if s_dec < -tol_plane:
        return dict(
            base,
            region="conductor_interior",
            E_N_C=[0.0, 0.0, 0.0],
            V_V=0.0,
            status="ok",
        )
    if abs(s_dec) <= tol_plane:
        return dict(
            base,
            region="conducting_surface",
            E_N_C=None,
            V_V=0.0,
            status="domain_error",
            reason="on_or_unresolved_near_conducting_plane",
        )

    ex_t: list[tuple[Fraction, Fraction]] = []
    ey_t: list[tuple[Fraction, Fraction]] = []
    ez_t: list[tuple[Fraction, Fraction]] = []
    v_t: list[tuple[Fraction, Fraction]] = []
    try:
        for ch, img_frac in charges:
            ef, vf = _unscaled_point_term_exact(p_frac, ch.position_frac, ch.charge_C)
            ei, vi = _unscaled_point_term_exact(p_frac, img_frac, -ch.charge_C)
            ex_t.extend((ef[0], ei[0]))
            ey_t.extend((ef[1], ei[1]))
            ez_t.extend((ef[2], ei[2]))
            v_t.extend((vf, vi))
        ex_f, ey_f, ez_f, v_f = _sum_sqrt_terms_exact((ex_t, ey_t, ez_t, v_t), "probe field/potential")
    except ZeroDivisionError:
        return dict(
            base,
            region="physical_half_space",
            E_N_C=None,
            V_V=None,
            status="domain_error",
            reason="on_or_unresolved_near_free_charge",
        )
    except (OverflowError, ValueError) as exc:
        return dict(
            base,
            region="physical_half_space",
            E_N_C=None,
            V_V=None,
            status="numerical_error",
            reason=str(exc),
        )

    try:
        with localcontext() as ctx:
            ctx.prec = 64
            k_dec = _coulomb_k_dec()
            e_out = [
                _dec_to_float_checked(k_dec * _frac_to_dec(ex_f), "E_N_C"),
                _dec_to_float_checked(k_dec * _frac_to_dec(ey_f), "E_N_C"),
                _dec_to_float_checked(k_dec * _frac_to_dec(ez_f), "E_N_C"),
            ]
            v_out = _dec_to_float_checked(k_dec * _frac_to_dec(v_f), "V_V")
    except (OverflowError, ValueError) as exc:
        return dict(
            base,
            region="physical_half_space",
            E_N_C=None,
            V_V=None,
            status="numerical_error",
            reason=str(exc),
        )
    return dict(
        base,
        region="physical_half_space",
        E_N_C=e_out,
        V_V=v_out,
        status="ok",
    )


def _evaluate_surface_probe(
    ident: str,
    position_m: tuple[float, float, float],
    plane: GroundedPlane,
    charges: list[tuple[FreePointCharge, tuple[Fraction, Fraction, Fraction]]],
) -> dict:
    p_frac = tuple(Fraction(x) for x in position_m)
    s_dec = plane.signed_distance_dec(p_frac)
    tol_member = plane.plane_membership_tolerance_dec(p_frac)
    if abs(s_dec) > tol_member:
        raise ValueError(
            f"surface_probe {ident} does not lie on the conducting plane (signed distance {float(s_dec):.3g} m)"
        )

    n_sq = plane.normal_sq_frac
    terms: list[tuple[Fraction, Fraction]] = []
    p_norm = math.hypot(*position_m)
    try:
        for ch, _ in charges:
            if ch.charge_C == 0.0:
                continue
            dot_i = plane.signed_dot_frac(ch.position_frac)
            disp = tuple(pi - ri for pi, ri in zip(p_frac, ch.position_frac))
            r2 = sum(c * c for c in disp)
            q_norm = math.hypot(*ch.position_m)
            with localcontext() as ctx:
                ctx.prec = 64
                tol_q = _RES_DEC * (Decimal.from_float(p_norm) + Decimal.from_float(q_norm))
                rho_d = _frac_to_dec(r2).sqrt()
                if rho_d <= tol_q:
                    raise ZeroDivisionError("surface_probe_unresolved_near_free_charge")
                if abs(s_dec) > _SURFACE_MEMBERSHIP_REL_TOL * rho_d:
                    raise ValueError("surface_probe offset unresolved relative to nearby free charge")
            # -q_i * d_i / r_i^3 = (-q_i * dot_i / r_i^2) / sqrt(n_sq * r_i^2)
            terms.append((-Fraction(ch.charge_C) * dot_i / r2, n_sq * r2))

        (sigma_unscaled_f,) = _sum_sqrt_terms_exact((terms,), "sigma_C_per_m2")
        with localcontext() as ctx:
            ctx.prec = 64
            sigma_d = _frac_to_dec(sigma_unscaled_f) / (Decimal(2) * _PI_DEC)
            n_norm_d = _frac_to_dec(n_sq).sqrt()
            n_unit_d = tuple(_frac_to_dec(c) / n_norm_d for c in plane.normal_frac)
            eps0_d = _frac_to_dec(Fraction(epsilon_0))
            en_d = sigma_d / eps0_d
            sigma_out = _dec_to_float_checked(sigma_d, "sigma_C_per_m2")
            e_vac_out = [_dec_to_float_checked(en_d * nu, "E_vacuum_side_N_C") for nu in n_unit_d]
    except ZeroDivisionError:
        return dict(
            probe_id=ident,
            position_m=list(position_m),
            V_surface_V=0.0,
            sigma_C_per_m2=None,
            E_vacuum_side_N_C=None,
            status="domain_error",
            reason="surface_probe_unresolved_near_free_charge",
        )
    except (OverflowError, ValueError) as exc:
        return dict(
            probe_id=ident,
            position_m=list(position_m),
            V_surface_V=0.0,
            sigma_C_per_m2=None,
            E_vacuum_side_N_C=None,
            status="numerical_error",
            reason=str(exc),
        )
    return dict(
        probe_id=ident,
        position_m=list(position_m),
        V_surface_V=0.0,
        sigma_C_per_m2=sigma_out,
        E_vacuum_side_N_C=e_vac_out,
        status="ok",
    )


def _evaluate_charge_force(
    ident: str,
    target: FreePointCharge,
    charges: list[tuple[FreePointCharge, tuple[Fraction, Fraction, Fraction]]],
) -> dict:
    p_frac = target.position_frac
    q_t = Fraction(target.charge_C)

    fi_x: list[tuple[Fraction, Fraction]] = []
    fi_y: list[tuple[Fraction, Fraction]] = []
    fi_z: list[tuple[Fraction, Fraction]] = []
    ff_x: list[tuple[Fraction, Fraction]] = []
    ff_y: list[tuple[Fraction, Fraction]] = []
    ff_z: list[tuple[Fraction, Fraction]] = []

    try:
        for ch, img_frac in charges:
            e_img, _ = _unscaled_point_term_exact(p_frac, img_frac, -ch.charge_C)
            fi_x.append((q_t * e_img[0][0], e_img[0][1]))
            fi_y.append((q_t * e_img[1][0], e_img[1][1]))
            fi_z.append((q_t * e_img[2][0], e_img[2][1]))
        for ch, _ in charges:
            if ch.id == target.id:
                continue
            e_other, _ = _unscaled_point_term_exact(p_frac, ch.position_frac, ch.charge_C)
            ff_x.append((q_t * e_other[0][0], e_other[0][1]))
            ff_y.append((q_t * e_other[1][0], e_other[1][1]))
            ff_z.append((q_t * e_other[2][0], e_other[2][1]))
        sums = _sum_sqrt_terms_exact(
            (fi_x, fi_y, fi_z, ff_x, ff_y, ff_z, fi_x + ff_x, fi_y + ff_y, fi_z + ff_z),
            "charge force",
        )
    except ZeroDivisionError:
        return dict(
            id=ident,
            charge_id=target.id,
            position_m=list(target.position_m),
            charge_C=target.charge_C,
            induced_force_N=None,
            other_free_charges_force_N=None,
            total_force_N=None,
            status="domain_error",
            reason="coincident_or_unresolved_near_other_free_charge",
        )
    except (OverflowError, ValueError) as exc:
        return dict(
            id=ident,
            charge_id=target.id,
            position_m=list(target.position_m),
            charge_C=target.charge_C,
            induced_force_N=None,
            other_free_charges_force_N=None,
            total_force_N=None,
            status="numerical_error",
            reason=str(exc),
        )

    try:
        with localcontext() as ctx:
            ctx.prec = 64
            k_dec = _coulomb_k_dec()
            f_ind = [_dec_to_float_checked(k_dec * _frac_to_dec(c), "induced_force_N") for c in sums[0:3]]
            f_free = [_dec_to_float_checked(k_dec * _frac_to_dec(c), "other_free_charges_force_N") for c in sums[3:6]]
            f_tot = [_dec_to_float_checked(k_dec * _frac_to_dec(c), "total_force_N") for c in sums[6:9]]
    except (OverflowError, ValueError) as exc:
        return dict(
            id=ident,
            charge_id=target.id,
            position_m=list(target.position_m),
            charge_C=target.charge_C,
            induced_force_N=None,
            other_free_charges_force_N=None,
            total_force_N=None,
            status="numerical_error",
            reason=str(exc),
        )
    return dict(
        id=ident,
        charge_id=target.id,
        position_m=list(target.position_m),
        charge_C=target.charge_C,
        induced_force_N=f_ind,
        other_free_charges_force_N=f_free,
        total_force_N=f_tot,
        status="ok",
    )


def _system_interaction_energy(
    charges: list[tuple[FreePointCharge, tuple[Fraction, Fraction, Fraction]]],
) -> tuple[float | None, str, str | None]:
    """Exact electrostatic assembly energy U = 1/2 sum_i q_i V_images(r_i) + sum_{i<j} k q_i q_j / r_ij."""
    terms: list[tuple[Fraction, Fraction]] = []
    half = Fraction(1, 2)
    try:
        for i, (ci, _) in enumerate(charges):
            if ci.charge_C == 0.0:
                continue
            qi = Fraction(ci.charge_C)
            for cj, img_j in charges:
                if cj.charge_C == 0.0:
                    continue
                _, (vc, vr2) = _unscaled_point_term_exact(ci.position_frac, img_j, -cj.charge_C)
                terms.append((half * qi * vc, vr2))
            for j in range(i + 1, len(charges)):
                cj, _ = charges[j]
                if cj.charge_C == 0.0:
                    continue
                _, (vc, vr2) = _unscaled_point_term_exact(ci.position_frac, cj.position_frac, cj.charge_C)
                terms.append((qi * vc, vr2))
        (u_unscaled_f,) = _sum_sqrt_terms_exact((terms,), "system_interaction_energy_J")
        with localcontext() as ctx:
            ctx.prec = 64
            k_dec = _coulomb_k_dec()
            u_out = _dec_to_float_checked(k_dec * _frac_to_dec(u_unscaled_f), "system_interaction_energy_J")
    except ZeroDivisionError:
        return None, "domain_error", "coincident_or_unresolved_free_charges"
    except (OverflowError, ValueError) as exc:
        return None, "numerical_error", str(exc)
    return u_out, "ok", None


def _optional_records(model: dict, key: str):
    records = model.get(key, [])
    if not isinstance(records, list):
        raise ValueError(f"{key} must be an array")
    seen = set()
    for record in records:
        ident = record.get("id") if isinstance(record, dict) else None
        if not isinstance(ident, str) or not re.fullmatch(ID_PATTERN, ident):
            raise ValueError(f"{key} id must match {ID_PATTERN}")
        if ident in seen:
            raise ValueError(f"duplicate {key} id: {ident}")
        seen.add(ident)
        yield ident, record


def evaluate(raw: bytes) -> dict:
    """Validate and evaluate a grounded_conducting_plane V1 model packet."""
    model = json.loads(
        raw.decode("utf-8"),
        object_pairs_hook=_no_duplicate_pairs,
        parse_float=_float_token,
        parse_constant=_float_token,
    )
    if not isinstance(model, dict):
        raise ValueError("grounded_conducting_plane model must be a JSON object")
    version = model.get("model_version")
    if type(version) is not int or version != MODEL_VERSION:
        raise ValueError("unsupported grounded_conducting_plane model_version")

    required = ("model_version", "kind", "plane", "free_charges")
    optional = ("probes", "surface_probes", "charge_force_observations")
    unknown = set(model) - (set(required) | set(optional))
    missing = set(required) - set(model)
    if unknown or missing:
        raise ValueError(f"unknown keys: {sorted(unknown)}; missing keys: {sorted(missing)}")
    if model["kind"] != KIND:
        raise ValueError(f"expected kind {KIND}")

    plane_rec = model["plane"]
    _keys(plane_rec, ("origin_m", "normal"), "plane")
    plane = GroundedPlane(origin_m=plane_rec["origin_m"], normal=plane_rec["normal"])

    charges: list[tuple[FreePointCharge, tuple[Fraction, Fraction, Fraction]]] = []
    charges_by_id: dict[str, FreePointCharge] = {}
    total_free_frac = Fraction(0)
    for ident, rec in _records(model, "free_charges"):
        _keys(rec, ("id", "position_m", "charge_C"), ident)
        pos = _vec(rec["position_m"], "position_m", BOUND_M)
        q = _number(rec["charge_C"], "charge_C")
        ch = FreePointCharge(id=ident, position_m=pos, charge_C=q)
        s_dec = plane.signed_distance_dec(ch.position_frac)
        tol = plane.plane_tolerance_dec(ch.position_frac)
        if s_dec <= tol:
            raise ValueError(
                f"free charge {ident} must lie strictly in the physical vacuum half-space (s > 0)"
            )
        img_frac = plane.reflect_frac(ch.position_frac)
        charges.append((ch, img_frac))
        charges_by_id[ident] = ch
        total_free_frac += Fraction(q)

    probe_requests = []
    for ident, rec in _optional_records(model, "probes"):
        _keys(rec, ("id", "position_m"), ident)
        probe_requests.append((ident, _vec(rec["position_m"], "position_m", BOUND_M)))

    surface_requests = []
    for ident, rec in _optional_records(model, "surface_probes"):
        _keys(rec, ("id", "position_m"), ident)
        surface_requests.append((ident, _vec(rec["position_m"], "position_m", BOUND_M)))

    force_requests = []
    for ident, rec in _optional_records(model, "charge_force_observations"):
        _keys(rec, ("id", "charge_id"), ident)
        cid = rec["charge_id"]
        if not isinstance(cid, str) or cid not in charges_by_id:
            raise ValueError(f"unknown charge_id in {ident}")
        force_requests.append((ident, charges_by_id[cid]))

    if not probe_requests and not surface_requests and not force_requests:
        raise ValueError("at least one of probes, surface_probes, or charge_force_observations must be nonempty")

    # Validate surface probes lie on the plane before reporting.
    surface_rows = [_evaluate_surface_probe(ident, pos, plane, charges) for ident, pos in surface_requests]
    probe_rows = [_evaluate_field_probe(ident, pos, plane, charges) for ident, pos in probe_requests]
    force_rows = [_evaluate_charge_force(ident, ch, charges) for ident, ch in force_requests]

    try:
        with localcontext() as ctx:
            ctx.prec = 64
            total_induced_C = _dec_to_float_checked(_frac_to_dec(-total_free_frac), "total_induced_charge_C")
    except (OverflowError, ValueError):
        total_induced_C = None

    u_sys, u_status, u_reason = _system_interaction_energy(charges)

    all_rows = [*probe_rows, *surface_rows, *force_rows]
    good = sum(r["status"] == "ok" for r in all_rows)
    if u_status != "ok" or total_induced_C is None:
        status = "partial" if good else "failed"
    else:
        status = "ok" if good == len(all_rows) else ("partial" if good else "failed")

    energy_block = dict(status=u_status, value_J=u_sys)
    if u_reason is not None:
        energy_block["reason"] = u_reason

    return dict(
        report_version=MODEL_VERSION,
        kind=KIND,
        boundary_condition="infinite_grounded_ideal_conductor",
        plane_potential_V=0.0,
        plane=dict(origin_m=list(plane.origin_m), unit_normal=list(plane.unit_normal)),
        input_sha256=hashlib.sha256(raw).hexdigest(),
        epsilon_0_F_per_m=epsilon_0,
        assumptions=ASSUMPTIONS,
        total_induced_charge_C=total_induced_C,
        system_interaction_energy=energy_block,
        probes=probe_rows,
        surface_probes=surface_rows,
        charge_force_observations=force_rows,
        status=status,
    )

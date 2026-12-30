"""Analytic electrostatics of free point charges outside an ideal conducting sphere.

Uses the exact Kelvin method of images over an arbitrary superposition of static
free point charges strictly outside the sphere (r > R), distinguishing three
conductor boundary conditions:
  - grounded (V_sphere = 0): each external free charge q_i at r_i (d_i > R)
    induces a mathematical Kelvin image q_i' = -q_i (R / d_i) at
    r_i' = c + (R^2 / d_i^2) (r_i - c). Total surface charge is
    Q_surface = sum_i q_i'.
  - isolated_neutral (Q_net = 0): adds a mathematical central image
    q_0 = -sum_i q_i' at the sphere center c so the total surface charge is
    conserved at 0 and the sphere floats to constant potential
    V_sphere = q_0 / (4 pi epsilon_0 R).
  - isolated_charged (Q_net prescribed): adds a mathematical central image
    q_0 = Q_net - sum_i q_i' at c so the total surface charge is Q_net and
    V_sphere = q_0 / (4 pi epsilon_0 R).

Interior (r < R): E = 0 and V = V_sphere (electrostatic equilibrium). Image
charges are a boundary-value construction valid only in the physical exterior
(r > R); they are never physical charges inside the conductor.

No PDE/BEM/FEM solver; static prescribed free charges only.
"""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, localcontext
from fractions import Fraction
import hashlib
import json
import math

from scipy.constants import epsilon_0

from ._conductor_common import (
    BOUND_M,
    FreePointCharge,
    PI_DEC as _PI_DEC,
    RES_DEC as _RES_DEC,
    coulomb_k_dec as _coulomb_k_dec,
    dec_to_float_checked as _dec_to_float_checked,
    frac_to_dec as _frac_to_dec,
    sum_sqrt_terms_exact as _sum_sqrt_terms_exact,
    unscaled_point_term_exact as _unscaled_point_term_exact,
)
from ._validation import (
    check_keys as _keys,
    float_token as _float_token,
    no_duplicate_pairs as _no_duplicate_pairs,
    number as _number,
    optional_records as _optional_records,
    records as _records,
    vec3 as _vec,
)

MODEL_VERSION = 1
KIND = "conducting_sphere"
BOUNDARIES = ("grounded", "isolated_neutral", "isolated_charged")
_SURFACE_MEMBERSHIP_REL_TOL = Decimal("1e-9")

ASSUMPTIONS = (
    "ideal conducting sphere with prescribed static free point charges strictly outside the sphere "
    "(r > R); explicitly distinguishes grounded (V = 0), isolated_neutral (Q_net = 0), and "
    "isolated_charged (prescribed Q_net) boundary conditions; Kelvin and central image charges are "
    "mathematical boundary-value constructions valid only in the physical exterior (r > R) and do "
    "not exist physically inside the conductor (r < R, where E = 0 and V = V_sphere); all conductor "
    "charge resides on r = R; system_interaction_energy is the assembly work bringing the free "
    "charges from infinity in the presence of the sphere (excluding the constant isolated-sphere "
    "self-energy k Q_net^2 / (2 R))."
)


@dataclass(frozen=True)
class ConductingSphere:
    """Ideal conducting sphere with center, radius, and explicit boundary condition."""

    center_m: tuple[float, float, float]
    radius_m: float
    boundary: str
    net_charge_C: float | None = None

    def __post_init__(self):
        center = _vec(self.center_m, "center_m", BOUND_M)
        radius = _number(self.radius_m, "radius_m")
        if not 0.0 < radius <= BOUND_M:
            raise ValueError("sphere radius_m must satisfy 0 < radius_m <= 1e5")
        c_norm = math.hypot(*center)
        with localcontext() as ctx:
            ctx.prec = 64
            if Decimal.from_float(radius) <= Decimal(4) * _RES_DEC * Decimal.from_float(c_norm):
                raise ValueError("sphere radius_m is unresolved relative to center_m")
        if self.boundary not in BOUNDARIES:
            raise ValueError(f"sphere boundary must be one of {BOUNDARIES}")
        if self.boundary == "isolated_charged":
            if self.net_charge_C is None:
                raise ValueError("isolated_charged sphere requires net_charge_C")
            q_net = _number(self.net_charge_C, "net_charge_C")
        elif self.boundary == "isolated_neutral":
            if self.net_charge_C is not None:
                raise ValueError("isolated_neutral sphere must not supply net_charge_C")
            q_net = 0.0
        else:
            if self.net_charge_C is not None:
                raise ValueError("grounded sphere must not supply net_charge_C")
            q_net = None
        object.__setattr__(self, "center_m", center)
        object.__setattr__(self, "radius_m", radius)
        object.__setattr__(self, "net_charge_C", q_net)

    @property
    def center_frac(self) -> tuple[Fraction, Fraction, Fraction]:
        return tuple(Fraction(x) for x in self.center_m)

    @property
    def radius_frac(self) -> Fraction:
        return Fraction(self.radius_m)

    @property
    def radius_sq_frac(self) -> Fraction:
        r = self.radius_frac
        return r * r

    def offset_frac(self, point_frac: tuple[Fraction, Fraction, Fraction]) -> tuple[Fraction, Fraction, Fraction]:
        return tuple(pi - ci for pi, ci in zip(point_frac, self.center_frac))

    def radial_distance_dec(self, point_frac: tuple[Fraction, Fraction, Fraction]) -> tuple[Fraction, Decimal]:
        disp = self.offset_frac(point_frac)
        r2 = sum(d * d for d in disp)
        with localcontext() as ctx:
            ctx.prec = 64
            r_dec = _frac_to_dec(r2).sqrt()
        return r2, r_dec

    def signed_radial_distance_dec(self, point_frac: tuple[Fraction, Fraction, Fraction]) -> tuple[Fraction, Decimal]:
        r2, r_dec = self.radial_distance_dec(point_frac)
        with localcontext() as ctx:
            ctx.prec = 64
            return r2, r_dec - Decimal.from_float(self.radius_m)

    def surface_tolerance_dec(self, point_frac: tuple[Fraction, Fraction, Fraction]) -> Decimal:
        """Conservative near-surface exclusion tolerance for general probes and free charges."""
        p_norm = math.hypot(*(float(x) for x in point_frac))
        c_norm = math.hypot(*self.center_m)
        with localcontext() as ctx:
            ctx.prec = 64
            return _RES_DEC * (
                Decimal.from_float(p_norm)
                + Decimal.from_float(c_norm)
                + Decimal.from_float(self.radius_m)
            )

    def surface_membership_tolerance_dec(self, point_frac: tuple[Fraction, Fraction, Fraction]) -> Decimal:
        """Stricter affirmative r = R membership tolerance for dedicated surface_probes.

        Uses coordinate-wise first-order float64 roundoff along the radial direction
        rather than the isotropic global-norm exclusion bound, capped at 1e-9 * radius_m.
        """
        disp = self.offset_frac(point_frac)
        _, r_dec = self.radial_distance_dec(point_frac)
        if r_dec == 0:
            return Decimal(0)
        with localcontext() as ctx:
            ctx.prec = 64
            radial_ulp = Decimal(0)
            for dk, pk, ck in zip(disp, point_frac, self.center_m):
                if dk == 0:
                    continue
                ulp_sum = Decimal.from_float(math.ulp(float(pk))) + Decimal.from_float(math.ulp(ck))
                radial_ulp += (abs(_frac_to_dec(dk)) / r_dec) * ulp_sum
            local_tol = Decimal(16) * (radial_ulp + Decimal.from_float(math.ulp(self.radius_m)))
            rel_cap = _SURFACE_MEMBERSHIP_REL_TOL * Decimal.from_float(self.radius_m)
        return min(local_tol, rel_cap)

    def kelvin_image_position_frac(
        self,
        point_frac: tuple[Fraction, Fraction, Fraction],
        d_sq: Fraction,
    ) -> tuple[Fraction, Fraction, Fraction]:
        """Exact rational Kelvin inversion r' = c + (R^2 / d^2) (r - c)."""
        disp = self.offset_frac(point_frac)
        scale = self.radius_sq_frac / d_sq
        return tuple(ci + scale * di for ci, di in zip(self.center_frac, disp))


@dataclass(frozen=True)
class _ChargeEntry:
    charge: FreePointCharge
    d_sq: Fraction
    img_frac: tuple[Fraction, Fraction, Fraction]


def _kelvin_image_terms_at(
    target_frac: tuple[Fraction, Fraction, Fraction],
    entry: _ChargeEntry,
    radius_frac: Fraction,
):
    """Exact (c, R) pairs for unscaled (E_x, E_y, E_z, V) from one Kelvin image."""
    if entry.charge.charge_C == 0.0:
        zero = (Fraction(0), Fraction(1))
        return (zero, zero, zero), zero
    disp = tuple(ti - si for ti, si in zip(target_frac, entry.img_frac))
    rho2 = sum(d * d for d in disp)
    t_norm = math.hypot(*(float(x) for x in target_frac))
    s_norm = math.hypot(*(float(x) for x in entry.img_frac))
    with localcontext() as ctx:
        ctx.prec = 64
        tol = _RES_DEC * (Decimal.from_float(t_norm) + Decimal.from_float(s_norm))
        rho_d = _frac_to_dec(rho2).sqrt()
    if rho_d <= tol:
        raise ZeroDivisionError("unresolved_near_kelvin_image")
    # q' = -q R / sqrt(d^2)
    # E_alpha = q' * disp_alpha / rho^3 = (-q R disp_alpha / rho^2) / sqrt(d^2 rho^2)
    # V = q' / rho = (-q R) / sqrt(d^2 rho^2)
    q_r = -Fraction(entry.charge.charge_C) * radius_frac
    rad_sq = entry.d_sq * rho2
    e_pairs = tuple((q_r * d / rho2, rad_sq) for d in disp)
    v_pair = (q_r, rad_sq)
    return e_pairs, v_pair


def _central_image_terms_at(
    target_frac: tuple[Fraction, Fraction, Fraction],
    sphere: ConductingSphere,
    q0_terms: list[tuple[Fraction, Fraction]],
):
    """Exact (c, R) pairs for unscaled (E_x, E_y, E_z, V) from central image q_0 at c."""
    if not q0_terms:
        return [], [], [], []
    disp = sphere.offset_frac(target_frac)
    r2 = sum(d * d for d in disp)
    ex: list[tuple[Fraction, Fraction]] = []
    ey: list[tuple[Fraction, Fraction]] = []
    ez: list[tuple[Fraction, Fraction]] = []
    v: list[tuple[Fraction, Fraction]] = []
    for coeff, rad_sq in q0_terms:
        if coeff == 0:
            continue
        eff_r = rad_sq * r2
        ex.append((coeff * disp[0] / r2, eff_r))
        ey.append((coeff * disp[1] / r2, eff_r))
        ez.append((coeff * disp[2] / r2, eff_r))
        v.append((coeff, eff_r))
    return ex, ey, ez, v


def _evaluate_field_probe(
    ident: str,
    position_m: tuple[float, float, float],
    sphere: ConductingSphere,
    entries: list[_ChargeEntry],
    q0_terms: list[tuple[Fraction, Fraction]],
    v_sphere_V: float | None,
    v_sphere_err: str | None,
) -> dict:
    p_frac = tuple(Fraction(x) for x in position_m)
    _, s_dec = sphere.signed_radial_distance_dec(p_frac)
    tol_sphere = sphere.surface_tolerance_dec(p_frac)
    base = dict(probe_id=ident, position_m=list(position_m), radial_distance_from_surface_m=float(s_dec))

    if s_dec < -tol_sphere:
        if v_sphere_V is None:
            return dict(
                base,
                region="conductor_interior",
                E_N_C=[0.0, 0.0, 0.0],
                V_V=None,
                status="numerical_error",
                reason=v_sphere_err or "unrepresentable sphere_potential_V",
            )
        return dict(
            base,
            region="conductor_interior",
            E_N_C=[0.0, 0.0, 0.0],
            V_V=v_sphere_V,
            status="ok",
        )

    if abs(s_dec) <= tol_sphere:
        return dict(
            base,
            region="conducting_surface",
            E_N_C=None,
            V_V=v_sphere_V,
            status="domain_error",
            reason="on_or_unresolved_near_conducting_sphere",
        )

    ex_t: list[tuple[Fraction, Fraction]] = []
    ey_t: list[tuple[Fraction, Fraction]] = []
    ez_t: list[tuple[Fraction, Fraction]] = []
    v_t: list[tuple[Fraction, Fraction]] = []
    r_frac = sphere.radius_frac
    try:
        for entry in entries:
            ef, vf = _unscaled_point_term_exact(p_frac, entry.charge.position_frac, entry.charge.charge_C)
            ek, vk = _kelvin_image_terms_at(p_frac, entry, r_frac)
            ex_t.extend((ef[0], ek[0]))
            ey_t.extend((ef[1], ek[1]))
            ez_t.extend((ef[2], ek[2]))
            v_t.extend((vf, vk))
        cx, cy, cz, cv = _central_image_terms_at(p_frac, sphere, q0_terms)
        ex_t.extend(cx)
        ey_t.extend(cy)
        ez_t.extend(cz)
        v_t.extend(cv)
        ex_f, ey_f, ez_f, v_f = _sum_sqrt_terms_exact((ex_t, ey_t, ez_t, v_t), "probe field/potential")
    except ZeroDivisionError:
        return dict(
            base,
            region="physical_exterior",
            E_N_C=None,
            V_V=None,
            status="domain_error",
            reason="on_or_unresolved_near_free_charge",
        )
    except (OverflowError, ValueError) as exc:
        return dict(
            base,
            region="physical_exterior",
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
            region="physical_exterior",
            E_N_C=None,
            V_V=None,
            status="numerical_error",
            reason=str(exc),
        )
    return dict(
        base,
        region="physical_exterior",
        E_N_C=e_out,
        V_V=v_out,
        status="ok",
    )


def _evaluate_surface_probe(
    ident: str,
    position_m: tuple[float, float, float],
    sphere: ConductingSphere,
    entries: list[_ChargeEntry],
    q0_terms: list[tuple[Fraction, Fraction]],
    v_sphere_V: float | None,
    v_sphere_err: str | None,
) -> dict:
    p_frac = tuple(Fraction(x) for x in position_m)
    r2_p, s_dec = sphere.signed_radial_distance_dec(p_frac)
    tol_member = sphere.surface_membership_tolerance_dec(p_frac)
    if abs(s_dec) > tol_member:
        raise ValueError(
            f"surface_probe {ident} does not lie on the conducting sphere (radial offset {float(s_dec):.3g} m)"
        )
    if v_sphere_V is None:
        return dict(
            probe_id=ident,
            position_m=list(position_m),
            V_surface_V=None,
            sigma_C_per_m2=None,
            E_vacuum_side_N_C=None,
            status="numerical_error",
            reason=v_sphere_err or "unrepresentable sphere_potential_V",
        )

    r_frac = sphere.radius_frac
    r2_frac = sphere.radius_sq_frac
    # sigma(p) = [ q_0 / R^2 - sum_i q_i (d_i^2 - R^2) / (R |p - r_i|^3) ] / (4 pi)
    terms: list[tuple[Fraction, Fraction]] = []
    for coeff, rad_sq in q0_terms:
        if coeff != 0:
            terms.append((coeff / r2_frac, rad_sq))

    p_norm = math.hypot(*position_m)
    try:
        for entry in entries:
            if entry.charge.charge_C == 0.0:
                continue
            disp = tuple(pi - ri for pi, ri in zip(p_frac, entry.charge.position_frac))
            rho2 = sum(c * c for c in disp)
            q_norm = math.hypot(*entry.charge.position_m)
            with localcontext() as ctx:
                ctx.prec = 64
                tol = _RES_DEC * (Decimal.from_float(p_norm) + Decimal.from_float(q_norm))
                rho_d = _frac_to_dec(rho2).sqrt()
            if rho_d <= tol:
                raise ZeroDivisionError("surface_probe_unresolved_near_free_charge")
            with localcontext() as ctx:
                ctx.prec = 64
                if abs(s_dec) > _SURFACE_MEMBERSHIP_REL_TOL * rho_d:
                    raise ValueError("surface_probe radial offset unresolved relative to nearby free charge")
            q_f = Fraction(entry.charge.charge_C)
            # -q_i (d_i^2 - R^2) / (R rho^3) = (-q_i (d_i^2 - R^2) / (R rho^2)) / sqrt(rho^2)
            terms.append((-q_f * (entry.d_sq - r2_frac) / (r_frac * rho2), rho2))

        (sigma_unscaled_f,) = _sum_sqrt_terms_exact((terms,), "sigma_C_per_m2")
        n_disp = sphere.offset_frac(p_frac)
        with localcontext() as ctx:
            ctx.prec = 64
            sigma_d = _frac_to_dec(sigma_unscaled_f) / (Decimal(4) * _PI_DEC)
            r_p_d = _frac_to_dec(r2_p).sqrt()
            n_unit_d = tuple(_frac_to_dec(c) / r_p_d for c in n_disp)
            eps0_d = _frac_to_dec(Fraction(epsilon_0))
            en_d = sigma_d / eps0_d
            sigma_out = _dec_to_float_checked(sigma_d, "sigma_C_per_m2")
            e_vac_out = [_dec_to_float_checked(en_d * nu, "E_vacuum_side_N_C") for nu in n_unit_d]
    except ZeroDivisionError:
        return dict(
            probe_id=ident,
            position_m=list(position_m),
            V_surface_V=v_sphere_V,
            sigma_C_per_m2=None,
            E_vacuum_side_N_C=None,
            status="domain_error",
            reason="surface_probe_unresolved_near_free_charge",
        )
    except (OverflowError, ValueError) as exc:
        return dict(
            probe_id=ident,
            position_m=list(position_m),
            V_surface_V=v_sphere_V,
            sigma_C_per_m2=None,
            E_vacuum_side_N_C=None,
            status="numerical_error",
            reason=str(exc),
        )
    return dict(
        probe_id=ident,
        position_m=list(position_m),
        V_surface_V=v_sphere_V,
        sigma_C_per_m2=sigma_out,
        E_vacuum_side_N_C=e_vac_out,
        status="ok",
    )


def _evaluate_charge_force(
    ident: str,
    target: FreePointCharge,
    sphere: ConductingSphere,
    entries: list[_ChargeEntry],
    q0_terms: list[tuple[Fraction, Fraction]],
) -> dict:
    p_frac = target.position_frac
    q_t = Fraction(target.charge_C)
    r_frac = sphere.radius_frac

    fc_x: list[tuple[Fraction, Fraction]] = []
    fc_y: list[tuple[Fraction, Fraction]] = []
    fc_z: list[tuple[Fraction, Fraction]] = []
    ff_x: list[tuple[Fraction, Fraction]] = []
    ff_y: list[tuple[Fraction, Fraction]] = []
    ff_z: list[tuple[Fraction, Fraction]] = []

    try:
        for entry in entries:
            ek, _ = _kelvin_image_terms_at(p_frac, entry, r_frac)
            fc_x.append((q_t * ek[0][0], ek[0][1]))
            fc_y.append((q_t * ek[1][0], ek[1][1]))
            fc_z.append((q_t * ek[2][0], ek[2][1]))
        cx, cy, cz, _ = _central_image_terms_at(p_frac, sphere, q0_terms)
        fc_x.extend((q_t * c, rad) for c, rad in cx)
        fc_y.extend((q_t * c, rad) for c, rad in cy)
        fc_z.extend((q_t * c, rad) for c, rad in cz)

        for entry in entries:
            if entry.charge.id == target.id:
                continue
            eo, _ = _unscaled_point_term_exact(p_frac, entry.charge.position_frac, entry.charge.charge_C)
            ff_x.append((q_t * eo[0][0], eo[0][1]))
            ff_y.append((q_t * eo[1][0], eo[1][1]))
            ff_z.append((q_t * eo[2][0], eo[2][1]))

        sums = _sum_sqrt_terms_exact(
            (fc_x, fc_y, fc_z, ff_x, ff_y, ff_z, fc_x + ff_x, fc_y + ff_y, fc_z + ff_z),
            "charge force",
        )
    except ZeroDivisionError:
        return dict(
            id=ident,
            charge_id=target.id,
            position_m=list(target.position_m),
            charge_C=target.charge_C,
            conductor_force_N=None,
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
            conductor_force_N=None,
            other_free_charges_force_N=None,
            total_force_N=None,
            status="numerical_error",
            reason=str(exc),
        )

    try:
        with localcontext() as ctx:
            ctx.prec = 64
            k_dec = _coulomb_k_dec()
            f_cond = [_dec_to_float_checked(k_dec * _frac_to_dec(c), "conductor_force_N") for c in sums[0:3]]
            f_free = [_dec_to_float_checked(k_dec * _frac_to_dec(c), "other_free_charges_force_N") for c in sums[3:6]]
            f_tot = [_dec_to_float_checked(k_dec * _frac_to_dec(c), "total_force_N") for c in sums[6:9]]
    except (OverflowError, ValueError) as exc:
        return dict(
            id=ident,
            charge_id=target.id,
            position_m=list(target.position_m),
            charge_C=target.charge_C,
            conductor_force_N=None,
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
        conductor_force_N=f_cond,
        other_free_charges_force_N=f_free,
        total_force_N=f_tot,
        status="ok",
    )


def _system_interaction_energy(
    sphere: ConductingSphere,
    entries: list[_ChargeEntry],
) -> tuple[float | None, str, str | None]:
    """Exact assembly work bringing free charges from infinity in the presence of the sphere.

    Grounded:
        U = (1/2) sum_{i,j} k q_i q_j' / |r_i - r_j'| + sum_{i<j} k q_i q_j / r_ij
    Isolated (fixed Q_net, including Q_net = 0 for isolated_neutral):
        U = U_grounded + k (q_0^2 - Q_net^2) / (2 R)
          = U_grounded + k [ sum_i Q_net q_i / d_i
                           + sum_i q_i^2 R / (2 d_i^2)
                           + sum_{i<j} q_i q_j R / (d_i d_j) ]
    Satisfies F_i = -grad_{r_i} U and U -> 0 as all free charges go to infinity.
    """
    terms: list[tuple[Fraction, Fraction]] = []
    half = Fraction(1, 2)
    r_frac = sphere.radius_frac
    is_isolated = sphere.boundary != "grounded"
    q_net_f = Fraction(sphere.net_charge_C) if (is_isolated and sphere.net_charge_C is not None) else Fraction(0)

    try:
        for i, ei in enumerate(entries):
            if ei.charge.charge_C == 0.0:
                continue
            qi = Fraction(ei.charge.charge_C)
            # Kelvin image terms: (1/2) q_i V_kelvin_j(r_i)
            for ej in entries:
                if ej.charge.charge_C == 0.0:
                    continue
                _, (vc, vr2) = _kelvin_image_terms_at(ei.charge.position_frac, ej, r_frac)
                terms.append((half * qi * vc, vr2))
            # Free-free pairwise terms
            for j in range(i + 1, len(entries)):
                ej = entries[j]
                if ej.charge.charge_C == 0.0:
                    continue
                _, (vc, vr2) = _unscaled_point_term_exact(
                    ei.charge.position_frac,
                    ej.charge.position_frac,
                    ej.charge.charge_C,
                )
                terms.append((qi * vc, vr2))
            # Isolated sphere central-image contribution: (q_0^2 - Q_net^2) / (2 R)
            if is_isolated:
                if q_net_f != 0:
                    terms.append((q_net_f * qi, ei.d_sq))
                terms.append((half * qi * qi * r_frac / ei.d_sq, Fraction(1)))
                for j in range(i + 1, len(entries)):
                    ej = entries[j]
                    if ej.charge.charge_C == 0.0:
                        continue
                    qj = Fraction(ej.charge.charge_C)
                    terms.append((qi * qj * r_frac, ei.d_sq * ej.d_sq))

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


def evaluate(raw: bytes) -> dict:
    """Validate and evaluate a conducting_sphere V1 model packet."""
    model = json.loads(
        raw.decode("utf-8"),
        object_pairs_hook=_no_duplicate_pairs,
        parse_float=_float_token,
        parse_constant=_float_token,
    )
    if not isinstance(model, dict):
        raise ValueError("conducting_sphere model must be a JSON object")
    version = model.get("model_version")
    if type(version) is not int or version != MODEL_VERSION:
        raise ValueError("unsupported conducting_sphere model_version")

    required = ("model_version", "kind", "sphere", "free_charges")
    optional = ("probes", "surface_probes", "charge_force_observations")
    unknown = set(model) - (set(required) | set(optional))
    missing = set(required) - set(model)
    if unknown or missing:
        raise ValueError(f"unknown keys: {sorted(unknown)}; missing keys: {sorted(missing)}")
    if model["kind"] != KIND:
        raise ValueError(f"expected kind {KIND}")

    sphere_rec = model["sphere"]
    if not isinstance(sphere_rec, dict):
        raise ValueError("sphere must be an object")
    allowed_sphere_keys = {"center_m", "radius_m", "boundary", "net_charge_C"}
    req_sphere_keys = {"center_m", "radius_m", "boundary"}
    s_unknown = set(sphere_rec) - allowed_sphere_keys
    s_missing = req_sphere_keys - set(sphere_rec)
    if s_unknown or s_missing:
        raise ValueError(f"sphere unknown keys: {sorted(s_unknown)}; missing keys: {sorted(s_missing)}")
    if sphere_rec["boundary"] == "isolated_charged" and "net_charge_C" not in sphere_rec:
        raise ValueError("isolated_charged sphere requires net_charge_C")
    if sphere_rec["boundary"] != "isolated_charged" and "net_charge_C" in sphere_rec:
        raise ValueError(f"{sphere_rec['boundary']} sphere must not supply net_charge_C")
    sphere = ConductingSphere(
        center_m=sphere_rec["center_m"],
        radius_m=sphere_rec["radius_m"],
        boundary=sphere_rec["boundary"],
        net_charge_C=sphere_rec.get("net_charge_C"),
    )

    entries: list[_ChargeEntry] = []
    charges_by_id: dict[str, FreePointCharge] = {}
    for ident, rec in _records(model, "free_charges"):
        _keys(rec, ("id", "position_m", "charge_C"), ident)
        pos = _vec(rec["position_m"], "position_m", BOUND_M)
        q = _number(rec["charge_C"], "charge_C")
        ch = FreePointCharge(id=ident, position_m=pos, charge_C=q)
        d_sq, s_dec = sphere.signed_radial_distance_dec(ch.position_frac)
        tol = sphere.surface_tolerance_dec(ch.position_frac)
        if s_dec <= tol:
            raise ValueError(
                f"free charge {ident} must lie strictly outside the conducting sphere (r > R)"
            )
        img_frac = sphere.kelvin_image_position_frac(ch.position_frac, d_sq)
        entries.append(_ChargeEntry(charge=ch, d_sq=d_sq, img_frac=img_frac))
        charges_by_id[ident] = ch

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

    r_frac = sphere.radius_frac
    # Kelvin image sum: Q_kelvin = sum_i (-q_i R / sqrt(d_i^2))
    kelvin_q_terms = [
        (-Fraction(e.charge.charge_C) * r_frac, e.d_sq)
        for e in entries
        if e.charge.charge_C != 0.0
    ]

    # Central image q_0 (zero for grounded; Q_net - Q_kelvin for isolated)
    q0_terms: list[tuple[Fraction, Fraction]] = []
    if sphere.boundary != "grounded":
        if sphere.net_charge_C:
            q0_terms.append((Fraction(sphere.net_charge_C), Fraction(1)))
        for e in entries:
            if e.charge.charge_C != 0.0:
                q0_terms.append((Fraction(e.charge.charge_C) * r_frac, e.d_sq))

    # Sphere potential V_sphere = k * q_0 / R (0.0 for grounded)
    v_sphere_V: float | None = 0.0
    v_sphere_err: str | None = None
    if sphere.boundary != "grounded":
        try:
            v_sphere_terms = [(c / r_frac, rad) for c, rad in q0_terms]
            (v_sph_unscaled,) = _sum_sqrt_terms_exact((v_sphere_terms,), "sphere_potential_V")
            with localcontext() as ctx:
                ctx.prec = 64
                v_sphere_V = _dec_to_float_checked(
                    _coulomb_k_dec() * _frac_to_dec(v_sph_unscaled),
                    "sphere_potential_V",
                )
        except (OverflowError, ValueError) as exc:
            v_sphere_V = None
            v_sphere_err = str(exc)

    # Total surface charge Q_surface = integral(sigma dA)
    total_surface_charge_C: float | None
    if sphere.boundary == "grounded":
        try:
            (q_ind_f,) = _sum_sqrt_terms_exact((kelvin_q_terms,), "total_surface_charge_C")
            with localcontext() as ctx:
                ctx.prec = 64
                total_surface_charge_C = _dec_to_float_checked(_frac_to_dec(q_ind_f), "total_surface_charge_C")
        except (OverflowError, ValueError):
            total_surface_charge_C = None
    else:
        total_surface_charge_C = 0.0 if sphere.boundary == "isolated_neutral" else sphere.net_charge_C

    # Isolated sphere self-energy k Q_net^2 / (2 R)
    self_energy_J: float | None = 0.0
    if sphere.boundary == "isolated_charged" and sphere.net_charge_C:
        try:
            q_net_f = Fraction(sphere.net_charge_C)
            u_self_unscaled = (q_net_f * q_net_f) / (Fraction(2) * r_frac)
            with localcontext() as ctx:
                ctx.prec = 64
                self_energy_J = _dec_to_float_checked(
                    _coulomb_k_dec() * _frac_to_dec(u_self_unscaled),
                    "isolated_sphere_self_energy_J",
                )
        except (OverflowError, ValueError):
            self_energy_J = None

    # Validate surface probes lie on the sphere before reporting.
    surface_rows = [
        _evaluate_surface_probe(ident, pos, sphere, entries, q0_terms, v_sphere_V, v_sphere_err)
        for ident, pos in surface_requests
    ]
    probe_rows = [
        _evaluate_field_probe(ident, pos, sphere, entries, q0_terms, v_sphere_V, v_sphere_err)
        for ident, pos in probe_requests
    ]
    force_rows = [
        _evaluate_charge_force(ident, ch, sphere, entries, q0_terms)
        for ident, ch in force_requests
    ]

    u_sys, u_status, u_reason = _system_interaction_energy(sphere, entries)

    all_rows = [*probe_rows, *surface_rows, *force_rows]
    good = sum(r["status"] == "ok" for r in all_rows)
    top_level_ok = (
        u_status == "ok"
        and total_surface_charge_C is not None
        and v_sphere_V is not None
        and self_energy_J is not None
    )
    if not top_level_ok:
        status = "partial" if good else "failed"
    else:
        status = "ok" if good == len(all_rows) else ("partial" if good else "failed")

    energy_block = dict(status=u_status, value_J=u_sys)
    if u_reason is not None:
        energy_block["reason"] = u_reason

    sphere_summary = dict(
        center_m=list(sphere.center_m),
        radius_m=sphere.radius_m,
        boundary=sphere.boundary,
        net_charge_C=sphere.net_charge_C,
    )

    return dict(
        report_version=MODEL_VERSION,
        kind=KIND,
        boundary_condition=f"ideal_conducting_sphere_{sphere.boundary}",
        sphere=sphere_summary,
        sphere_potential_V=v_sphere_V,
        total_surface_charge_C=total_surface_charge_C,
        isolated_sphere_self_energy_J=self_energy_J,
        input_sha256=hashlib.sha256(raw).hexdigest(),
        epsilon_0_F_per_m=epsilon_0,
        assumptions=ASSUMPTIONS,
        system_interaction_energy=energy_block,
        probes=probe_rows,
        surface_probes=surface_rows,
        charge_force_observations=force_rows,
        status=status,
    )

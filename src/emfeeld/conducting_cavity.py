"""Analytic electrostatics of free point charges inside a spherical conducting cavity.

Models a concentric ideal conducting spherical shell (inner cavity radius R_in,
outer shell radius R_out > R_in, center c) with an arbitrary superposition of
static free point charges strictly inside the cavity (r < R_in) and no external
free charges outside the shell. Explicitly distinguishes three boundary states:
  - grounded (V_conductor = 0): Q_inner = -sum_i q_i, Q_outer = 0; complete
    electrostatic shielding (E = 0, V = 0 for r > R_out).
  - isolated_neutral (net_conductor_charge_C = 0): Q_inner = -sum_i q_i,
    Q_outer = +sum_i q_i uniformly distributed on r = R_out;
    V_conductor = Q_outer / (4 pi epsilon_0 R_out); exterior field (r > R_out)
    equals a point charge Q_outer at c, independent of cavity charge positions.
  - isolated_charged (prescribed net_conductor_charge_C = Q_cond):
    Q_inner = -sum_i q_i, Q_outer = Q_cond + sum_i q_i uniformly on r = R_out;
    V_conductor = Q_outer / (4 pi epsilon_0 R_out).

Inside the cavity (r < R_in), each off-center free charge q_i at r_i (0 < d_i < R_in)
induces a mathematical Kelvin exterior image q_i' = -q_i (R_in / d_i) at
r_i' = c + (R_in^2 / d_i^2)(r_i - c). A centered charge (d_i = 0) induces zero
image electric field and exact constant image potential -q_i / (4 pi epsilon_0 R_in).
Inside the conducting wall (R_in < r < R_out), E = 0 and V = V_conductor.

Mathematical images are a boundary-value construction valid only inside the
cavity (r < R_in); they are never physical charges inside or outside the metal.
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
KIND = "conducting_cavity"
BOUNDARIES = ("grounded", "isolated_neutral", "isolated_charged")
SURFACES = ("inner", "outer")
_SURFACE_MEMBERSHIP_REL_TOL = Decimal("1e-9")

ASSUMPTIONS = (
    "concentric ideal conducting spherical shell (inner cavity radius R_in, outer radius R_out > R_in) "
    "with prescribed static free point charges strictly inside the cavity (r < R_in) and no external "
    "free charges; explicitly distinguishes grounded (V_conductor = 0), isolated_neutral "
    "(net_conductor_charge_C = 0), and isolated_charged (prescribed net_conductor_charge_C) boundaries; "
    "Kelvin exterior images are mathematical boundary-value constructions valid only for r < R_in and "
    "do not exist physically in the metal (R_in < r < R_out, where E = 0 and V = V_conductor) or "
    "exterior (r > R_out); all induced/net conductor charge resides on r = R_in and r = R_out."
)


@dataclass(frozen=True)
class ConductingCavityShell:
    """Concentric ideal conducting spherical shell with explicit boundary condition."""

    center_m: tuple[float, float, float]
    inner_radius_m: float
    outer_radius_m: float
    boundary: str
    net_conductor_charge_C: float | None = None

    def __post_init__(self):
        center = _vec(self.center_m, "center_m", BOUND_M)
        r_in = _number(self.inner_radius_m, "inner_radius_m")
        r_out = _number(self.outer_radius_m, "outer_radius_m")
        if not 0.0 < r_in <= BOUND_M:
            raise ValueError("cavity inner_radius_m must satisfy 0 < inner_radius_m <= 1e5")
        if not r_in < r_out <= BOUND_M:
            raise ValueError("shell outer_radius_m must satisfy inner_radius_m < outer_radius_m <= 1e5")
        c_norm = math.hypot(*center)
        with localcontext() as ctx:
            ctx.prec = 64
            r_in_d = Decimal.from_float(r_in)
            r_out_d = Decimal.from_float(r_out)
            c_norm_d = Decimal.from_float(c_norm)
            if r_in_d <= Decimal(4) * _RES_DEC * c_norm_d:
                raise ValueError("cavity inner_radius_m is unresolved relative to center_m")
            if (r_out_d - r_in_d) <= Decimal(4) * _RES_DEC * (c_norm_d + r_out_d):
                raise ValueError("shell wall thickness (outer_radius_m - inner_radius_m) is unresolved")
        if self.boundary not in BOUNDARIES:
            raise ValueError(f"cavity boundary must be one of {BOUNDARIES}")
        if self.boundary == "isolated_charged":
            if self.net_conductor_charge_C is None:
                raise ValueError("isolated_charged cavity requires net_conductor_charge_C")
            q_cond = _number(self.net_conductor_charge_C, "net_conductor_charge_C")
        elif self.boundary == "isolated_neutral":
            if self.net_conductor_charge_C is not None:
                raise ValueError("isolated_neutral cavity must not supply net_conductor_charge_C")
            q_cond = 0.0
        else:
            if self.net_conductor_charge_C is not None:
                raise ValueError("grounded cavity must not supply net_conductor_charge_C")
            q_cond = None
        object.__setattr__(self, "center_m", center)
        object.__setattr__(self, "inner_radius_m", r_in)
        object.__setattr__(self, "outer_radius_m", r_out)
        object.__setattr__(self, "net_conductor_charge_C", q_cond)

    @property
    def center_frac(self) -> tuple[Fraction, Fraction, Fraction]:
        return tuple(Fraction(x) for x in self.center_m)

    @property
    def r_in_frac(self) -> Fraction:
        return Fraction(self.inner_radius_m)

    @property
    def r_in_sq_frac(self) -> Fraction:
        r = self.r_in_frac
        return r * r

    @property
    def r_out_frac(self) -> Fraction:
        return Fraction(self.outer_radius_m)

    @property
    def r_out_sq_frac(self) -> Fraction:
        r = self.r_out_frac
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

    def surface_exclusion_tolerance_dec(
        self,
        point_frac: tuple[Fraction, Fraction, Fraction],
        radius_m: float,
    ) -> Decimal:
        """Conservative near-surface exclusion tolerance for general probes and free charges."""
        p_norm = math.hypot(*(float(x) for x in point_frac))
        c_norm = math.hypot(*self.center_m)
        with localcontext() as ctx:
            ctx.prec = 64
            return _RES_DEC * (
                Decimal.from_float(p_norm)
                + Decimal.from_float(c_norm)
                + Decimal.from_float(radius_m)
            )

    def surface_membership_tolerance_dec(
        self,
        point_frac: tuple[Fraction, Fraction, Fraction],
        radius_m: float,
    ) -> Decimal:
        """Stricter affirmative r = R membership tolerance for dedicated surface_probes.

        Uses coordinate-wise first-order float64 roundoff along the radial direction,
        capped at 1e-9 * radius_m.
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
            local_tol = Decimal(16) * (radial_ulp + Decimal.from_float(math.ulp(radius_m)))
            rel_cap = _SURFACE_MEMBERSHIP_REL_TOL * Decimal.from_float(radius_m)
        return min(local_tol, rel_cap)

    def kelvin_image_position_frac(
        self,
        point_frac: tuple[Fraction, Fraction, Fraction],
        d_sq: Fraction,
    ) -> tuple[Fraction, Fraction, Fraction] | None:
        """Exact rational Kelvin inversion r' = c + (R_in^2 / d^2) (r - c), or None if d == 0."""
        if d_sq == 0:
            return None
        disp = self.offset_frac(point_frac)
        scale = self.r_in_sq_frac / d_sq
        return tuple(ci + scale * di for ci, di in zip(self.center_frac, disp))


@dataclass(frozen=True)
class _CavityChargeEntry:
    charge: FreePointCharge
    d_sq: Fraction
    img_frac: tuple[Fraction, Fraction, Fraction] | None


def _kelvin_cavity_image_terms_at(
    target_frac: tuple[Fraction, Fraction, Fraction],
    entry: _CavityChargeEntry,
    r_in_frac: Fraction,
):
    """Exact (c, R) pairs for unscaled (E_x, E_y, E_z, V) from one cavity Kelvin image.

    For a centered charge (d_sq == 0), the Kelvin image recedes to infinity with
    exact E_img = (0, 0, 0) and exact constant V_img = -q / R_in everywhere in the cavity.
    """
    zero = (Fraction(0), Fraction(1))
    if entry.charge.charge_C == 0.0:
        return (zero, zero, zero), zero
    q_f = Fraction(entry.charge.charge_C)
    if entry.img_frac is None:
        return (zero, zero, zero), (-q_f / r_in_frac, Fraction(1))

    disp = tuple(ti - si for ti, si in zip(target_frac, entry.img_frac))
    rho2 = sum(d * d for d in disp)
    if rho2 == 0:
        raise ZeroDivisionError("unresolved_near_kelvin_image")
    # q' = -q R_in / sqrt(d^2)
    # E_alpha = q' * disp_alpha / rho^3 = (-q R_in disp_alpha / rho^2) / sqrt(d^2 rho^2)
    # V = q' / rho = (-q R_in) / sqrt(d^2 rho^2)
    q_r = -q_f * r_in_frac
    rad_sq = entry.d_sq * rho2
    e_pairs = tuple((q_r * d / rho2, rad_sq) for d in disp)
    v_pair = (q_r, rad_sq)
    return e_pairs, v_pair


def _evaluate_field_probe(
    ident: str,
    position_m: tuple[float, float, float],
    shell: ConductingCavityShell,
    entries: list[_CavityChargeEntry],
    q_outer_frac: Fraction,
    v_cond_V: float | None,
    v_cond_err: str | None,
) -> dict:
    p_frac = tuple(Fraction(x) for x in position_m)
    r2_p, r_dec = shell.radial_distance_dec(p_frac)
    with localcontext() as ctx:
        ctx.prec = 64
        s_in = r_dec - Decimal.from_float(shell.inner_radius_m)
        s_out = r_dec - Decimal.from_float(shell.outer_radius_m)
    tol_in = shell.surface_exclusion_tolerance_dec(p_frac, shell.inner_radius_m)
    tol_out = shell.surface_exclusion_tolerance_dec(p_frac, shell.outer_radius_m)
    base = dict(probe_id=ident, position_m=list(position_m), radial_distance_m=float(r_dec))

    # Region 2: on or unresolved near inner cavity surface
    if abs(s_in) <= tol_in:
        return dict(
            base,
            region="inner_conducting_surface",
            E_N_C=None,
            V_V=v_cond_V,
            status="domain_error",
            reason="on_or_unresolved_near_inner_cavity_surface",
        )

    # Region 3: strictly inside the conducting wall (R_in < r < R_out)
    if s_in > tol_in and s_out < -tol_out:
        if v_cond_V is None:
            return dict(
                base,
                region="conductor_wall",
                E_N_C=[0.0, 0.0, 0.0],
                V_V=None,
                status="numerical_error",
                reason=v_cond_err or "unrepresentable conductor_potential_V",
            )
        return dict(
            base,
            region="conductor_wall",
            E_N_C=[0.0, 0.0, 0.0],
            V_V=v_cond_V,
            status="ok",
        )

    # Region 4: on or unresolved near outer conducting surface
    if abs(s_out) <= tol_out:
        return dict(
            base,
            region="outer_conducting_surface",
            E_N_C=None,
            V_V=v_cond_V,
            status="domain_error",
            reason="on_or_unresolved_near_outer_conducting_surface",
        )

    # Region 5: strictly outside the conducting shell (r > R_out)
    if s_out > tol_out:
        if q_outer_frac == 0:
            return dict(
                base,
                region="physical_exterior",
                E_N_C=[0.0, 0.0, 0.0],
                V_V=0.0,
                status="ok",
            )
        disp = shell.offset_frac(p_frac)
        ex_t = [(q_outer_frac * disp[0] / r2_p, r2_p)]
        ey_t = [(q_outer_frac * disp[1] / r2_p, r2_p)]
        ez_t = [(q_outer_frac * disp[2] / r2_p, r2_p)]
        v_t = [(q_outer_frac, r2_p)]
        try:
            ex_f, ey_f, ez_f, v_f = _sum_sqrt_terms_exact((ex_t, ey_t, ez_t, v_t), "exterior probe field/potential")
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
        return dict(base, region="physical_exterior", E_N_C=e_out, V_V=v_out, status="ok")

    # Region 1: strictly inside the cavity (r < R_in)
    ex_t: list[tuple[Fraction, Fraction]] = []
    ey_t: list[tuple[Fraction, Fraction]] = []
    ez_t: list[tuple[Fraction, Fraction]] = []
    v_t: list[tuple[Fraction, Fraction]] = []
    if q_outer_frac != 0:
        # Constant conductor potential offset V_conductor = k * Q_outer / R_out
        v_t.append((q_outer_frac / shell.r_out_frac, Fraction(1)))

    r_in_frac = shell.r_in_frac
    try:
        for entry in entries:
            ef, vf = _unscaled_point_term_exact(p_frac, entry.charge.position_frac, entry.charge.charge_C)
            ek, vk = _kelvin_cavity_image_terms_at(p_frac, entry, r_in_frac)
            ex_t.extend((ef[0], ek[0]))
            ey_t.extend((ef[1], ek[1]))
            ez_t.extend((ef[2], ek[2]))
            v_t.extend((vf, vk))
        ex_f, ey_f, ez_f, v_f = _sum_sqrt_terms_exact((ex_t, ey_t, ez_t, v_t), "cavity probe field/potential")
    except ZeroDivisionError:
        return dict(
            base,
            region="cavity_interior",
            E_N_C=None,
            V_V=None,
            status="domain_error",
            reason="on_or_unresolved_near_free_charge",
        )
    except (OverflowError, ValueError) as exc:
        return dict(
            base,
            region="cavity_interior",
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
            region="cavity_interior",
            E_N_C=None,
            V_V=None,
            status="numerical_error",
            reason=str(exc),
        )
    return dict(base, region="cavity_interior", E_N_C=e_out, V_V=v_out, status="ok")


def _evaluate_surface_probe(
    ident: str,
    surface: str,
    position_m: tuple[float, float, float],
    shell: ConductingCavityShell,
    entries: list[_CavityChargeEntry],
    q_outer_frac: Fraction,
    v_cond_V: float | None,
    v_cond_err: str | None,
) -> dict:
    p_frac = tuple(Fraction(x) for x in position_m)
    r2_p, r_dec = shell.radial_distance_dec(p_frac)
    target_r = shell.inner_radius_m if surface == "inner" else shell.outer_radius_m
    with localcontext() as ctx:
        ctx.prec = 64
        s_dec = r_dec - Decimal.from_float(target_r)
    tol_member = shell.surface_membership_tolerance_dec(p_frac, target_r)
    if abs(s_dec) > tol_member:
        raise ValueError(
            f"surface_probe {ident} does not lie on the {surface} conducting surface (radial offset {float(s_dec):.3g} m)"
        )
    if v_cond_V is None:
        return dict(
            probe_id=ident,
            surface=surface,
            position_m=list(position_m),
            V_surface_V=None,
            sigma_C_per_m2=None,
            E_vacuum_side_N_C=None,
            status="numerical_error",
            reason=v_cond_err or "unrepresentable conductor_potential_V",
        )

    n_disp = shell.offset_frac(p_frac)
    if surface == "outer":
        try:
            with localcontext() as ctx:
                ctx.prec = 64
                sigma_d = _frac_to_dec(q_outer_frac / shell.r_out_sq_frac) / (Decimal(4) * _PI_DEC)
                r_p_d = _frac_to_dec(r2_p).sqrt()
                # Outward normal points into exterior vacuum (+r_hat).
                n_unit_d = tuple(_frac_to_dec(c) / r_p_d for c in n_disp)
                eps0_d = _frac_to_dec(Fraction(epsilon_0))
                en_d = sigma_d / eps0_d
                sigma_out = _dec_to_float_checked(sigma_d, "sigma_C_per_m2")
                e_vac_out = [_dec_to_float_checked(en_d * nu, "E_vacuum_side_N_C") for nu in n_unit_d]
        except (OverflowError, ValueError) as exc:
            return dict(
                probe_id=ident,
                surface=surface,
                position_m=list(position_m),
                V_surface_V=v_cond_V,
                sigma_C_per_m2=None,
                E_vacuum_side_N_C=None,
                status="numerical_error",
                reason=str(exc),
            )
        return dict(
            probe_id=ident,
            surface=surface,
            position_m=list(position_m),
            V_surface_V=v_cond_V,
            sigma_C_per_m2=sigma_out,
            E_vacuum_side_N_C=e_vac_out,
            status="ok",
        )

    # Inner cavity surface: sigma_in(p) = -(1 / 4pi) sum_i q_i (R_in^2 - d_i^2) / (R_in |p - r_i|^3)
    r_in_frac = shell.r_in_frac
    r_in_sq_frac = shell.r_in_sq_frac
    terms: list[tuple[Fraction, Fraction]] = []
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
                if abs(s_dec) > _SURFACE_MEMBERSHIP_REL_TOL * rho_d:
                    raise ValueError("surface_probe radial offset unresolved relative to nearby free charge")
            q_f = Fraction(entry.charge.charge_C)
            terms.append((-q_f * (r_in_sq_frac - entry.d_sq) / (r_in_frac * rho2), rho2))

        (sigma_unscaled_f,) = _sum_sqrt_terms_exact((terms,), "sigma_C_per_m2")
        with localcontext() as ctx:
            ctx.prec = 64
            sigma_d = _frac_to_dec(sigma_unscaled_f) / (Decimal(4) * _PI_DEC)
            r_p_d = _frac_to_dec(r2_p).sqrt()
            # Inward normal points into cavity vacuum (-r_hat).
            n_in_unit_d = tuple(-_frac_to_dec(c) / r_p_d for c in n_disp)
            eps0_d = _frac_to_dec(Fraction(epsilon_0))
            en_d = sigma_d / eps0_d
            sigma_out = _dec_to_float_checked(sigma_d, "sigma_C_per_m2")
            e_vac_out = [_dec_to_float_checked(en_d * nu, "E_vacuum_side_N_C") for nu in n_in_unit_d]
    except ZeroDivisionError:
        return dict(
            probe_id=ident,
            surface=surface,
            position_m=list(position_m),
            V_surface_V=v_cond_V,
            sigma_C_per_m2=None,
            E_vacuum_side_N_C=None,
            status="domain_error",
            reason="surface_probe_unresolved_near_free_charge",
        )
    except (OverflowError, ValueError) as exc:
        return dict(
            probe_id=ident,
            surface=surface,
            position_m=list(position_m),
            V_surface_V=v_cond_V,
            sigma_C_per_m2=None,
            E_vacuum_side_N_C=None,
            status="numerical_error",
            reason=str(exc),
        )
    return dict(
        probe_id=ident,
        surface=surface,
        position_m=list(position_m),
        V_surface_V=v_cond_V,
        sigma_C_per_m2=sigma_out,
        E_vacuum_side_N_C=e_vac_out,
        status="ok",
    )


def _evaluate_charge_force(
    ident: str,
    target: FreePointCharge,
    shell: ConductingCavityShell,
    entries: list[_CavityChargeEntry],
) -> dict:
    p_frac = target.position_frac
    q_t = Fraction(target.charge_C)
    r_in_frac = shell.r_in_frac

    fc_x: list[tuple[Fraction, Fraction]] = []
    fc_y: list[tuple[Fraction, Fraction]] = []
    fc_z: list[tuple[Fraction, Fraction]] = []
    ff_x: list[tuple[Fraction, Fraction]] = []
    ff_y: list[tuple[Fraction, Fraction]] = []
    ff_z: list[tuple[Fraction, Fraction]] = []

    try:
        for entry in entries:
            ek, _ = _kelvin_cavity_image_terms_at(p_frac, entry, r_in_frac)
            fc_x.append((q_t * ek[0][0], ek[0][1]))
            fc_y.append((q_t * ek[1][0], ek[1][1]))
            fc_z.append((q_t * ek[2][0], ek[2][1]))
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


def _cavity_interaction_energy(
    shell: ConductingCavityShell,
    entries: list[_CavityChargeEntry],
) -> tuple[float | None, str, str | None]:
    """Exact internal cavity interaction energy U_cavity = 1/2 sum_{i,j} q_i V_img_j(r_i) + sum_{i<j} k q_i q_j / r_ij.

    Satisfies F_i = -grad_{r_i} U_cavity for all three boundary conditions (outer shell
    field energy k Q_outer^2 / (2 R_out) is independent of cavity charge positions).
    """
    terms: list[tuple[Fraction, Fraction]] = []
    half = Fraction(1, 2)
    r_in_frac = shell.r_in_frac
    try:
        for i, ei in enumerate(entries):
            if ei.charge.charge_C == 0.0:
                continue
            qi = Fraction(ei.charge.charge_C)
            for ej in entries:
                if ej.charge.charge_C == 0.0:
                    continue
                _, (vc, vr2) = _kelvin_cavity_image_terms_at(ei.charge.position_frac, ej, r_in_frac)
                terms.append((half * qi * vc, vr2))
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
        (u_unscaled_f,) = _sum_sqrt_terms_exact((terms,), "cavity_interaction_energy_J")
        with localcontext() as ctx:
            ctx.prec = 64
            k_dec = _coulomb_k_dec()
            u_out = _dec_to_float_checked(k_dec * _frac_to_dec(u_unscaled_f), "cavity_interaction_energy_J")
    except ZeroDivisionError:
        return None, "domain_error", "coincident_or_unresolved_free_charges"
    except (OverflowError, ValueError) as exc:
        return None, "numerical_error", str(exc)
    return u_out, "ok", None


def evaluate(raw: bytes) -> dict:
    """Validate and evaluate a conducting_cavity V1 model packet."""
    model = json.loads(
        raw.decode("utf-8"),
        object_pairs_hook=_no_duplicate_pairs,
        parse_float=_float_token,
        parse_constant=_float_token,
    )
    if not isinstance(model, dict):
        raise ValueError("conducting_cavity model must be a JSON object")
    version = model.get("model_version")
    if type(version) is not int or version != MODEL_VERSION:
        raise ValueError("unsupported conducting_cavity model_version")

    required = ("model_version", "kind", "cavity", "free_charges")
    optional = ("probes", "surface_probes", "charge_force_observations")
    unknown = set(model) - (set(required) | set(optional))
    missing = set(required) - set(model)
    if unknown or missing:
        raise ValueError(f"unknown keys: {sorted(unknown)}; missing keys: {sorted(missing)}")
    if model["kind"] != KIND:
        raise ValueError(f"expected kind {KIND}")

    cav_rec = model["cavity"]
    if not isinstance(cav_rec, dict):
        raise ValueError("cavity must be an object")
    allowed_cav_keys = {"center_m", "inner_radius_m", "outer_radius_m", "boundary", "net_conductor_charge_C"}
    req_cav_keys = {"center_m", "inner_radius_m", "outer_radius_m", "boundary"}
    c_unknown = set(cav_rec) - allowed_cav_keys
    c_missing = req_cav_keys - set(cav_rec)
    if c_unknown or c_missing:
        raise ValueError(f"cavity unknown keys: {sorted(c_unknown)}; missing keys: {sorted(c_missing)}")
    if cav_rec["boundary"] == "isolated_charged" and "net_conductor_charge_C" not in cav_rec:
        raise ValueError("isolated_charged cavity requires net_conductor_charge_C")
    if cav_rec["boundary"] != "isolated_charged" and "net_conductor_charge_C" in cav_rec:
        raise ValueError(f"{cav_rec['boundary']} cavity must not supply net_conductor_charge_C")
    shell = ConductingCavityShell(
        center_m=cav_rec["center_m"],
        inner_radius_m=cav_rec["inner_radius_m"],
        outer_radius_m=cav_rec["outer_radius_m"],
        boundary=cav_rec["boundary"],
        net_conductor_charge_C=cav_rec.get("net_conductor_charge_C"),
    )

    entries: list[_CavityChargeEntry] = []
    charges_by_id: dict[str, FreePointCharge] = {}
    q_free_sum = Fraction(0)
    for ident, rec in _records(model, "free_charges"):
        _keys(rec, ("id", "position_m", "charge_C"), ident)
        pos = _vec(rec["position_m"], "position_m", BOUND_M)
        q = _number(rec["charge_C"], "charge_C")
        ch = FreePointCharge(id=ident, position_m=pos, charge_C=q)
        d_sq, r_dec = shell.radial_distance_dec(ch.position_frac)
        with localcontext() as ctx:
            ctx.prec = 64
            s_in = r_dec - Decimal.from_float(shell.inner_radius_m)
        tol_in = shell.surface_exclusion_tolerance_dec(ch.position_frac, shell.inner_radius_m)
        if s_in >= -tol_in:
            raise ValueError(
                f"free charge {ident} must lie strictly inside the spherical cavity (r < inner_radius_m)"
            )
        img_frac = shell.kelvin_image_position_frac(ch.position_frac, d_sq)
        entries.append(_CavityChargeEntry(charge=ch, d_sq=d_sq, img_frac=img_frac))
        charges_by_id[ident] = ch
        q_free_sum += Fraction(q)

    probe_requests = []
    for ident, rec in _optional_records(model, "probes"):
        _keys(rec, ("id", "position_m"), ident)
        probe_requests.append((ident, _vec(rec["position_m"], "position_m", BOUND_M)))

    surface_requests = []
    for ident, rec in _optional_records(model, "surface_probes"):
        _keys(rec, ("id", "surface", "position_m"), ident)
        surf = rec["surface"]
        if surf not in SURFACES:
            raise ValueError(f"surface_probe {ident} surface must be one of {SURFACES}")
        surface_requests.append((ident, surf, _vec(rec["position_m"], "position_m", BOUND_M)))

    force_requests = []
    for ident, rec in _optional_records(model, "charge_force_observations"):
        _keys(rec, ("id", "charge_id"), ident)
        cid = rec["charge_id"]
        if not isinstance(cid, str) or cid not in charges_by_id:
            raise ValueError(f"unknown charge_id in {ident}")
        force_requests.append((ident, charges_by_id[cid]))

    if not probe_requests and not surface_requests and not force_requests:
        raise ValueError("at least one of probes, surface_probes, or charge_force_observations must be nonempty")

    q_inner_frac = -q_free_sum
    if shell.boundary == "grounded":
        q_outer_frac = Fraction(0)
    else:
        q_cond_frac = Fraction(shell.net_conductor_charge_C) if shell.net_conductor_charge_C is not None else Fraction(0)
        q_outer_frac = q_cond_frac + q_free_sum

    # Exact top-level scalar physical totals
    try:
        with localcontext() as ctx:
            ctx.prec = 64
            q_inner_C: float | None = _dec_to_float_checked(_frac_to_dec(q_inner_frac), "inner_surface_charge_C")
    except (OverflowError, ValueError):
        q_inner_C = None

    try:
        with localcontext() as ctx:
            ctx.prec = 64
            q_outer_C: float | None = _dec_to_float_checked(_frac_to_dec(q_outer_frac), "outer_surface_charge_C")
    except (OverflowError, ValueError):
        q_outer_C = None

    v_cond_V: float | None = 0.0
    v_cond_err: str | None = None
    if q_outer_frac != 0:
        try:
            with localcontext() as ctx:
                ctx.prec = 64
                v_cond_V = _dec_to_float_checked(
                    _coulomb_k_dec() * _frac_to_dec(q_outer_frac / shell.r_out_frac),
                    "conductor_potential_V",
                )
        except (OverflowError, ValueError) as exc:
            v_cond_V = None
            v_cond_err = str(exc)

    outer_energy_J: float | None = 0.0
    if q_outer_frac != 0:
        try:
            with localcontext() as ctx:
                ctx.prec = 64
                u_out_unscaled = (q_outer_frac * q_outer_frac) / (Fraction(2) * shell.r_out_frac)
                outer_energy_J = _dec_to_float_checked(
                    _coulomb_k_dec() * _frac_to_dec(u_out_unscaled),
                    "outer_field_energy_J",
                )
        except (OverflowError, ValueError):
            outer_energy_J = None

    # Validate surface probes lie on their declared surface before reporting.
    surface_rows = [
        _evaluate_surface_probe(ident, surf, pos, shell, entries, q_outer_frac, v_cond_V, v_cond_err)
        for ident, surf, pos in surface_requests
    ]
    probe_rows = [
        _evaluate_field_probe(ident, pos, shell, entries, q_outer_frac, v_cond_V, v_cond_err)
        for ident, pos in probe_requests
    ]
    force_rows = [
        _evaluate_charge_force(ident, ch, shell, entries)
        for ident, ch in force_requests
    ]

    u_cav, u_status, u_reason = _cavity_interaction_energy(shell, entries)

    all_rows = [*probe_rows, *surface_rows, *force_rows]
    good = sum(r["status"] == "ok" for r in all_rows)
    top_level_ok = (
        u_status == "ok"
        and q_inner_C is not None
        and q_outer_C is not None
        and v_cond_V is not None
        and outer_energy_J is not None
    )
    if not top_level_ok:
        status = "partial" if good else "failed"
    else:
        status = "ok" if good == len(all_rows) else ("partial" if good else "failed")

    energy_block = dict(status=u_status, value_J=u_cav)
    if u_reason is not None:
        energy_block["reason"] = u_reason

    cavity_summary = dict(
        center_m=list(shell.center_m),
        inner_radius_m=shell.inner_radius_m,
        outer_radius_m=shell.outer_radius_m,
        boundary=shell.boundary,
        net_conductor_charge_C=shell.net_conductor_charge_C,
    )

    return dict(
        report_version=MODEL_VERSION,
        kind=KIND,
        boundary_condition=f"ideal_conducting_cavity_{shell.boundary}",
        cavity=cavity_summary,
        conductor_potential_V=v_cond_V,
        inner_surface_charge_C=q_inner_C,
        outer_surface_charge_C=q_outer_C,
        outer_field_energy_J=outer_energy_J,
        input_sha256=hashlib.sha256(raw).hexdigest(),
        epsilon_0_F_per_m=epsilon_0,
        assumptions=ASSUMPTIONS,
        cavity_interaction_energy=energy_block,
        probes=probe_rows,
        surface_probes=surface_rows,
        charge_force_observations=force_rows,
        status=status,
    )

"""Static prescribed sources. SI everywhere; field = -gradient(potential)."""
from dataclasses import dataclass
from fractions import Fraction
import math
from typing import Protocol
import numpy as np
from scipy.constants import G, epsilon_0

K = 1.0 / (4.0 * np.pi * epsilon_0)
KINDS = ("electric", "gravity")


class DomainError(ValueError):
    """An evaluation is undefined or its geometric side is numerically unresolved."""


def _gamma(operations):
    # Deliberately use eps (twice round-to-nearest unit roundoff). No metre floor.
    neps = operations * np.finfo(float).eps
    return neps / (1.0 - neps)


def _cross_magnitudes(a, b):
    """Absolute product sums for each component of a cross product."""
    return (a[..., [1, 2, 0]] * b[..., [2, 0, 1]]
            + a[..., [2, 0, 1]] * b[..., [1, 2, 0]])


def _reject_unresolved(distance, uncertainty, description):
    if (np.any(~np.isfinite(distance)) or np.any(~np.isfinite(uncertainty))
            or np.any(np.abs(distance) <= uncertainty)):
        raise DomainError(description + "; on boundary or numerically unresolved")


def scalar(value, name, *, positive=False):
    if isinstance(value, (bool, np.bool_)) or not np.isscalar(value):
        raise ValueError(f"{name} must be a finite real scalar")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite real scalar") from exc
    if not np.isfinite(result) or (positive and result <= 0):
        raise ValueError(f"{name} must be finite" + (" and positive" if positive else ""))
    return result


def vector(value, name):
    result = np.asarray(value, dtype=float)
    if result.shape != (3,) or not np.isfinite(result).all():
        raise ValueError(f"{name} must contain three finite components")
    return tuple(float(x) for x in result)


def positions(value):
    result = np.asarray(value, dtype=float)
    if result.ndim < 1 or result.shape[-1] != 3 or not np.isfinite(result).all():
        raise ValueError("positions must have shape (..., 3) and be finite")
    return result


def check_kind(kind):
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}")


class Field(Protocol):
    kind: str
    trajectory_safe: bool

    def field(self, points): ...
    def potential(self, points): ...


def _potential_coefficient(kind, strength, distance, *, interior_factor=None, distance_exponent=0):
    """Evaluate +/-G*m/d or k*q/d without spurious intermediate underflow.

    Float64 source strengths, the physical constant and the distance are all
    admitted as finite numbers, but their product may not be representable on
    its own even when the final potential is. frexp/ldexp preserve exponents
    until the final physically meaningful result is formed. They do not soften
    a singularity or suppress a genuinely nonfinite answer.
    """
    coefficient_m, coefficient_e = math.frexp(K if kind == "electric" else -G)
    strength_m, strength_e = math.frexp(strength)
    distance_m, distance_e = np.frexp(distance)
    fraction = coefficient_m * strength_m / distance_m
    if interior_factor is not None:
        fraction = fraction * interior_factor
    return np.ldexp(fraction, coefficient_e + strength_e - distance_e - distance_exponent)


def _radial_field(kind, strength, displacement, distance):
    """Stable k*q*d/r^3 or -G*m*d/r^3, for a positive physical scale r.

    In particular, directly cubing a subnormal/small metre scale underflows
    even when the actual vector field is finite. Extract powers of two from
    each input separately instead of forming r^3 or a possibly zero source
    coefficient first. All physical inside/outside source laws are unchanged.
    """
    coefficient_m, coefficient_e = math.frexp(K if kind == "electric" else -G)
    strength_m, strength_e = math.frexp(strength)
    displacement_m, displacement_e = np.frexp(displacement)
    distance_m, distance_e = np.frexp(distance)
    fraction = coefficient_m * strength_m * displacement_m / (
        distance_m[..., None] * distance_m[..., None] * distance_m[..., None])
    exponent = coefficient_e + strength_e + displacement_e - 3 * distance_e[..., None]
    return np.ldexp(fraction, exponent)


def _line_field_exact_point(kind, strength, center, direction, point):
    """Exact-rational 2*k*lambda*(a x (d x a))/|d x a|^2 with exact near-axis guard."""
    dx = Fraction(float(point[0])) - Fraction(float(center[0]))
    dy = Fraction(float(point[1])) - Fraction(float(center[1]))
    dz = Fraction(float(point[2])) - Fraction(float(center[2]))
    ax, ay, az = (Fraction(float(x)) for x in direction)
    cx = dy * az - dz * ay
    cy = dz * ax - dx * az
    cz = dx * ay - dy * ax
    cross_sq = cx * cx + cy * cy + cz * cz
    # Preserve the established near-axis / singularity guard in exact arithmetic.
    g2 = Fraction(_gamma(2))
    g16 = Fraction(_gamma(16))
    err = tuple(g2 * (abs(Fraction(float(pi))) + abs(Fraction(float(ci)))) for pi, ci in zip(point, center))
    ad = (abs(dx), abs(dy), abs(dz))
    aa = (abs(ax), abs(ay), abs(az))
    ce = (
        g16 * (ad[1] * aa[2] + ad[2] * aa[1]) + (err[1] * aa[2] + err[2] * aa[1]),
        g16 * (ad[2] * aa[0] + ad[0] * aa[2]) + (err[2] * aa[0] + err[0] * aa[2]),
        g16 * (ad[0] * aa[1] + ad[1] * aa[0]) + (err[0] * aa[1] + err[1] * aa[0]),
    )
    ce_sq = ce[0] * ce[0] + ce[1] * ce[1] + ce[2] * ce[2]
    if cross_sq == 0 or cross_sq <= ce_sq:
        raise DomainError("line-source field is singular on its axis; on boundary or numerically unresolved")
    px = ay * cz - az * cy
    py = az * cx - ax * cz
    pz = ax * cy - ay * cx
    coeff = Fraction(2.0 * (K if kind == "electric" else -G)) * Fraction(float(strength))
    out = [0.0, 0.0, 0.0]
    any_exact_nonzero = False
    for idx, comp in enumerate((px, py, pz)):
        if comp == 0:
            continue
        any_exact_nonzero = True
        exact = coeff * comp / cross_sq
        try:
            val = float(exact)
        except OverflowError as exc:
            raise FloatingPointError("line-source field overflowed float64") from exc
        if not math.isfinite(val):
            raise FloatingPointError("nonfinite line-source field")
        out[idx] = val
    if any_exact_nonzero and out == [0.0, 0.0, 0.0]:
        raise FloatingPointError("nonzero line-source field underflowed to zero")
    return np.asarray(out, dtype=float)


def _line_field(kind, strength, perpendicular, rho):
    """Stable 2*k*lambda*d/rho^2 or -2*G*lambda*d/rho^2 using frexp/ldexp scaling."""
    coeff_m, coeff_e = math.frexp(2.0 * (K if kind == "electric" else -G))
    strength_m, strength_e = math.frexp(strength)
    disp_m, disp_e = np.frexp(perpendicular)
    rho_m, rho_e = np.frexp(rho)
    fraction = coeff_m * strength_m * disp_m / (rho_m[..., None] * rho_m[..., None])
    exponent = coeff_e + strength_e + disp_e - 2 * rho_e[..., None]
    with np.errstate(over="raise", invalid="raise", under="ignore"):
        result = np.ldexp(fraction, exponent)
    nonzero_vec = np.any(perpendicular != 0.0, axis=-1) & (strength != 0.0)
    zero_out = np.all(result == 0.0, axis=-1)
    if np.any(nonzero_vec & zero_out):
        raise FloatingPointError("nonzero line-source field underflowed to zero")
    return result


def _line_potential(kind, strength, rho, reference_radius):
    """Stable -2*k*lambda*ln(rho/r0) or 2*G*lambda*ln(rho/r0) without quotient overflow/underflow.

    Uses Sterbenz-exact subtraction log1p((rho - r0) / r0) whenever rho is within
    a factor of two of reference_radius, and exponent-decomposed log outside that range.
    """
    rho_m, rho_e = np.frexp(rho)
    ref_m, ref_e = math.frexp(reference_radius)
    de = rho_e - ref_e
    # Exact Sterbenz condition: 0.5 * r0 <= rho <= 2.0 * r0 without multiplying r0.
    sterbenz = (de == 0) | ((de == 1) & (rho_m <= ref_m)) | ((de == -1) & (rho_m >= ref_m))
    if np.ndim(rho) == 0:
        if sterbenz:
            log_ratio = np.asarray(math.log1p((float(rho) - reference_radius) / reference_radius), dtype=float)
        else:
            log_ratio = np.asarray(math.log(float(rho_m) / ref_m) + int(de) * math.log(2.0), dtype=float)
    else:
        log_ratio = np.empty_like(rho, dtype=float)
        if np.any(sterbenz):
            log_ratio[sterbenz] = np.log1p((rho[sterbenz] - reference_radius) / reference_radius)
        far = ~sterbenz
        if np.any(far):
            log_ratio[far] = np.log(rho_m[far] / ref_m) + de[far] * math.log(2.0)
    coeff_m, coeff_e = math.frexp(-2.0 * (K if kind == "electric" else -G))
    strength_m, strength_e = math.frexp(strength)
    log_m, log_e = np.frexp(log_ratio)
    fraction = coeff_m * strength_m * log_m
    exponent = coeff_e + strength_e + log_e
    with np.errstate(over="raise", invalid="raise", under="ignore"):
        result = np.ldexp(fraction, exponent)
    nonzero_in = (log_ratio != 0.0) & (strength != 0.0)
    if np.any(nonzero_in & (result == 0.0)):
        raise FloatingPointError("nonzero line-source potential underflowed to zero")
    return result


@dataclass(frozen=True)
class Source:
    """strength: C/kg, C/m or kg/m for lines, C/m^2 or kg/m^2 for planes."""
    kind: str
    strength: float
    center: tuple = (0.0, 0.0, 0.0)
    trajectory_safe = True

    def __post_init__(self):
        check_kind(self.kind)
        strength = scalar(self.strength, "strength")
        if self.kind == "gravity" and strength < 0:
            raise ValueError("negative gravitational source mass/density is not supported")
        object.__setattr__(self, "strength", strength)
        object.__setattr__(self, "center", vector(self.center, "center"))

    @property
    def coefficient(self):
        return (K if self.kind == "electric" else -G) * self.strength

    def displacement(self, points):
        return positions(points) - self.center

    def _displacement_with_error(self, points):
        p = positions(points)
        # Componentwise allowance for input-coordinate/subtraction roundoff.
        error = _gamma(2) * (np.abs(p) + np.abs(self.center))
        return p - self.center, error


@dataclass(frozen=True)
class PointSource(Source):
    def potential(self, points):
        if not self.strength:
            return np.zeros(positions(points).shape[:-1])
        p = positions(points)
        with np.errstate(over="ignore", under="ignore"):
            delta = p - self.center
            r = np.hypot.reduce(delta, axis=-1)
        if np.any(r == 0):
            raise DomainError("point-source potential is singular at its center")
        oversized = np.isinf(r)
        subnormal = r < np.finfo(float).tiny
        if not np.any(oversized | subnormal):
            return _potential_coefficient(self.kind, self.strength, r)
        # Divide coordinates by four before subtraction. Even the diagonal
        # between opposite corners of the binary64 cube fits at this scale.
        with np.errstate(under="ignore"):
            scaled = p[oversized] * 0.25 - np.asarray(self.center) * 0.25
        r = np.array(r, copy=True)
        r[oversized] = np.hypot.reduce(scaled, axis=-1)
        if np.any(subnormal):
            r[subnormal] = np.hypot.reduce(np.ldexp(delta[subnormal], 1022), axis=-1)
        return _potential_coefficient(self.kind, self.strength, r,
                                      distance_exponent=2 * oversized - 1022 * subnormal)

    def field(self, points):
        if not self.strength:
            return np.zeros_like(positions(points))
        d = self.displacement(points)
        r = np.hypot.reduce(d, axis=-1)
        if np.any(r == 0):
            raise DomainError("point-source field is singular at its center")
        return _radial_field(self.kind, self.strength, d, r)


@dataclass(frozen=True)
class SolidSphere(Source):
    """Uniform, prescribed volume density; no hard-surface collision implied."""
    radius: float = 1.0

    def __post_init__(self):
        super().__post_init__()
        object.__setattr__(self, "radius", scalar(self.radius, "radius", positive=True))

    def potential(self, points):
        # hypot avoids the squared-distance underflow in np.linalg.norm at
        # representable subnormal metre scales. Select first; never evaluate an
        # unused interior formula while probing far outside a tiny sphere.
        r = np.hypot.reduce(self.displacement(points), axis=-1)
        if not self.strength:
            return np.zeros_like(r)
        inside = r <= self.radius
        result = np.empty_like(r)
        if np.any(inside):
            ratio = r[inside] / self.radius
            weight = (3 - ratio * ratio) / 2
            result[inside] = _potential_coefficient(
                self.kind, self.strength, self.radius, interior_factor=weight)
        if np.any(~inside):
            result[~inside] = _potential_coefficient(
                self.kind, self.strength, r[~inside])
        return result

    def field(self, points):
        d = self.displacement(points)
        if not self.strength:
            return np.zeros_like(d)
        r = np.hypot.reduce(d, axis=-1)
        return _radial_field(self.kind, self.strength, d,
                                    np.maximum(r, self.radius))


@dataclass(frozen=True)
class SphericalShell(SolidSphere):
    """Uniform thin shell. Field at the ideal sheet itself is not assigned."""
    trajectory_safe = False

    def potential(self, points):
        r = np.hypot.reduce(self.displacement(points), axis=-1)
        if not self.strength:
            return np.zeros_like(r)
        return _potential_coefficient(self.kind, self.strength,
                                              np.maximum(r, self.radius))

    def field(self, points):
        d, error = self._displacement_with_error(points)
        if not self.strength:
            return np.zeros_like(d)
        r = np.hypot.reduce(d, axis=-1)
        uncertainty = np.hypot.reduce(error, axis=-1) + _gamma(8) * (r + self.radius)
        _reject_unresolved(r - self.radius, uncertainty,
                           "shell field has two one-sided limits at its surface")
        # No eager evaluation of a meaningless interior field or a denominator
        # whose cube underflows. Leave the true one-sided sheet undefined.
        outside = r > self.radius
        result = np.zeros_like(d)
        if np.any(outside):
            result[outside] = _radial_field(self.kind, self.strength,
                                                    d[outside], r[outside])
        return result


@dataclass(frozen=True)
class InfiniteLine(Source):
    direction: tuple = (0.0, 0.0, 1.0)
    reference_radius: float = 1.0

    def __post_init__(self):
        super().__post_init__()
        a = np.array(vector(self.direction, "direction"))
        length = np.linalg.norm(a)
        if not np.isfinite(length) or length == 0:
            raise ValueError("direction must have a finite nonzero length")
        object.__setattr__(self, "direction", tuple(a / length))
        object.__setattr__(self, "reference_radius",
                           scalar(self.reference_radius, "reference_radius", positive=True))

    def _geometry(self, points):
        d, error = self._displacement_with_error(points)
        a = np.array(self.direction)
        cross = np.cross(d, a)
        # Cross products avoid subtracting two nearly equal axial projections.
        # Budget includes direction normalization and cross-product arithmetic.
        cross_error = (_gamma(16) * _cross_magnitudes(np.abs(d), np.abs(a))
                       + _cross_magnitudes(error, np.abs(a)))
        a2 = np.dot(a, a)
        rho = np.hypot.reduce(cross, axis=-1) / np.sqrt(a2)
        uncertainty = (np.hypot.reduce(cross_error, axis=-1) / np.sqrt(a2)
                       + _gamma(4) * rho)
        perpendicular = np.cross(a, cross) / a2
        return perpendicular, rho, uncertainty

    def perpendicular(self, points):
        return self._geometry(points)[0]

    def potential(self, points):
        if not self.strength:
            return np.zeros(positions(points).shape[:-1])
        _, rho, uncertainty = self._geometry(points)
        _reject_unresolved(rho, uncertainty, "line-source potential is singular on its axis")
        return _line_potential(self.kind, self.strength, rho, self.reference_radius)

    def field(self, points):
        if not self.strength:
            return np.zeros_like(positions(points))
        p = positions(points)
        # Classify extreme-scale or tilted-axis points BEFORE float64 cross products
        # so vulnerable points never suffer premature underflow/overflow or fail under
        # strict enclosing np.errstate(all="raise") contexts (e.g. V3 composition).
        a_abs = np.abs(np.asarray(self.direction, dtype=float))
        a_nonzero = a_abs[a_abs > 0.0]
        a_min = min(float(np.min(a_nonzero)), 1.0) if a_nonzero.size else 1.0
        a_max = float(np.max(a_abs))
        with np.errstate(over="ignore", under="ignore"):
            disp_abs = np.abs(p - self.center)
            disp_max = np.max(disp_abs, axis=-1)
            disp_min = np.min(np.where(disp_abs > 0.0, disp_abs, np.inf), axis=-1)
            vulnerable = (
                ~np.isfinite(disp_max)
                | (disp_min * a_min * a_min < 1e-290)
                | (disp_max * a_max > 1e140)
            )
        if not np.any(vulnerable):
            d, rho, uncertainty = self._geometry(p)
            _reject_unresolved(rho, uncertainty, "line-source field is singular on its axis")
            return _line_field(self.kind, self.strength, d, rho)
        if p.ndim == 1:
            return _line_field_exact_point(self.kind, self.strength, self.center, self.direction, p)
        result = np.empty_like(p, dtype=float)
        safe = ~vulnerable
        if np.any(safe):
            d_s, rho_s, unc_s = self._geometry(p[safe])
            _reject_unresolved(rho_s, unc_s, "line-source field is singular on its axis")
            result[safe] = _line_field(self.kind, self.strength, d_s, rho_s)
        for idx in np.argwhere(vulnerable):
            key = tuple(idx)
            result[key] = _line_field_exact_point(self.kind, self.strength, self.center, self.direction, p[key])
        return result


@dataclass(frozen=True)
class InfinitePlane(Source):
    normal: tuple = (0.0, 0.0, 1.0)
    trajectory_safe = False

    def __post_init__(self):
        super().__post_init__()
        n = np.array(vector(self.normal, "normal"))
        length = np.linalg.norm(n)
        if not np.isfinite(length) or length == 0:
            raise ValueError("normal must have a finite nonzero length")
        object.__setattr__(self, "normal", tuple(n / length))

    def distance(self, points):
        return np.sum(self.displacement(points) * self.normal, axis=-1)

    def potential(self, points):
        return -2 * np.pi * self.coefficient * np.abs(self.distance(points))

    def field(self, points):
        delta, error = self._displacement_with_error(points)
        n = np.array(self.normal)
        d = np.sum(delta * n, axis=-1)
        if self.strength:
            uncertainty = (_gamma(16) * np.sum(np.abs(delta * n), axis=-1)
                           + np.sum(error * np.abs(n), axis=-1))
            _reject_unresolved(d, uncertainty,
                               "plane field has two one-sided limits on its surface")
        return 2 * np.pi * self.coefficient * np.sign(d)[..., None] * n


@dataclass(frozen=True)
class UniformField:
    kind: str
    value: tuple
    origin: tuple = (0.0, 0.0, 0.0)
    trajectory_safe = True

    def __post_init__(self):
        check_kind(self.kind)
        object.__setattr__(self, "value", vector(self.value, "value"))
        object.__setattr__(self, "origin", vector(self.origin, "origin"))

    def field(self, points):
        return np.broadcast_to(self.value, positions(points).shape).copy()

    def potential(self, points):
        return -np.sum((positions(points) - self.origin) * self.value, axis=-1)


def _sum_samples(samples):
    if len(samples) == 1:
        return samples[0]
    values = np.stack(samples)
    result = np.empty(values.shape[1:])
    for index, terms in enumerate(values.reshape(len(samples), result.size).T):
        try:
            total = math.fsum(terms)
        except OverflowError:
            total = sum(map(Fraction.from_float, terms))
            try:
                total = float(total)
            except OverflowError:
                total = math.inf if total > 0 else -math.inf
        result.flat[index] = total
    return result


@dataclass(frozen=True)
class Superposition:
    """No apparatus profiles: compose any nonempty collection of one physical kind."""
    sources: tuple

    def __post_init__(self):
        sources = tuple(self.sources)
        if not sources:
            raise ValueError("superposition needs at least one source")
        check_kind(sources[0].kind)
        if any(s.kind != sources[0].kind for s in sources):
            raise ValueError("electric and gravitational potentials have different units")
        object.__setattr__(self, "sources", sources)

    @property
    def kind(self):
        return self.sources[0].kind

    @property
    def trajectory_safe(self):
        return all(s.trajectory_safe for s in self.sources)

    def field(self, points):
        p = positions(points)
        return _sum_samples([s.field(p) for s in iter_sources(self)])

    def potential(self, points):
        p = positions(points)
        return _sum_samples([s.potential(p) for s in iter_sources(self)])


def iter_sources(model):
    """Yield composition leaves in authored order, retaining repeated references."""
    if isinstance(model, Superposition):
        for source in model.sources:
            yield from iter_sources(source)
    else:
        yield model

"""Independent analytic, Biot-Savart quadrature, Ampère, Helmholtz, Lorentz, and schema tests for circular_current_loop V1."""
from __future__ import annotations

from fractions import Fraction
import json
import math
from pathlib import Path

import numpy as np
import pytest
from scipy.constants import mu_0

from emfeeld.capabilities import get_capabilities
from emfeeld.circular_loop_source import CircularCurrentLoop
from emfeeld.cli import main as cli_main
from emfeeld.lorentz_dynamics import _total_magnetic_field, evaluate as evaluate_lorentz
from emfeeld.lorentz_presentation import prepare_from_report
from emfeeld.magnetic_probes import evaluate as evaluate_magnetic
from emfeeld.wire_magnetism import WireAxisError


def _biot_savart_quadrature(center, normal, radius, current, point, n_pts=512) -> np.ndarray:
    """Independent periodic trapezoidal Biot-Savart quadrature around a circular loop."""
    c = np.asarray(center, dtype=float)
    n = np.asarray(normal, dtype=float)
    n = n / np.linalg.norm(n)
    ref = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = np.cross(n, ref)
    u = u / np.linalg.norm(u)
    v = np.cross(n, u)
    phi = np.linspace(0.0, 2.0 * math.pi, n_pts, endpoint=False)
    dphi = 2.0 * math.pi / n_pts
    # Position on circle: r_src = c + R (cos phi u + sin phi v)
    # Tangent element: dl = R (-sin phi u + cos phi v) dphi
    r_src = c + radius * (np.outer(np.cos(phi), u) + np.outer(np.sin(phi), v))
    dl = radius * dphi * (np.outer(-np.sin(phi), u) + np.outer(np.cos(phi), v))
    disp = np.asarray(point, dtype=float) - r_src
    dist = np.linalg.norm(disp, axis=1)
    cross = np.cross(dl, disp)
    integrand = cross / (dist[:, None] ** 3)
    return (mu_0 * current / (4.0 * math.pi)) * np.sum(integrand, axis=0)


def test_on_axis_exact_formula_tilted_and_translated():
    center = (1.5, -2.0, 0.75)
    normal = (1.0, 2.0, -2.0)  # norm = 3.0
    n_hat = np.array(normal) / 3.0
    R = 0.8
    I = 4.5
    loop = CircularCurrentLoop(center_m=center, normal=normal, radius_m=R, current_A=I)
    for z in (0.0, 0.6, -1.7):
        pt = np.array(center) + z * n_hat
        b_got = loop.field_at(pt)
        b_mag = mu_0 * I * R * R / (2.0 * (R * R + z * z) ** 1.5)
        b_exp = b_mag * n_hat
        assert np.allclose(b_got, b_exp, rtol=1e-13, atol=1e-18)


def test_off_axis_matches_independent_biot_savart_quadrature():
    center = (0.3, -0.5, 0.4)
    normal = (0.2, -0.6, 0.8)
    R = 1.2
    I = -3.2
    loop = CircularCurrentLoop(center_m=center, normal=normal, radius_m=R, current_A=I)
    test_points = [
        (0.9, -0.1, 0.8),    # general off-axis
        (0.5, -0.4, 0.5),    # inside loop
        (2.4, 1.3, -0.9),    # outside loop
        (0.3 + 0.6, -0.5 + 0.2, 0.4),  # near loop plane
    ]
    for pt in test_points:
        b_got = loop.field_at(pt)
        b_ref = _biot_savart_quadrature(center, normal, R, I, pt, n_pts=512)
        assert np.allclose(b_got, b_ref, rtol=1e-12, atol=1e-18)

    # Exact in-plane return flux (z = 0, rho > R) points opposite to normal
    flat_loop = CircularCurrentLoop(center_m=(0, 0, 0), normal=(0, 0, 1), radius_m=1.0, current_A=2.0)
    b_in = flat_loop.field_at((0.5, 0.0, 0.0))
    b_out = flat_loop.field_at((2.0, 0.0, 0.0))
    assert b_in[0] == 0.0 and b_in[1] == 0.0 and b_in[2] > 0.0
    assert b_out[0] == 0.0 and b_out[1] == 0.0 and b_out[2] < 0.0
    assert np.allclose(b_in, _biot_savart_quadrature((0, 0, 0), (0, 0, 1), 1.0, 2.0, (0.5, 0, 0)), rtol=1e-12)
    assert np.allclose(b_out, _biot_savart_quadrature((0, 0, 0), (0, 0, 1), 1.0, 2.0, (2.0, 0, 0)), rtol=1e-12)


def test_near_axis_far_field_and_128_digit_agm_accuracy():
    R = 1.0
    I = 2.0
    loop = CircularCurrentLoop(center_m=(0, 0, 0), normal=(0, 0, 1), radius_m=R, current_A=I)

    # Near-axis: test both sides of the 1e-12 handoff (1e-11 -> 128-digit AGM, 1e-13 -> analytic branch)
    z = 1.5
    r2 = R * R + z * z
    bz_axis = mu_0 * I * R * R / (2.0 * r2**1.5)
    for rho in (1e-11, 1e-13):
        b = loop.field_at((rho, 0.0, z))
        brho_exp = 3.0 * mu_0 * I * R * R * z * rho / (4.0 * r2**2.5)
        assert math.isclose(b[2], bz_axis, rel_tol=1e-13)
        assert math.isclose(b[0], brho_exp, rel_tol=1e-11)
        assert b[1] == 0.0

    # Far-field dipole: test both sides of the 1e-12 handoff using field_at_unbounded
    m_vec = np.array([0.0, 0.0, I * math.pi * R * R])
    for scale in (1e11, 1e13):
        pt = np.array([0.6 * scale, 0.0, 0.8 * scale])
        b_got = np.array(loop.field_at_unbounded(pt))
        r = np.linalg.norm(pt)
        b_dip = (mu_0 / (4.0 * math.pi)) * (3.0 * np.dot(m_vec, pt) * pt / r**5 - m_vec / r**3)
        assert np.allclose(b_got, b_dip, rtol=1e-12)

    # Simultaneous small a/Q (~2e-11) and small rho/Q (~2e-11) -> triggers 128-digit AGM
    pt_corner = (2e-11 * 1e11, 0.0, 1e11)  # rho = 2, z = 1e11, R = 1 => a/Q ~ 1e-11, rho/Q ~ 2e-11
    b_corner = np.array(loop.field_at_unbounded(pt_corner))
    r_c = math.hypot(2.0, 1e11)
    # Dipole B_x = (mu0 / 4pi) * 3 * m_z * z * x / r^5
    bx_exp = (mu_0 / (4.0 * math.pi)) * 3.0 * m_vec[2] * 1e11 * 2.0 / r_c**5
    bz_exp = (mu_0 / (4.0 * math.pi)) * m_vec[2] * (3.0 * (1e11) ** 2 - r_c**2) / r_c**5
    assert math.isclose(b_corner[0], bx_exp, rel_tol=1e-12)
    assert math.isclose(b_corner[2], bz_exp, rel_tol=1e-12)


def test_div_b_zero_and_ampere_circulation():
    R = 1.0
    I = 3.5
    loop = CircularCurrentLoop(center_m=(0, 0, 0), normal=(0, 0, 1), radius_m=R, current_A=I)

    # 1. div B = 0 at an off-axis point
    p0 = np.array([0.7, -0.4, 0.9])
    h = 1e-6
    div_b = 0.0
    for axis in range(3):
        dp = np.zeros(3)
        dp[axis] = h
        div_b += (loop.field_at(p0 + dp)[axis] - loop.field_at(p0 - dp)[axis]) / (2.0 * h)
    b_scale = np.linalg.norm(loop.field_at(p0))
    assert abs(div_b) < 1e-8 * b_scale

    # 2. Ampère's law around a circle of radius r_c = 0.4 in the xz-plane centered at (R, 0, 0)
    #    linking the filament once -> integral B . dl = +mu_0 * I
    n_pts = 256
    th = np.linspace(0.0, 2.0 * math.pi, n_pts, endpoint=False)
    dth = 2.0 * math.pi / n_pts
    r_c = 0.4
    circ_link = 0.0
    for t in th:
        pt = (R + r_c * math.cos(t), 0.0, r_c * math.sin(t))
        # Current at (R, 0, 0) flows in +y; right-hand rule around +y goes from +z to +x (clockwise in xz)
        dl = (r_c * math.sin(t) * dth, 0.0, -r_c * math.cos(t) * dth)
        circ_link += float(np.dot(loop.field_at(pt), dl))
    assert math.isclose(circ_link, mu_0 * I, rel_tol=1e-10)

    # 3. Closed loop NOT linking the filament (centered at (2.2, 0, 0), r_c = 0.4) -> integral = 0
    circ_unlink = 0.0
    for t in th:
        pt = (2.2 + r_c * math.cos(t), 0.0, r_c * math.sin(t))
        dl = (r_c * math.sin(t) * dth, 0.0, -r_c * math.cos(t) * dth)
        circ_unlink += float(np.dot(loop.field_at(pt), dl))
    assert abs(circ_unlink) < 1e-12 * mu_0 * I


def test_helmholtz_example_cli_and_wire_force_exact():
    example = Path("examples/magnetic/helmholtz_coils_field.json")
    assert example.exists()
    report = evaluate_magnetic(example.read_bytes())
    assert report["status"] == "ok"
    # Exact Helmholtz midpoint field: B_z(0) = (4/5)^(3/2) * mu_0 * I / R
    R = 1.0
    I = 5.0
    b_mid_exp = ((4.0 / 5.0) ** 1.5) * mu_0 * I / R
    b_mid = report["probes"][0]["total_B_T"]
    assert abs(b_mid[0]) == 0.0 and abs(b_mid[1]) == 0.0
    assert math.isclose(b_mid[2], b_mid_exp, rel_tol=1e-13)

    # Verify V4 wire_force_observations composes circular_current_loop via field_at_exact
    v4_model = {
        "model_version": 4,
        "kind": "static_magnetic_field",
        "sources": [
            {
                "id": "loop1",
                "type": "circular_current_loop",
                "center_m": [0.0, 0.0, 0.0],
                "normal": [0.0, 0.0, 1.0],
                "radius_m": 1.0,
                "current_A": 10.0,
            },
            {
                "id": "wire1",
                "type": "infinite_straight_wire",
                "origin_m": [0.0, 0.0, 0.0],
                "axis_direction": [1.0, 0.0, 0.0],
                "current_A": 2.0,
            },
        ],
        "wire_force_observations": [{"id": "wf1", "wire_id": "wire1", "axis_distance_m": 0.0}],
    }
    v4_rep = evaluate_magnetic(json.dumps(v4_model).encode("utf-8"))
    assert v4_rep["status"] == "ok"
    # At origin, B_loop = (0, 0, mu0*10/2), wire I=2 along +x => f/L = I t x B = (0, -2 * mu0 * 5, 0)
    f_exp = -2.0 * (mu_0 * 10.0 / 2.0)
    f_got = v4_rep["wire_force_observations"][0]["force_per_length_N_per_m"]
    assert f_got[0] == 0.0 and f_got[2] == 0.0
    assert math.isclose(f_got[1], f_exp, rel_tol=1e-13)


def test_lorentz_motion_energy_conservation_and_presentation_framing():
    model = {
        "model_version": 1,
        "kind": "lorentz_motion",
        "magnetic_sources": [
            {
                "id": "loop_mirror",
                "type": "circular_current_loop",
                "center_m": [5.0, 0.0, 0.0],
                "normal": [1.0, 0.0, 0.0],
                "radius_m": 1.5,
                "current_A": 500.0,
            }
        ],
        "electric_sources": [],
        "particles": [
            {
                "id": "p1",
                "mass_kg": 1e-6,
                "charge_C": 1e-3,
                "position_m": [4.0, 0.3, 0.0],
                "velocity_m_s": [0.5, 0.2, 0.8],
            }
        ],
        "time": {"duration_s": 0.5, "samples": 101},
    }
    raw = json.dumps(model).encode("utf-8")
    report = evaluate_lorentz(raw)
    assert report["status"] == "ok"
    tr = report["trajectories"][0]
    assert tr["status"] == "ok"
    assert tr["normalized_energy_drift"] < 1e-8

    pres = prepare_from_report(report, source_model=model, source_model_raw=raw)
    assert len(pres.sources) == 1
    assert pres.sources[0].kind == "circular_current_loop"
    assert pres.sources[0].radius_m == 1.5
    # Loop at x=5, radius=1.5 in yz-plane must be framed inside bounds_m
    xmin, xmax, ymin, ymax, zmin, zmax = pres.bounds_m
    assert xmin <= 5.0 <= xmax
    assert ymin <= -1.5 and ymax >= 1.5
    assert zmin <= -1.5 and zmax >= 1.5


def test_filament_singularity_refusals_and_capabilities(tmp_path: Path):
    loop = CircularCurrentLoop(center_m=(0, 0, 0), normal=(0, 0, 1), radius_m=1.0, current_A=2.0)
    with pytest.raises(WireAxisError):
        loop.field_at((1.0, 0.0, 0.0))
    with pytest.raises(WireAxisError):
        loop.field_at_exact((Fraction(0), Fraction(1), Fraction(0)))

    # Probe on filament reports domain_error in magnetic_probes
    rep = evaluate_magnetic(json.dumps({
        "model_version": 1,
        "kind": "static_magnetic_field",
        "sources": [{
            "id": "l1",
            "type": "circular_current_loop",
            "center_m": [0, 0, 0],
            "normal": [0, 0, 1],
            "radius_m": 1.0,
            "current_A": 2.0,
        }],
        "probes": [
            {"id": "on_wire", "position_m": [1.0, 0.0, 0.0]},
            {"id": "center", "position_m": [0.0, 0.0, 0.0]},
        ],
    }).encode("utf-8"))
    assert rep["status"] == "partial"
    assert rep["probes"][0]["status"] == "domain_error"
    assert rep["probes"][0]["total_B_T"] is None
    assert rep["probes"][1]["status"] == "ok"

    # Zero current returns exact zero even on filament (consistent with InfiniteStraightWire/Segment)
    zero_loop = CircularCurrentLoop(center_m=(0, 0, 0), normal=(0, 0, 1), radius_m=1.0, current_A=0.0)
    assert tuple(zero_loop.field_at((1.0, 0.0, 0.0))) == (0.0, 0.0, 0.0)

    # Validation refusals
    with pytest.raises(ValueError, match="normal"):
        CircularCurrentLoop(center_m=(0, 0, 0), normal=(0, 0, 0), radius_m=1.0, current_A=1.0)
    with pytest.raises(ValueError, match="radius_m"):
        CircularCurrentLoop(center_m=(0, 0, 0), normal=(0, 0, 1), radius_m=0.0, current_A=1.0)
    with pytest.raises(ValueError, match="current_A"):
        CircularCurrentLoop(center_m=(0, 0, 0), normal=(0, 0, 1), radius_m=1.0, current_A=1e5)

    # Capabilities and CLI
    caps = get_capabilities()
    assert "circular_current_loop" in caps["static_magnetic_field"]["sources"]
    assert "circular_current_loop" in caps["lorentz_motion"]["magnetic_sources"]
    out = tmp_path / "helmholtz.json"
    assert cli_main(["magnetic-field", "examples/magnetic/helmholtz_coils_field.json", "--output", str(out)]) == 0
    assert json.loads(out.read_text(encoding="utf-8"))["status"] == "ok"


def test_far_field_higher_order_dipole_null_and_two_loop_cancellation():
    # P2 #1a: Single loop at exact dipole-component null (x=y=z=1e5, so 3z^2 - r^2 == 0).
    # Must return the true nonzero octupole B_z ~ +2.3512214e-65 T, never 0.0.
    loop = CircularCurrentLoop(center_m=(0, 0, 0), normal=(0, 0, 1), radius_m=1e-8, current_A=1.0)
    b = loop.field_at((100000.0, 100000.0, 100000.0))
    assert math.isclose(b[2], 2.3512214e-65, rel_tol=1e-6)

    # P2 #1b: Two concentric loops with cancelling dipole moments (4*(1e-8)^2 - 1*(2e-8)^2 == 0).
    # Must resolve the true nonzero octupole total (+3.1239021e-64, 0, -8.1221454e-64) T.
    rep = evaluate_magnetic(json.dumps({
        "model_version": 1,
        "kind": "static_magnetic_field",
        "sources": [
            {
                "id": "inner",
                "type": "circular_current_loop",
                "center_m": [0.0, 0.0, 0.0],
                "normal": [0.0, 0.0, 1.0],
                "radius_m": 1e-8,
                "current_A": 4.0,
            },
            {
                "id": "outer",
                "type": "circular_current_loop",
                "center_m": [0.0, 0.0, 0.0],
                "normal": [0.0, 0.0, 1.0],
                "radius_m": 2e-8,
                "current_A": -1.0,
            },
        ],
        "probes": [{"id": "far", "position_m": [100000.0, 0.0, 100000.0]}],
    }).encode("utf-8"))
    assert rep["status"] == "ok"
    tot = rep["probes"][0]["total_B_T"]
    assert math.isclose(tot[0], 3.1239021e-64, rel_tol=1e-6)
    assert tot[1] == 0.0
    assert math.isclose(tot[2], -8.1221454e-64, rel_tol=1e-6)

    # Exact opposite-current identical loops still cancel cleanly to exact (0, 0, 0).
    rep_zero = evaluate_magnetic(json.dumps({
        "model_version": 1,
        "kind": "static_magnetic_field",
        "sources": [
            {"id": "a", "type": "circular_current_loop", "center_m": [0, 0, 0], "normal": [0, 0, 1], "radius_m": 1e-8, "current_A": 2.0},
            {"id": "b", "type": "circular_current_loop", "center_m": [0, 0, 0], "normal": [0, 0, 1], "radius_m": 1e-8, "current_A": -2.0},
        ],
        "probes": [{"id": "far", "position_m": [100000.0, 0.0, 100000.0]}],
    }).encode("utf-8"))
    assert rep_zero["status"] == "ok"
    assert rep_zero["probes"][0]["total_B_T"] == [0.0, 0.0, 0.0]

    # Round 3 P2 #1: Moderate cancellation (ratio ~2.5e-12) must still refine to full float64 accuracy.
    rep_partial = evaluate_magnetic(json.dumps({
        "model_version": 1,
        "kind": "static_magnetic_field",
        "sources": [
            {"id": "a", "type": "circular_current_loop", "center_m": [0, 0, 0], "normal": [0, 0, 1], "radius_m": 1.0, "current_A": 1.0},
            {"id": "b", "type": "circular_current_loop", "center_m": [0, 0, 0], "normal": [0, 0, 1], "radius_m": 1.0, "current_A": -0.999999999995},
        ],
        "probes": [{"id": "origin", "position_m": [0.0, 0.0, 0.0]}],
    }).encode("utf-8"))
    assert rep_partial["status"] == "ok"
    assert math.isclose(rep_partial["probes"][0]["total_B_T"][2], 3.141592913111541765e-18, rel_tol=1e-13)

    # Round 3 P2 #2: An unrelated zero-current wire must not invalidate an exact-zero loop total.
    rep_zero_wire = evaluate_magnetic(json.dumps({
        "model_version": 1,
        "kind": "static_magnetic_field",
        "sources": [
            {"id": "a", "type": "circular_current_loop", "center_m": [0, 0, 0], "normal": [0, 0, 1], "radius_m": 1.0, "current_A": 1.0},
            {"id": "b", "type": "circular_current_loop", "center_m": [0, 0, 0], "normal": [0, 0, 1], "radius_m": 1.0, "current_A": -1.0},
            {"id": "inactive_wire", "type": "infinite_straight_wire", "origin_m": [5, 0, 0], "axis_direction": [0, 1, 0], "current_A": 0.0},
        ],
        "probes": [{"id": "origin", "position_m": [0.0, 0.0, 0.0]}],
    }).encode("utf-8"))
    assert rep_zero_wire["status"] == "ok"
    assert rep_zero_wire["probes"][0]["total_B_T"] == [0.0, 0.0, 0.0]

    # Round 4 P2 #1: Two opposite float_max uniform fields + an inert loop must not overflow fsum.
    import sys
    m = sys.float_info.max
    rep_max = evaluate_magnetic(json.dumps({
        "model_version": 1,
        "kind": "static_magnetic_field",
        "sources": [
            {"id": "u_plus", "type": "uniform_magnetic_field", "B_T": [m, 0.0, 0.0]},
            {"id": "u_minus", "type": "uniform_magnetic_field", "B_T": [-m, 0.0, 0.0]},
            {"id": "inactive", "type": "circular_current_loop", "center_m": [0, 0, 0], "normal": [0, 0, 1], "radius_m": 1.0, "current_A": 0.0},
        ],
        "probes": [{"id": "origin", "position_m": [0.0, 0.0, 0.0]}],
    }).encode("utf-8"))
    assert rep_max["status"] == "ok"
    assert rep_max["probes"][0]["total_B_T"] == [0.0, 0.0, 0.0]

    # Round 4 P2 #2: Two coaxial loops offset by 1e-265 m must NOT falsely report exact zero;
    # 512-digit refinement resolves the true nonzero total B_z ~ -3.33216220317882e-252 T.
    rep_tiny_shift = evaluate_magnetic(json.dumps({
        "model_version": 1,
        "kind": "static_magnetic_field",
        "sources": [
            {"id": "a", "type": "circular_current_loop", "center_m": [0, 0, 0], "normal": [0, 0, 1], "radius_m": 1e-8, "current_A": 10000.0},
            {"id": "b", "type": "circular_current_loop", "center_m": [0, 0, 1e-265], "normal": [0, 0, 1], "radius_m": 1e-8, "current_A": -10000.0},
        ],
        "probes": [{"id": "p", "position_m": [0.0, 0.0, 1e-8]}],
    }).encode("utf-8"))
    assert rep_tiny_shift["status"] == "ok"
    assert math.isclose(rep_tiny_shift["probes"][0]["total_B_T"][2], -3.33216220317882e-252, rel_tol=1e-13)

    # Round 5 P2: Two exactly cancelling loops must not contaminate the ULP budget of an
    # independent weak straight wire; surviving wire field must report ok with exact value.
    rep_cancel_plus_wire = evaluate_magnetic(json.dumps({
        "model_version": 1,
        "kind": "static_magnetic_field",
        "sources": [
            {"id": "loop_a", "type": "circular_current_loop", "center_m": [0, 0, 0], "normal": [0, 0, 1], "radius_m": 1.0, "current_A": 1.0},
            {"id": "loop_b", "type": "circular_current_loop", "center_m": [0, 0, 0], "normal": [0, 0, 1], "radius_m": 1.0, "current_A": -1.0},
            {"id": "wire", "type": "infinite_straight_wire", "origin_m": [20.0, 0.0, 0.0], "axis_direction": [0.0, 1.0, 0.0], "current_A": 1e-6},
        ],
        "probes": [{"id": "origin", "position_m": [0.0, 0.0, 0.0]}],
    }).encode("utf-8"))
    assert rep_cancel_plus_wire["status"] == "ok"
    b_wire_exp = mu_0 * 1e-6 / (2.0 * math.pi * 20.0)
    assert math.isclose(rep_cancel_plus_wire["probes"][0]["total_B_T"][2], b_wire_exp, rel_tol=1e-13)


def test_lorentz_motion_cancelled_dipole_octupole_field_and_trajectory():
    # Round 6 P2: lorentz_dynamics._total_magnetic_field and full trajectory integration must
    # preserve the nonzero octupole field of cancelled-dipole concentric loops.
    loops = [
        CircularCurrentLoop(center_m=(0, 0, 0), normal=(0, 0, 1), radius_m=1e-8, current_A=4.0),
        CircularCurrentLoop(center_m=(0, 0, 0), normal=(0, 0, 1), radius_m=2e-8, current_A=-1.0),
    ]
    b = _total_magnetic_field(loops, (100000.0, 0.0, 100000.0))
    assert math.isclose(b[0], 3.123902065480144e-64, rel_tol=1e-12)
    assert b[1] == 0.0
    assert math.isclose(b[2], -8.122145370248375e-64, rel_tol=1e-12)

    # Full short lorentz_motion trajectory: initial v=(0,1,0), q=1, m=1e-70 =>
    # a0 = (q/m)(v x B) = (-8.12214537e6, 0, -3.12390207e6) m/s^2.
    # Over dt = 1e-8 s (constant B to 1e-13), final v_x ~ -8.122e-2 m/s, v_z ~ -3.124e-2 m/s.
    dt = 1e-8
    rep = evaluate_lorentz(json.dumps({
        "model_version": 1,
        "kind": "lorentz_motion",
        "magnetic_sources": [
            {"id": "inner", "type": "circular_current_loop", "center_m": [0, 0, 0], "normal": [0, 0, 1], "radius_m": 1e-8, "current_A": 4.0},
            {"id": "outer", "type": "circular_current_loop", "center_m": [0, 0, 0], "normal": [0, 0, 1], "radius_m": 2e-8, "current_A": -1.0},
        ],
        "electric_sources": [],
        "particles": [
            {"id": "ion", "mass_kg": 1e-70, "charge_C": 1.0, "position_m": [100000.0, 0.0, 100000.0], "velocity_m_s": [0.0, 1.0, 0.0]},
        ],
        "time": {"duration_s": dt, "samples": 11},
    }).encode("utf-8"))
    assert rep["status"] == "ok"
    tr = rep["trajectories"][0]
    assert tr["status"] == "ok"
    vf = tr["final_velocity_m_s"]
    b_mag = float(np.linalg.norm(b))
    omega = 1.0 * b_mag / 1e-70
    b_hat = b / b_mag
    v0 = np.array([0.0, 1.0, 0.0])
    # Exact cyclotron rotation (v0 perp B, B constant to 1e-13 over 1e-8 m displacement)
    v_exp = v0 * math.cos(omega * dt) + np.cross(v0, b_hat) * math.sin(omega * dt)
    assert np.allclose(vf, v_exp, rtol=1e-8, atol=1e-12)


def test_resolved_filament_gap_translation_invariance():
    # P2 #2: Translating both loop and probe by (0, 100000, 0) preserves the resolved x-gap (5e-10 m).
    l0 = CircularCurrentLoop(center_m=(0.0, 0.0, 0.0), normal=(0.0, 0.0, 1.0), radius_m=1.0, current_A=1.0)
    l1 = CircularCurrentLoop(center_m=(0.0, 100000.0, 0.0), normal=(0.0, 0.0, 1.0), radius_m=1.0, current_A=1.0)
    b0 = l0.field_at((1.0000000005, 0.0, 0.0))
    b1 = l1.field_at((1.0000000005, 100000.0, 0.0))
    assert np.allclose(b0, b1, rtol=1e-13, atol=0.0)

    # Unresolved along-axis gap when translated along the gap coordinate still fails closed.
    l_x = CircularCurrentLoop(center_m=(90000.0, 0.0, 0.0), normal=(0.0, 0.0, 1.0), radius_m=1.0, current_A=1.0)
    with pytest.raises(WireAxisError):
        l_x.field_at((90001.0 + 2.0 * math.ulp(90001.0), 0.0, 0.0))

    # Round 2 P2 #2: On-radius unresolved axial gap (z=1e-16 < ulp(1.0)) must fail closed
    # consistently at both r == R and nextafter(R, +inf).
    with pytest.raises(WireAxisError):
        l0.field_at((1.0, 0.0, 1e-16))
    with pytest.raises(WireAxisError):
        l0.field_at((math.nextafter(1.0, math.inf), 0.0, 1e-16))


def test_rotated_near_axis_cancellation_sign_and_value():
    # Round 2 P2 #1: Rotated near-axis cancellation (rho/Q ~ 2.4e-21) where leading O(1) and O(rho)
    # Cartesian z-terms cancel; full adaptive AGM preserves the true positive sign and value.
    s = 2.0**-70
    loop = CircularCurrentLoop(
        center_m=(0.0, 0.0, 0.0),
        normal=(1.0, 0.0, -3.0 * s),
        radius_m=1.0,
        current_A=1.0,
    )
    b = loop.field_at((1.0, 0.0, s))
    assert b[2] > 0.0
    assert math.isclose(b[2], 8.10003761667705e-70, rel_tol=1e-9)


def test_tilted_loop_analytic_bounds_enclosure():
    # P2 #3: Tilted loop center=(0,0,0), normal=(2,1,1), R=1 has exact y/z extents +/-sqrt(5/6).
    model = {
        "model_version": 1,
        "kind": "lorentz_motion",
        "magnetic_sources": [
            {
                "id": "tilted",
                "type": "circular_current_loop",
                "center_m": [0.0, 0.0, 0.0],
                "normal": [2.0, 1.0, 1.0],
                "radius_m": 1.0,
                "current_A": 1.0,
            }
        ],
        "electric_sources": [],
        "particles": [
            {"id": "still", "mass_kg": 1.0, "charge_C": 0.0, "position_m": [0.0, 0.0, 0.0], "velocity_m_s": [0.0, 0.0, 0.0]},
        ],
        "time": {"duration_s": 1.0, "samples": 2},
    }
    raw = json.dumps(model).encode("utf-8")
    rep = evaluate_lorentz(raw)
    pres = prepare_from_report(rep, source_model=model, source_model_raw=raw)
    xmin, xmax, ymin, ymax, zmin, zmax = pres.bounds_m
    ex_x = math.sqrt(1.0 / 3.0)
    ex_yz = math.sqrt(5.0 / 6.0)
    assert xmin <= -ex_x and xmax >= ex_x
    assert ymin <= -ex_yz and ymax >= ex_yz
    assert zmin <= -ex_yz and zmax >= ex_yz

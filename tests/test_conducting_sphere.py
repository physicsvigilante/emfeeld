"""Independent analytic, conservation, cancellation, and schema tests for conducting_sphere V1."""
from __future__ import annotations

import json
import math
from pathlib import Path
import time

import numpy as np
import pytest
from scipy.constants import epsilon_0

from emfeeld.capabilities import get_capabilities
from emfeeld.cli import main as cli_main
from emfeeld.conducting_sphere import evaluate

K_E = 1.0 / (4.0 * math.pi * epsilon_0)


def _eval(model: dict) -> dict:
    return evaluate(json.dumps(model).encode("utf-8"))


def test_grounded_sphere_single_charge_exact_formulas():
    R = 1.0
    d = 3.0
    q = 2e-6
    model = {
        "model_version": 1,
        "kind": "conducting_sphere",
        "sphere": {"center_m": [0.0, 0.0, 0.0], "radius_m": R, "boundary": "grounded"},
        "free_charges": [{"id": "q1", "position_m": [d, 0.0, 0.0], "charge_C": q}],
        "probes": [
            {"id": "ext", "position_m": [0.0, 2.0, 0.0]},
            {"id": "inside", "position_m": [0.3, -0.4, 0.2]},
            {"id": "on_surface", "position_m": [0.0, 0.0, R]},
        ],
        "surface_probes": [
            {"id": "near_pole", "position_m": [R, 0.0, 0.0]},
            {"id": "far_pole", "position_m": [-R, 0.0, 0.0]},
            {"id": "equator", "position_m": [0.0, R, 0.0]},
        ],
        "charge_force_observations": [{"id": "f1", "charge_id": "q1"}],
    }
    report = _eval(model)
    assert report["status"] == "partial"  # on_surface probe is domain_error
    assert report["boundary_condition"] == "ideal_conducting_sphere_grounded"
    assert report["sphere_potential_V"] == 0.0
    assert report["isolated_sphere_self_energy_J"] == 0.0

    # Total induced charge Q_ind = -q R / d
    q_img = -q * R / d
    assert math.isclose(report["total_surface_charge_C"], q_img, rel_tol=1e-14)

    # Exterior probe at (0, 2, 0): r_free = sqrt(13), r_img = sqrt((1/3)^2 + 4)
    p_ext = report["probes"][0]
    assert p_ext["status"] == "ok" and p_ext["region"] == "physical_exterior"
    r_free = math.hypot(d, 2.0)
    x_img = R * R / d
    r_img = math.hypot(x_img, 2.0)
    v_exp = K_E * (q / r_free + q_img / r_img)
    ex_exp = K_E * (q * (-d) / r_free**3 + q_img * (-x_img) / r_img**3)
    ey_exp = K_E * (q * 2.0 / r_free**3 + q_img * 2.0 / r_img**3)
    assert math.isclose(p_ext["V_V"], v_exp, rel_tol=1e-13)
    assert math.isclose(p_ext["E_N_C"][0], ex_exp, rel_tol=1e-13)
    assert math.isclose(p_ext["E_N_C"][1], ey_exp, rel_tol=1e-13)
    assert p_ext["E_N_C"][2] == 0.0

    # Interior probe: E = 0, V = 0
    p_in = report["probes"][1]
    assert p_in["status"] == "ok" and p_in["region"] == "conductor_interior"
    assert p_in["E_N_C"] == [0.0, 0.0, 0.0]
    assert p_in["V_V"] == 0.0

    # On-surface general probe: domain_error, V = 0
    p_surf = report["probes"][2]
    assert p_surf["status"] == "domain_error"
    assert p_surf["region"] == "conducting_surface"
    assert p_surf["E_N_C"] is None
    assert p_surf["V_V"] == 0.0

    # Surface charge density sigma(p) = -q (d^2 - R^2) / (4 pi R |p - r_q|^3)
    for row, dist in zip(report["surface_probes"], [d - R, d + R, math.hypot(d, R)]):
        assert row["status"] == "ok"
        assert row["V_surface_V"] == 0.0
        sig_exp = -q * (d * d - R * R) / (4.0 * math.pi * R * dist**3)
        assert math.isclose(row["sigma_C_per_m2"], sig_exp, rel_tol=1e-13)
        # E_vacuum_side = (sigma / eps0) n_hat
        n_hat = np.array(row["position_m"]) / R
        e_exp = (sig_exp / epsilon_0) * n_hat
        assert np.allclose(row["E_vacuum_side_N_C"], e_exp, rtol=1e-13, atol=1e-12)

    # Force F = -k q^2 R d / (d^2 - R^2)^2 along -x
    f1 = report["charge_force_observations"][0]
    assert f1["status"] == "ok"
    fx_exp = -K_E * q * q * R * d / (d * d - R * R) ** 2
    assert math.isclose(f1["conductor_force_N"][0], fx_exp, rel_tol=1e-13)
    assert f1["conductor_force_N"][1] == 0.0 and f1["conductor_force_N"][2] == 0.0
    assert f1["other_free_charges_force_N"] == [0.0, 0.0, 0.0]
    assert f1["total_force_N"] == f1["conductor_force_N"]

    # System interaction energy U = -k q^2 R / (2 (d^2 - R^2))
    u_exp = -K_E * q * q * R / (2.0 * (d * d - R * R))
    assert report["system_interaction_energy"]["status"] == "ok"
    assert math.isclose(report["system_interaction_energy"]["value_J"], u_exp, rel_tol=1e-13)


def test_isolated_neutral_sphere_differs_from_grounded():
    R = 1.0
    d = 2.5
    q = 3e-6
    model = {
        "model_version": 1,
        "kind": "conducting_sphere",
        "sphere": {"center_m": [0.0, 0.0, 0.0], "radius_m": R, "boundary": "isolated_neutral"},
        "free_charges": [{"id": "q1", "position_m": [d, 0.0, 0.0], "charge_C": q}],
        "probes": [
            {"id": "inside", "position_m": [-0.2, 0.3, 0.1]},
            {"id": "ext", "position_m": [0.0, 2.0, 0.0]},
        ],
        "surface_probes": [{"id": "far", "position_m": [-R, 0.0, 0.0]}],
        "charge_force_observations": [{"id": "f1", "charge_id": "q1"}],
    }
    report = _eval(model)
    assert report["status"] == "ok"
    assert report["boundary_condition"] == "ideal_conducting_sphere_isolated_neutral"
    assert report["total_surface_charge_C"] == 0.0
    assert report["isolated_sphere_self_energy_J"] == 0.0

    # V_sphere = k q / d (nonzero floating potential!)
    v_sph_exp = K_E * q / d
    assert math.isclose(report["sphere_potential_V"], v_sph_exp, rel_tol=1e-14)
    assert report["probes"][0]["E_N_C"] == [0.0, 0.0, 0.0]
    assert math.isclose(report["probes"][0]["V_V"], v_sph_exp, rel_tol=1e-14)

    # Far pole sigma > 0 for positive q near an isolated neutral sphere (positive induced charge pushed to far side)
    q0 = q * R / d
    sig_far_exp = q0 / (4.0 * math.pi * R * R) - q * (d * d - R * R) / (4.0 * math.pi * R * (d + R) ** 3)
    assert sig_far_exp > 0.0
    assert math.isclose(report["surface_probes"][0]["sigma_C_per_m2"], sig_far_exp, rel_tol=1e-13)
    assert math.isclose(report["surface_probes"][0]["V_surface_V"], v_sph_exp, rel_tol=1e-14)

    # Force: F_x = k q^2 R / d^3 - k q^2 R d / (d^2 - R^2)^2 (strictly attractive, weaker than grounded)
    fx_exp = K_E * q * q * R / d**3 - K_E * q * q * R * d / (d * d - R * R) ** 2
    assert fx_exp < 0.0
    assert math.isclose(report["charge_force_observations"][0]["total_force_N"][0], fx_exp, rel_tol=1e-13)

    # Energy: U = -k q^2 R^3 / (2 d^2 (d^2 - R^2))
    u_exp = -K_E * q * q * R**3 / (2.0 * d * d * (d * d - R * R))
    assert math.isclose(report["system_interaction_energy"]["value_J"], u_exp, rel_tol=1e-13)


def test_isolated_charged_sphere_attraction_repulsion_crossover():
    # Same-sign charge q > 0 and sphere Q_net > 0: repulsive far away, attractive very close!
    R = 1.0
    q = 1e-6
    q_net = 1e-6
    for d, expected_sign in [(5.0, +1), (1.1, -1)]:
        model = {
            "model_version": 1,
            "kind": "conducting_sphere",
            "sphere": {
                "center_m": [0.0, 0.0, 0.0],
                "radius_m": R,
                "boundary": "isolated_charged",
                "net_charge_C": q_net,
            },
            "free_charges": [{"id": "q1", "position_m": [d, 0.0, 0.0], "charge_C": q}],
            "charge_force_observations": [{"id": "f1", "charge_id": "q1"}],
        }
        report = _eval(model)
        assert report["status"] == "ok"
        assert report["total_surface_charge_C"] == q_net
        v_sph_exp = K_E * (q_net + q * R / d) / R
        assert math.isclose(report["sphere_potential_V"], v_sph_exp, rel_tol=1e-14)
        u_self_exp = K_E * q_net * q_net / (2.0 * R)
        assert math.isclose(report["isolated_sphere_self_energy_J"], u_self_exp, rel_tol=1e-14)

        q0 = q_net + q * R / d
        fx_exp = K_E * q * q0 / (d * d) - K_E * q * q * R * d / (d * d - R * R) ** 2
        assert (fx_exp > 0) == (expected_sign > 0)
        assert math.isclose(report["charge_force_observations"][0]["total_force_N"][0], fx_exp, rel_tol=1e-13)

        u_exp = K_E * q * q_net / d - K_E * q * q * R**3 / (2.0 * d * d * (d * d - R * R))
        assert math.isclose(report["system_interaction_energy"]["value_J"], u_exp, rel_tol=1e-13)


@pytest.mark.parametrize(
    "boundary,extra",
    [
        ("grounded", {}),
        ("isolated_neutral", {}),
        ("isolated_charged", {"net_charge_C": -1.5e-6}),
    ],
)
def test_multi_charge_force_equals_negative_energy_gradient(boundary, extra):
    R = 1.2
    c = [0.5, -0.3, 0.4]
    q_list = [
        {"id": "q1", "position_m": [2.8, 0.7, 0.1], "charge_C": 2.1e-6},
        {"id": "q2", "position_m": [-1.4, 1.9, -0.8], "charge_C": -1.3e-6},
        {"id": "q3", "position_m": [0.3, -2.5, 1.6], "charge_C": 0.9e-6},
    ]
    sphere = {"center_m": c, "radius_m": R, "boundary": boundary, **extra}
    base_model = {
        "model_version": 1,
        "kind": "conducting_sphere",
        "sphere": sphere,
        "free_charges": q_list,
        "charge_force_observations": [{"id": f"f_{q['id']}", "charge_id": q["id"]} for q in q_list],
    }
    base_report = _eval(base_model)
    assert base_report["status"] == "ok"

    h = 1e-6
    for idx, q_rec in enumerate(q_list):
        f_analytic = base_report["charge_force_observations"][idx]["total_force_N"]
        f_fd = []
        for axis in range(3):
            q_plus = [dict(x, position_m=list(x["position_m"])) for x in q_list]
            q_minus = [dict(x, position_m=list(x["position_m"])) for x in q_list]
            q_plus[idx]["position_m"][axis] += h
            q_minus[idx]["position_m"][axis] -= h
            u_plus = _eval(dict(base_model, free_charges=q_plus))["system_interaction_energy"]["value_J"]
            u_minus = _eval(dict(base_model, free_charges=q_minus))["system_interaction_energy"]["value_J"]
            f_fd.append(-(u_plus - u_minus) / (2.0 * h))
        assert np.allclose(f_analytic, f_fd, rtol=1e-7, atol=1e-12)


@pytest.mark.parametrize(
    "boundary,extra",
    [
        ("grounded", {}),
        ("isolated_neutral", {}),
        ("isolated_charged", {"net_charge_C": 3.0e-6}),
    ],
)
def test_surface_charge_integral_matches_total_surface_charge(boundary, extra):
    R = 1.5
    # Gauss-Legendre in cos(theta) and uniform in phi for exact spherical quadrature
    n_theta, n_phi = 16, 32
    mu, w_mu = np.polynomial.legendre.leggauss(n_theta)
    phis = np.linspace(0.0, 2.0 * math.pi, n_phi, endpoint=False)
    dphi = 2.0 * math.pi / n_phi

    surface_probes = []
    weights = []
    idx = 0
    for m_val, wm in zip(mu, w_mu):
        sin_t = math.sqrt(max(0.0, 1.0 - float(m_val) ** 2))
        for phi in phis:
            x = R * sin_t * math.cos(float(phi))
            y = R * sin_t * math.sin(float(phi))
            z = R * float(m_val)
            # Re-project onto exact float64 radius R so |p| == R within tolerance
            norm = math.hypot(x, y, z)
            surface_probes.append({"id": f"s{idx}", "position_m": [x * R / norm, y * R / norm, z * R / norm]})
            weights.append(R * R * float(wm) * dphi)
            idx += 1

    model = {
        "model_version": 1,
        "kind": "conducting_sphere",
        "sphere": {"center_m": [0.0, 0.0, 0.0], "radius_m": R, "boundary": boundary, **extra},
        "free_charges": [
            {"id": "q1", "position_m": [3.5, 0.5, 0.0], "charge_C": 2.0e-6},
            {"id": "q2", "position_m": [-2.0, -3.0, 1.5], "charge_C": -1.2e-6},
        ],
        "surface_probes": surface_probes,
    }
    report = _eval(model)
    assert report["status"] == "ok"
    q_integral = sum(row["sigma_C_per_m2"] * w for row, w in zip(report["surface_probes"], weights))
    assert math.isclose(q_integral, report["total_surface_charge_C"], rel_tol=1e-6, abs_tol=1e-12)


def test_equipotential_continuity_and_translation_invariance():
    shift = np.array([12.5, -7.25, 4.75])
    R = 1.0
    base = {
        "model_version": 1,
        "kind": "conducting_sphere",
        "sphere": {"center_m": [0.0, 0.0, 0.0], "radius_m": R, "boundary": "isolated_charged", "net_charge_C": 5e-7},
        "free_charges": [
            {"id": "q1", "position_m": [2.2, 0.6, -0.4], "charge_C": 1.5e-6},
            {"id": "q2", "position_m": [-1.8, 2.1, 0.9], "charge_C": -0.8e-6},
        ],
        "probes": [
            {"id": "near_surf", "position_m": [0.0, R + 1e-7, 0.0]},
            {"id": "ext", "position_m": [1.0, -2.0, 1.5]},
            {"id": "inside", "position_m": [0.1, 0.2, -0.3]},
        ],
        "surface_probes": [{"id": "s1", "position_m": [0.0, R, 0.0]}],
        "charge_force_observations": [{"id": "f1", "charge_id": "q1"}],
    }
    r0 = _eval(base)
    assert r0["status"] == "ok"
    # Near-surface potential approaches V_sphere
    assert math.isclose(r0["probes"][0]["V_V"], r0["sphere_potential_V"], rel_tol=1e-5)

    shifted = json.loads(json.dumps(base))
    shifted["sphere"]["center_m"] = (np.array(base["sphere"]["center_m"]) + shift).tolist()
    for grp in ("free_charges", "probes", "surface_probes"):
        for item in shifted[grp]:
            item["position_m"] = (np.array(item["position_m"]) + shift).tolist()
    r1 = _eval(shifted)
    assert r1["status"] == "ok"
    assert math.isclose(r1["sphere_potential_V"], r0["sphere_potential_V"], rel_tol=1e-13)
    assert math.isclose(r1["system_interaction_energy"]["value_J"], r0["system_interaction_energy"]["value_J"], rel_tol=1e-13)
    assert np.allclose(r1["probes"][1]["E_N_C"], r0["probes"][1]["E_N_C"], rtol=1e-13)
    assert math.isclose(r1["surface_probes"][0]["sigma_C_per_m2"], r0["surface_probes"][0]["sigma_C_per_m2"], rel_tol=1e-13)
    assert np.allclose(
        r1["charge_force_observations"][0]["total_force_N"],
        r0["charge_force_observations"][0]["total_force_N"],
        rtol=1e-13,
    )


def test_exact_symmetry_and_72_decade_cancellation():
    # Opposite equal charges at (+3, 0, 0) and (-3, 0, 0): exact zero potential on x=0 plane,
    # exact zero total induced charge on grounded sphere, exact zero floating V_sphere on isolated_neutral.
    R = 1.0
    d = 3.0
    q_big = 1.0
    q_tiny = 1e-72
    model = {
        "model_version": 1,
        "kind": "conducting_sphere",
        "sphere": {"center_m": [0.0, 0.0, 0.0], "radius_m": R, "boundary": "isolated_neutral"},
        "free_charges": [
            {"id": "q_pos", "position_m": [d, 0.0, 0.0], "charge_C": q_big},
            {"id": "q_neg", "position_m": [-d, 0.0, 0.0], "charge_C": -q_big},
            {"id": "q_tiny", "position_m": [0.0, 2.0, 0.0], "charge_C": q_tiny},
        ],
        "probes": [{"id": "inside", "position_m": [0.0, 0.0, 0.0]}],
        "surface_probes": [{"id": "s_z", "position_m": [0.0, 0.0, R]}],
    }
    report = _eval(model)
    assert report["status"] == "ok"
    # V_sphere = k * q_tiny / 2.0 (72 decades smaller than individual q_big terms!)
    v_sph_exp = K_E * q_tiny / 2.0
    assert math.isclose(report["sphere_potential_V"], v_sph_exp, rel_tol=1e-13)
    assert math.isclose(report["probes"][0]["V_V"], v_sph_exp, rel_tol=1e-13)
    # Surface charge at (0, 0, 1): q_pos and q_neg cancel identically, leaving only q_tiny
    dist_tiny = math.hypot(2.0, 1.0)
    sig_exp = (q_tiny * R / 2.0) / (4.0 * math.pi * R * R) - q_tiny * (4.0 - 1.0) / (4.0 * math.pi * R * dist_tiny**3)
    assert math.isclose(report["surface_probes"][0]["sigma_C_per_m2"], sig_exp, rel_tol=1e-13)


def test_many_charges_bounded_runtime():
    # 60 external charges around an isolated charged sphere must finish fast via O(M) fast path.
    n = 60
    charges = [
        {
            "id": f"q{i}",
            "position_m": [
                (2.2 + 0.05 * i) * math.cos(0.7 * i),
                (2.2 + 0.05 * i) * math.sin(0.7 * i),
                1.0 + 0.02 * i,
            ],
            "charge_C": ((-1.0) ** i) * (1.0 + 0.03 * i) * 1e-6,
        }
        for i in range(n)
    ]
    model = {
        "model_version": 1,
        "kind": "conducting_sphere",
        "sphere": {"center_m": [0.0, 0.0, 0.0], "radius_m": 1.0, "boundary": "isolated_charged", "net_charge_C": 5e-6},
        "free_charges": charges,
        "probes": [{"id": "p1", "position_m": [0.0, 0.0, 2.0]}],
        "surface_probes": [{"id": "s1", "position_m": [0.0, 0.0, 1.0]}],
        "charge_force_observations": [{"id": "f0", "charge_id": "q0"}],
    }
    t0 = time.perf_counter()
    report = _eval(model)
    elapsed = time.perf_counter() - t0
    assert report["status"] == "ok"
    assert elapsed < 5.0


def test_domain_errors_and_schema_refusals():
    # Free charge inside sphere -> refused
    with pytest.raises(ValueError, match="strictly outside"):
        _eval({
            "model_version": 1,
            "kind": "conducting_sphere",
            "sphere": {"center_m": [0, 0, 0], "radius_m": 1.0, "boundary": "grounded"},
            "free_charges": [{"id": "q1", "position_m": [0.5, 0, 0], "charge_C": 1e-6}],
            "probes": [{"id": "p1", "position_m": [2, 0, 0]}],
        })

    # Free charge on sphere surface -> refused
    with pytest.raises(ValueError, match="strictly outside"):
        _eval({
            "model_version": 1,
            "kind": "conducting_sphere",
            "sphere": {"center_m": [0, 0, 0], "radius_m": 1.0, "boundary": "grounded"},
            "free_charges": [{"id": "q1", "position_m": [1.0, 0, 0], "charge_C": 1e-6}],
            "probes": [{"id": "p1", "position_m": [2, 0, 0]}],
        })

    # Surface probe off sphere -> refused
    with pytest.raises(ValueError, match="does not lie on the conducting sphere"):
        _eval({
            "model_version": 1,
            "kind": "conducting_sphere",
            "sphere": {"center_m": [0, 0, 0], "radius_m": 1.0, "boundary": "grounded"},
            "free_charges": [{"id": "q1", "position_m": [2.0, 0, 0], "charge_C": 1e-6}],
            "surface_probes": [{"id": "s1", "position_m": [1.05, 0, 0]}],
        })

    # net_charge_C forbidden for grounded and isolated_neutral; required for isolated_charged
    with pytest.raises(ValueError, match="must not supply net_charge_C"):
        _eval({
            "model_version": 1,
            "kind": "conducting_sphere",
            "sphere": {"center_m": [0, 0, 0], "radius_m": 1.0, "boundary": "grounded", "net_charge_C": 0.0},
            "free_charges": [{"id": "q1", "position_m": [2.0, 0, 0], "charge_C": 1e-6}],
            "probes": [{"id": "p1", "position_m": [3, 0, 0]}],
        })
    with pytest.raises(ValueError, match="must not supply net_charge_C"):
        _eval({
            "model_version": 1,
            "kind": "conducting_sphere",
            "sphere": {"center_m": [0, 0, 0], "radius_m": 1.0, "boundary": "isolated_neutral", "net_charge_C": 0.0},
            "free_charges": [{"id": "q1", "position_m": [2.0, 0, 0], "charge_C": 1e-6}],
            "probes": [{"id": "p1", "position_m": [3, 0, 0]}],
        })
    with pytest.raises(ValueError, match="requires net_charge_C"):
        _eval({
            "model_version": 1,
            "kind": "conducting_sphere",
            "sphere": {"center_m": [0, 0, 0], "radius_m": 1.0, "boundary": "isolated_charged"},
            "free_charges": [{"id": "q1", "position_m": [2.0, 0, 0], "charge_C": 1e-6}],
            "probes": [{"id": "p1", "position_m": [3, 0, 0]}],
        })

    # Unresolved tiny radius at large offset -> refused
    with pytest.raises(ValueError, match="unresolved relative to center_m"):
        _eval({
            "model_version": 1,
            "kind": "conducting_sphere",
            "sphere": {"center_m": [1e4, 0, 0], "radius_m": 1e-13, "boundary": "grounded"},
            "free_charges": [{"id": "q1", "position_m": [1e4 + 1.0, 0, 0], "charge_C": 1e-6}],
            "probes": [{"id": "p1", "position_m": [1e4 + 2.0, 0, 0]}],
        })

    # Unknown boundary / non-positive radius / empty observations -> refused
    with pytest.raises(ValueError, match="boundary"):
        _eval({
            "model_version": 1,
            "kind": "conducting_sphere",
            "sphere": {"center_m": [0, 0, 0], "radius_m": 1.0, "boundary": "floating"},
            "free_charges": [{"id": "q1", "position_m": [2.0, 0, 0], "charge_C": 1e-6}],
            "probes": [{"id": "p1", "position_m": [3, 0, 0]}],
        })
    with pytest.raises(ValueError, match="radius_m"):
        _eval({
            "model_version": 1,
            "kind": "conducting_sphere",
            "sphere": {"center_m": [0, 0, 0], "radius_m": 0.0, "boundary": "grounded"},
            "free_charges": [{"id": "q1", "position_m": [2.0, 0, 0], "charge_C": 1e-6}],
            "probes": [{"id": "p1", "position_m": [3, 0, 0]}],
        })
    with pytest.raises(ValueError, match="at least one"):
        _eval({
            "model_version": 1,
            "kind": "conducting_sphere",
            "sphere": {"center_m": [0, 0, 0], "radius_m": 1.0, "boundary": "grounded"},
            "free_charges": [{"id": "q1", "position_m": [2.0, 0, 0], "charge_C": 1e-6}],
        })

    # Coincident free charges & probe on free charge -> domain_error, partial status
    rep = _eval({
        "model_version": 1,
        "kind": "conducting_sphere",
        "sphere": {"center_m": [0, 0, 0], "radius_m": 1.0, "boundary": "grounded"},
        "free_charges": [
            {"id": "q1", "position_m": [2.0, 0, 0], "charge_C": 1e-6},
            {"id": "q2", "position_m": [2.0, 0, 0], "charge_C": 1e-6},
        ],
        "probes": [
            {"id": "p_on_q", "position_m": [2.0, 0, 0]},
            {"id": "p_ok", "position_m": [0, 2.0, 0]},
        ],
        "charge_force_observations": [{"id": "f1", "charge_id": "q1"}],
    })
    assert rep["status"] == "partial"
    assert rep["probes"][0]["status"] == "domain_error"
    assert rep["probes"][1]["status"] == "ok"
    assert rep["charge_force_observations"][0]["status"] == "domain_error"
    assert rep["system_interaction_energy"]["status"] == "domain_error"


def test_shifted_microsphere_surface_probe_membership_guard():
    # Shifted microsphere: conservative exclusion tolerance (64*ulp*|center| ~ 2.84e-10 m)
    # must NOT certify physically exterior (1.25 R), interior (0.75 R), or uncertifiable
    # float64-rounded points as valid surface_probes, while exact on-surface points pass.
    base = {
        "model_version": 1,
        "kind": "conducting_sphere",
        "sphere": {
            "center_m": [10000.0, 0.0, 0.0],
            "radius_m": 1e-9,
            "boundary": "isolated_charged",
            "net_charge_C": 1e-18,
        },
        "free_charges": [{"id": "z", "position_m": [10001.0, 0.0, 0.0], "charge_C": 0.0}],
    }
    for bad_pos in (
        [10000.00000000125, 0.0, 0.0],  # ~1.25 R exterior
        [10000.00000000075, 0.0, 0.0],  # ~0.75 R interior
        [10000.000000001, 0.0, 0.0],    # ~5e-4 R float64 rounding (uncertifiable)
    ):
        with pytest.raises(ValueError, match="does not lie on the conducting sphere"):
            _eval(dict(base, surface_probes=[{"id": "off", "position_m": bad_pos}]))

    # Exact representable on-surface point on the shifted microsphere passes cleanly.
    ok_rep = _eval(dict(base, surface_probes=[{"id": "on_y", "position_m": [10000.0, 1e-9, 0.0]}]))
    assert ok_rep["status"] == "ok"
    sig_exp = 1e-18 / (4.0 * math.pi * (1e-9) ** 2)
    assert math.isclose(ok_rep["surface_probes"][0]["sigma_C_per_m2"], sig_exp, rel_tol=1e-13)
    assert math.isclose(ok_rep["surface_probes"][0]["E_vacuum_side_N_C"][1], sig_exp / epsilon_0, rel_tol=1e-13)

    # Moderately translated small sphere where float64 roundoff is well within 1e-9 * R passes.
    mod_rep = _eval({
        "model_version": 1,
        "kind": "conducting_sphere",
        "sphere": {
            "center_m": [1000.0, 0.0, 0.0],
            "radius_m": 1e-3,
            "boundary": "isolated_charged",
            "net_charge_C": 1e-12,
        },
        "free_charges": [{"id": "z", "position_m": [1001.0, 0.0, 0.0], "charge_C": 0.0}],
        "surface_probes": [{"id": "on_x", "position_m": [1000.001, 0.0, 0.0]}],
    })
    assert mod_rep["status"] == "ok"
    sig_mod = 1e-12 / (4.0 * math.pi * (1e-3) ** 2)
    assert math.isclose(mod_rep["surface_probes"][0]["sigma_C_per_m2"], sig_mod, rel_tol=1e-13)


def test_shifted_near_charge_surface_probe_witness():
    # Shifted sphere (center [0, 100000, 0], R=1) with a very close charge 4e-9 m outside:
    # 1. Off-surface point [1.0000000009, 100000, 0] is ~4e6 local ULPs off r=R -> refused.
    base = {
        "model_version": 1,
        "kind": "conducting_sphere",
        "sphere": {"center_m": [0.0, 100000.0, 0.0], "radius_m": 1.0, "boundary": "grounded"},
        "free_charges": [{"id": "q", "position_m": [1.000000004, 100000.0, 0.0], "charge_C": 1e-18}],
    }
    with pytest.raises(ValueError, match="does not lie on the conducting sphere"):
        _eval(dict(base, surface_probes=[{"id": "off", "position_m": [1.0000000009, 100000.0, 0.0]}]))

    # 2. Exact true-surface pole [1.0, 100000.0, 0.0] succeeds with the exact boundary density.
    ok_rep = _eval(dict(base, surface_probes=[{"id": "pole", "position_m": [1.0, 100000.0, 0.0]}]))
    assert ok_rep["status"] == "ok"
    d = 1.000000004
    sig_exp = -1e-18 * (d + 1.0) / (4.0 * math.pi * (d - 1.0) ** 2)
    assert math.isclose(ok_rep["surface_probes"][0]["sigma_C_per_m2"], sig_exp, rel_tol=1e-14)

    # 3. Even when a radial offset is within local coordinate ULP (e.g. shifted along +x),
    #    if |r - R| is not negligible compared to a nearby free charge distance, fail closed.
    x_off = 90001.0 + 4.0 * math.ulp(90001.0)
    rot_rep = _eval({
        "model_version": 1,
        "kind": "conducting_sphere",
        "sphere": {"center_m": [90000.0, 0.0, 0.0], "radius_m": 1.0, "boundary": "grounded"},
        "free_charges": [{"id": "q", "position_m": [90001.000000004, 0.0, 0.0], "charge_C": 1e-18}],
        "surface_probes": [{"id": "near_off", "position_m": [x_off, 0.0, 0.0]}],
    })
    assert rot_rep["status"] == "failed"
    assert rot_rep["surface_probes"][0]["status"] == "numerical_error"
    assert rot_rep["surface_probes"][0]["sigma_C_per_m2"] is None
    assert rot_rep["surface_probes"][0]["E_vacuum_side_N_C"] is None


def test_example_cli_capabilities_and_fresh_output(tmp_path: Path):
    caps = get_capabilities()
    assert "conducting_sphere" in caps["commands"]
    assert caps["conducting_sphere"]["kind"] == "conducting_sphere"
    assert caps["conducting_sphere"]["sphere_boundaries"] == [
        "grounded",
        "isolated_neutral",
        "isolated_charged",
    ]

    example = Path("examples/conductors/conducting_sphere_charges.json")
    assert example.exists()
    out_file = tmp_path / "sphere_report.json"
    rc = cli_main(["conducting-sphere", str(example), "--output", str(out_file)])
    assert rc == 0
    saved = json.loads(out_file.read_text(encoding="utf-8"))
    assert saved["status"] == "ok"
    assert saved["kind"] == "conducting_sphere"
    assert saved["total_surface_charge_C"] == 0.0

    # Refuses overwriting existing report
    rc_dup = cli_main(["conducting-sphere", str(example), "--output", str(out_file)])
    assert rc_dup != 0

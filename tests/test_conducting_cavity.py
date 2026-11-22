"""Independent analytic, shielding, quadrature, cancellation, and schema tests for conducting_cavity V1."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
from scipy.constants import epsilon_0

from emfeeld.capabilities import get_capabilities
from emfeeld.cli import main as cli_main
from emfeeld.conducting_cavity import evaluate

K_E = 1.0 / (4.0 * math.pi * epsilon_0)


def _eval(model: dict) -> dict:
    return evaluate(json.dumps(model).encode("utf-8"))


def test_grounded_cavity_single_offcenter_charge_and_complete_shielding():
    R_in, R_out = 1.0, 1.5
    d = 0.5
    q = 2e-6
    model = {
        "model_version": 1,
        "kind": "conducting_cavity",
        "cavity": {
            "center_m": [0.0, 0.0, 0.0],
            "inner_radius_m": R_in,
            "outer_radius_m": R_out,
            "boundary": "grounded",
        },
        "free_charges": [{"id": "q1", "position_m": [d, 0.0, 0.0], "charge_C": q}],
        "probes": [
            {"id": "cav", "position_m": [0.0, 0.4, 0.0]},
            {"id": "on_inner", "position_m": [0.0, 0.0, R_in]},
            {"id": "wall", "position_m": [1.2, 0.0, 0.0]},
            {"id": "on_outer", "position_m": [0.0, R_out, 0.0]},
            {"id": "ext", "position_m": [3.0, 1.0, 0.0]},
        ],
        "surface_probes": [
            {"id": "in_near", "surface": "inner", "position_m": [R_in, 0.0, 0.0]},
            {"id": "in_far", "surface": "inner", "position_m": [-R_in, 0.0, 0.0]},
            {"id": "out_p", "surface": "outer", "position_m": [R_out, 0.0, 0.0]},
        ],
        "charge_force_observations": [{"id": "f1", "charge_id": "q1"}],
    }
    rep = _eval(model)
    assert rep["status"] == "partial"  # on_inner and on_outer probes are domain_error
    assert rep["conductor_potential_V"] == 0.0
    assert math.isclose(rep["inner_surface_charge_C"], -q, rel_tol=1e-14)
    assert rep["outer_surface_charge_C"] == 0.0
    assert rep["outer_field_energy_J"] == 0.0

    # Cavity interior probe at (0, 0.4, 0): image q' = -q R_in / d at (R_in^2/d, 0, 0) = (2, 0, 0)
    p_cav = rep["probes"][0]
    assert p_cav["status"] == "ok" and p_cav["region"] == "cavity_interior"
    q_img = -q * R_in / d
    x_img = R_in * R_in / d
    r_f = math.hypot(d, 0.4)
    r_i = math.hypot(x_img, 0.4)
    v_exp = K_E * (q / r_f + q_img / r_i)
    ex_exp = K_E * (q * (-d) / r_f**3 + q_img * (-x_img) / r_i**3)
    ey_exp = K_E * (q * 0.4 / r_f**3 + q_img * 0.4 / r_i**3)
    assert math.isclose(p_cav["V_V"], v_exp, rel_tol=1e-13)
    assert math.isclose(p_cav["E_N_C"][0], ex_exp, rel_tol=1e-13)
    assert math.isclose(p_cav["E_N_C"][1], ey_exp, rel_tol=1e-13)
    assert p_cav["E_N_C"][2] == 0.0

    # On-inner and on-outer general probes -> domain_error
    assert rep["probes"][1]["status"] == "domain_error" and rep["probes"][1]["region"] == "inner_conducting_surface"
    assert rep["probes"][3]["status"] == "domain_error" and rep["probes"][3]["region"] == "outer_conducting_surface"

    # Metal wall: E = 0, V = 0
    assert rep["probes"][2]["status"] == "ok" and rep["probes"][2]["region"] == "conductor_wall"
    assert rep["probes"][2]["E_N_C"] == [0.0, 0.0, 0.0] and rep["probes"][2]["V_V"] == 0.0

    # Grounded exterior: complete electrostatic shielding (E = 0, V = 0)
    assert rep["probes"][4]["status"] == "ok" and rep["probes"][4]["region"] == "physical_exterior"
    assert rep["probes"][4]["E_N_C"] == [0.0, 0.0, 0.0] and rep["probes"][4]["V_V"] == 0.0

    # Inner surface probes: sigma_in = -q (R_in^2 - d^2) / (4 pi R_in |p - r_q|^3), E(R_in^-) = (sigma / eps0) (-r_hat)
    for row, dist, n_in in [
        (rep["surface_probes"][0], R_in - d, np.array([-1.0, 0.0, 0.0])),
        (rep["surface_probes"][1], R_in + d, np.array([+1.0, 0.0, 0.0])),
    ]:
        assert row["status"] == "ok" and row["surface"] == "inner"
        sig_exp = -q * (R_in * R_in - d * d) / (4.0 * math.pi * R_in * dist**3)
        assert math.isclose(row["sigma_C_per_m2"], sig_exp, rel_tol=1e-13)
        assert np.allclose(row["E_vacuum_side_N_C"], (sig_exp / epsilon_0) * n_in, rtol=1e-13, atol=1e-12)

    # Outer surface probe on grounded shell: sigma_out = 0, E = 0
    assert rep["surface_probes"][2]["status"] == "ok"
    assert rep["surface_probes"][2]["sigma_C_per_m2"] == 0.0
    assert rep["surface_probes"][2]["E_vacuum_side_N_C"] == [0.0, 0.0, 0.0]

    # Force on q1: F_x = +k q^2 R_in d / (R_in^2 - d^2)^2 (attracted toward nearer wall +x)
    fx_exp = K_E * q * q * R_in * d / (R_in * R_in - d * d) ** 2
    f1 = rep["charge_force_observations"][0]
    assert f1["status"] == "ok"
    assert math.isclose(f1["conductor_force_N"][0], fx_exp, rel_tol=1e-13)
    assert f1["conductor_force_N"][1] == 0.0 and f1["conductor_force_N"][2] == 0.0

    # Cavity interaction energy: U = -k q^2 R_in / (2 (R_in^2 - d^2))
    u_exp = -K_E * q * q * R_in / (2.0 * (R_in * R_in - d * d))
    assert math.isclose(rep["cavity_interaction_energy"]["value_J"], u_exp, rel_tol=1e-13)


def test_centered_charge_exact_limit_and_isolated_shielding():
    R_in, R_out = 1.0, 2.0
    q = 3e-6
    q_cond = -1e-6
    model = {
        "model_version": 1,
        "kind": "conducting_cavity",
        "cavity": {
            "center_m": [0.0, 0.0, 0.0],
            "inner_radius_m": R_in,
            "outer_radius_m": R_out,
            "boundary": "isolated_charged",
            "net_conductor_charge_C": q_cond,
        },
        "free_charges": [{"id": "q0", "position_m": [0.0, 0.0, 0.0], "charge_C": q}],
        "probes": [
            {"id": "cav", "position_m": [0.5, 0.0, 0.0]},
            {"id": "wall", "position_m": [1.5, 0.0, 0.0]},
            {"id": "ext", "position_m": [0.0, 4.0, 0.0]},
        ],
        "surface_probes": [
            {"id": "in_s", "surface": "inner", "position_m": [0.0, R_in, 0.0]},
            {"id": "out_s", "surface": "outer", "position_m": [0.0, R_out, 0.0]},
        ],
        "charge_force_observations": [{"id": "f0", "charge_id": "q0"}],
    }
    rep = _eval(model)
    assert rep["status"] == "ok"
    q_out = q_cond + q  # +2e-6 C
    v_cond_exp = K_E * q_out / R_out
    assert math.isclose(rep["inner_surface_charge_C"], -q, rel_tol=1e-14)
    assert math.isclose(rep["outer_surface_charge_C"], q_out, rel_tol=1e-14)
    assert math.isclose(rep["conductor_potential_V"], v_cond_exp, rel_tol=1e-14)
    assert math.isclose(rep["outer_field_energy_J"], K_E * q_out * q_out / (2.0 * R_out), rel_tol=1e-14)

    # Inside cavity at r = 0.5: E = k q / r^2 along +x, V = V_cond + k q (1/r - 1/R_in)
    p_cav = rep["probes"][0]
    assert math.isclose(p_cav["E_N_C"][0], K_E * q / 0.25, rel_tol=1e-14)
    assert math.isclose(p_cav["V_V"], v_cond_exp + K_E * q * (1.0 / 0.5 - 1.0 / R_in), rel_tol=1e-14)

    # Metal wall: E = 0, V = V_cond
    assert rep["probes"][1]["E_N_C"] == [0.0, 0.0, 0.0]
    assert math.isclose(rep["probes"][1]["V_V"], v_cond_exp, rel_tol=1e-14)

    # Exterior at (0, 4, 0): E = k Q_outer / 16 along +y, V = k Q_outer / 4
    assert math.isclose(rep["probes"][2]["E_N_C"][1], K_E * q_out / 16.0, rel_tol=1e-14)
    assert math.isclose(rep["probes"][2]["V_V"], K_E * q_out / 4.0, rel_tol=1e-14)

    # Uniform inner & outer surface densities
    assert math.isclose(rep["surface_probes"][0]["sigma_C_per_m2"], -q / (4.0 * math.pi * R_in**2), rel_tol=1e-14)
    assert math.isclose(rep["surface_probes"][1]["sigma_C_per_m2"], q_out / (4.0 * math.pi * R_out**2), rel_tol=1e-14)

    # Force on centered charge is identically zero; cavity energy = -k q^2 / (2 R_in)
    assert rep["charge_force_observations"][0]["total_force_N"] == [0.0, 0.0, 0.0]
    assert math.isclose(rep["cavity_interaction_energy"]["value_J"], -K_E * q * q / (2.0 * R_in), rel_tol=1e-14)


@pytest.mark.parametrize(
    "boundary,extra",
    [
        ("grounded", {}),
        ("isolated_neutral", {}),
        ("isolated_charged", {"net_conductor_charge_C": 1.2e-6}),
    ],
)
def test_multi_charge_force_equals_negative_cavity_energy_gradient_and_exterior_independence(boundary, extra):
    R_in, R_out = 1.5, 2.2
    c = [-0.4, 0.6, 0.2]
    q_list = [
        {"id": "q1", "position_m": [-0.4, 0.6, 0.2], "charge_C": 1.0e-6},          # exact center!
        {"id": "q2", "position_m": [0.2, 0.9, -0.1], "charge_C": -0.7e-6},
        {"id": "q3", "position_m": [-0.9, 0.1, 0.7], "charge_C": 0.5e-6},
    ]
    cav = {"center_m": c, "inner_radius_m": R_in, "outer_radius_m": R_out, "boundary": boundary, **extra}
    base = {
        "model_version": 1,
        "kind": "conducting_cavity",
        "cavity": cav,
        "free_charges": q_list,
        "probes": [{"id": "ext", "position_m": [4.0, -3.0, 2.0]}],
        "charge_force_observations": [{"id": f"f_{q['id']}", "charge_id": q["id"]} for q in q_list],
    }
    r0 = _eval(base)
    assert r0["status"] == "ok"

    h = 1e-6
    for idx in range(len(q_list)):
        f_analytic = r0["charge_force_observations"][idx]["total_force_N"]
        f_fd = []
        for axis in range(3):
            qp = [dict(x, position_m=list(x["position_m"])) for x in q_list]
            qm = [dict(x, position_m=list(x["position_m"])) for x in q_list]
            qp[idx]["position_m"][axis] += h
            qm[idx]["position_m"][axis] -= h
            rp = _eval(dict(base, free_charges=qp))
            rm = _eval(dict(base, free_charges=qm))
            # Exterior field must be completely independent of cavity charge positions!
            assert rp["probes"][0]["E_N_C"] == r0["probes"][0]["E_N_C"]
            assert rp["probes"][0]["V_V"] == r0["probes"][0]["V_V"]
            f_fd.append(
                -(rp["cavity_interaction_energy"]["value_J"] - rm["cavity_interaction_energy"]["value_J"]) / (2.0 * h)
            )
        assert np.allclose(f_analytic, f_fd, rtol=1e-7, atol=1e-12)


def test_inner_surface_quadrature_equals_negative_total_cavity_charge():
    R_in, R_out = 1.2, 1.8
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
            x = R_in * sin_t * math.cos(float(phi))
            y = R_in * sin_t * math.sin(float(phi))
            z = R_in * float(m_val)
            norm = math.hypot(x, y, z)
            surface_probes.append({
                "id": f"s{idx}",
                "surface": "inner",
                "position_m": [x * R_in / norm, y * R_in / norm, z * R_in / norm],
            })
            weights.append(R_in * R_in * float(wm) * dphi)
            idx += 1

    rep = _eval({
        "model_version": 1,
        "kind": "conducting_cavity",
        "cavity": {"center_m": [0, 0, 0], "inner_radius_m": R_in, "outer_radius_m": R_out, "boundary": "isolated_neutral"},
        "free_charges": [
            {"id": "q1", "position_m": [0.4, -0.2, 0.1], "charge_C": 2.5e-6},
            {"id": "q2", "position_m": [-0.3, 0.35, -0.2], "charge_C": -0.9e-6},
        ],
        "surface_probes": surface_probes,
    })
    assert rep["status"] == "ok"
    q_int = sum(row["sigma_C_per_m2"] * w for row, w in zip(rep["surface_probes"], weights))
    assert math.isclose(q_int, rep["inner_surface_charge_C"], rel_tol=1e-6)


def test_surface_membership_guard_and_schema_refusals():
    # Shifted near-charge inner surface probe witness (PR #79 lesson applied from day 1)
    base = {
        "model_version": 1,
        "kind": "conducting_cavity",
        "cavity": {"center_m": [0.0, 100000.0, 0.0], "inner_radius_m": 1.0, "outer_radius_m": 1.5, "boundary": "grounded"},
        "free_charges": [{"id": "q", "position_m": [0.999999996, 100000.0, 0.0], "charge_C": 1e-18}],
    }
    with pytest.raises(ValueError, match="does not lie on the inner conducting surface"):
        _eval(dict(base, surface_probes=[{"id": "off", "surface": "inner", "position_m": [0.9999999991, 100000.0, 0.0]}]))

    # Free charge outside or on cavity wall -> refused
    with pytest.raises(ValueError, match="strictly inside"):
        _eval({
            "model_version": 1,
            "kind": "conducting_cavity",
            "cavity": {"center_m": [0, 0, 0], "inner_radius_m": 1.0, "outer_radius_m": 1.5, "boundary": "grounded"},
            "free_charges": [{"id": "q1", "position_m": [1.0, 0, 0], "charge_C": 1e-6}],
            "probes": [{"id": "p1", "position_m": [0, 0, 0]}],
        })

    # outer_radius_m <= inner_radius_m -> refused
    with pytest.raises(ValueError, match="outer_radius_m"):
        _eval({
            "model_version": 1,
            "kind": "conducting_cavity",
            "cavity": {"center_m": [0, 0, 0], "inner_radius_m": 1.5, "outer_radius_m": 1.5, "boundary": "grounded"},
            "free_charges": [{"id": "q1", "position_m": [0, 0, 0], "charge_C": 1e-6}],
            "probes": [{"id": "p1", "position_m": [0.5, 0, 0]}],
        })

    # net_conductor_charge_C rules
    with pytest.raises(ValueError, match="must not supply net_conductor_charge_C"):
        _eval({
            "model_version": 1,
            "kind": "conducting_cavity",
            "cavity": {"center_m": [0, 0, 0], "inner_radius_m": 1.0, "outer_radius_m": 1.5, "boundary": "grounded", "net_conductor_charge_C": 0.0},
            "free_charges": [{"id": "q1", "position_m": [0, 0, 0], "charge_C": 1e-6}],
            "probes": [{"id": "p1", "position_m": [0.5, 0, 0]}],
        })
    with pytest.raises(ValueError, match="requires net_conductor_charge_C"):
        _eval({
            "model_version": 1,
            "kind": "conducting_cavity",
            "cavity": {"center_m": [0, 0, 0], "inner_radius_m": 1.0, "outer_radius_m": 1.5, "boundary": "isolated_charged"},
            "free_charges": [{"id": "q1", "position_m": [0, 0, 0], "charge_C": 1e-6}],
            "probes": [{"id": "p1", "position_m": [0.5, 0, 0]}],
        })


def test_example_cli_capabilities_and_fresh_output(tmp_path: Path):
    caps = get_capabilities()
    assert "conducting_cavity" in caps["commands"]
    assert caps["conducting_cavity"]["kind"] == "conducting_cavity"

    example = Path("examples/conductors/conducting_cavity_charges.json")
    assert example.exists()
    out_file = tmp_path / "cavity_report.json"
    assert cli_main(["conducting-cavity", str(example), "--output", str(out_file)]) == 0
    saved = json.loads(out_file.read_text(encoding="utf-8"))
    assert saved["status"] == "ok"
    assert saved["kind"] == "conducting_cavity"
    assert math.isclose(saved["inner_surface_charge_C"], -1e-6, rel_tol=1e-14)
    assert math.isclose(saved["outer_surface_charge_C"], +1e-6, rel_tol=1e-14)
    assert cli_main(["conducting-cavity", str(example), "--output", str(out_file)]) != 0

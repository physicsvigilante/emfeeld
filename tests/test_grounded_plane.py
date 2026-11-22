import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pytest
from scipy.constants import epsilon_0

from emfeeld.capabilities import get_capabilities
from emfeeld.cli import main
from emfeeld.grounded_plane import evaluate


EXAMPLE = Path(__file__).resolve().parents[1] / "examples/conductors/grounded_plane_charges.json"
K_E = 1.0 / (4.0 * math.pi * epsilon_0)


def run(model):
    return evaluate(json.dumps(model).encode())


def _single_charge_model(q=3e-9, d=0.5):
    return {
        "model_version": 1,
        "kind": "grounded_conducting_plane",
        "plane": {"origin_m": [0, 0, 0], "normal": [0, 0, 1]},
        "free_charges": [{"id": "q1", "position_m": [0, 0, d], "charge_C": q}],
        "probes": [
            {"id": "vac_axis", "position_m": [0, 0, 2 * d]},
            {"id": "vac_off", "position_m": [d, 0, d]},
            {"id": "conductor_side", "position_m": [0, 0, -d]},
            {"id": "conductor_image_loc", "position_m": [0, 0, -d]},
        ],
        "surface_probes": [
            {"id": "foot", "position_m": [0, 0, 0]},
            {"id": "ring", "position_m": [d, 0, 0]},
        ],
        "charge_force_observations": [{"id": "f1", "charge_id": "q1"}],
    }


def test_single_charge_exact_analytic_field_potential_sigma_force_energy_and_sign_flip():
    q, d = 3e-9, 0.5
    rep = run(_single_charge_model(q, d))
    assert rep["status"] == "ok"
    assert rep["plane_potential_V"] == 0.0
    assert rep["total_induced_charge_C"] == pytest.approx(-q, rel=1e-15, abs=0)

    # Half-space assembly energy U = -q^2 / (16 pi eps0 d) (exact factor of 1/2!)
    u_expected = -(q * q) / (16.0 * math.pi * epsilon_0 * d)
    assert rep["system_interaction_energy"]["status"] == "ok"
    assert rep["system_interaction_energy"]["value_J"] == pytest.approx(u_expected, rel=2e-15, abs=0)

    probes = {p["probe_id"]: p for p in rep["probes"]}
    # Conductor interior (even directly at the mathematical image location (0,0,-d)!): E=0, V=0
    c_img = probes["conductor_image_loc"]
    assert c_img["region"] == "conductor_interior"
    assert c_img["E_N_C"] == [0.0, 0.0, 0.0]
    assert c_img["V_V"] == 0.0

    # Physical half-space on-axis at z = 2d: free at +d (dist d), image at -d (dist 3d)
    p_ax = probes["vac_axis"]
    assert p_ax["region"] == "physical_half_space"
    e_z_exp = K_E * q * (1.0 / (d * d) - 1.0 / ((3.0 * d) ** 2))
    v_exp = K_E * q * (1.0 / d - 1.0 / (3.0 * d))
    assert p_ax["E_N_C"] == pytest.approx([0.0, 0.0, e_z_exp], rel=2e-15, abs=0)
    assert p_ax["V_V"] == pytest.approx(v_exp, rel=2e-15, abs=0)

    # Physical half-space off-axis at (d, 0, d): free disp (d,0,0), image disp (d,0,2d)
    p_off = probes["vac_off"]
    r_img = math.hypot(d, 2.0 * d)
    ex_exp = K_E * q * (1.0 / (d * d) - d / (r_img**3))
    ez_exp = K_E * (-q) * (2.0 * d) / (r_img**3)
    v_off_exp = K_E * q * (1.0 / d - 1.0 / r_img)
    assert p_off["E_N_C"] == pytest.approx([ex_exp, 0.0, ez_exp], rel=2e-15, abs=0)
    assert p_off["V_V"] == pytest.approx(v_off_exp, rel=2e-15, abs=0)

    # Surface charge density sigma(rho) = -q d / (2 pi (rho^2 + d^2)^(3/2)) and E(0+) = (sigma/eps0) n_hat
    surf = {s["probe_id"]: s for s in rep["surface_probes"]}
    sig0 = -q / (2.0 * math.pi * d * d)
    sig_r = -q * d / (2.0 * math.pi * (2.0 * d * d) ** 1.5)
    assert surf["foot"]["sigma_C_per_m2"] == pytest.approx(sig0, rel=2e-15, abs=0)
    assert surf["foot"]["E_vacuum_side_N_C"] == pytest.approx([0.0, 0.0, sig0 / epsilon_0], rel=2e-15, abs=0)
    assert surf["ring"]["sigma_C_per_m2"] == pytest.approx(sig_r, rel=2e-15, abs=0)
    assert surf["ring"]["E_vacuum_side_N_C"] == pytest.approx([0.0, 0.0, sig_r / epsilon_0], rel=2e-15, abs=0)

    # Attractive image force F = -q^2 / (16 pi eps0 d^2) n_hat
    f_exp = -(q * q) / (16.0 * math.pi * epsilon_0 * d * d)
    f_row = rep["charge_force_observations"][0]
    assert f_row["induced_force_N"] == pytest.approx([0.0, 0.0, f_exp], rel=2e-15, abs=0)
    assert f_row["other_free_charges_force_N"] == [0.0, 0.0, 0.0]
    assert f_row["total_force_N"] == pytest.approx([0.0, 0.0, f_exp], rel=2e-15, abs=0)

    # Sign reversal q -> -q flips E, V, sigma, total_induced_charge, preserves attractive force & energy
    rep_neg = run(_single_charge_model(-q, d))
    assert rep_neg["total_induced_charge_C"] == pytest.approx(q, rel=1e-15, abs=0)
    assert rep_neg["system_interaction_energy"]["value_J"] == pytest.approx(u_expected, rel=2e-15, abs=0)
    assert rep_neg["charge_force_observations"][0]["total_force_N"] == pytest.approx([0.0, 0.0, f_exp], rel=2e-15, abs=0)
    assert rep_neg["surface_probes"][0]["sigma_C_per_m2"] == pytest.approx(-sig0, rel=2e-15, abs=0)


def test_surface_density_radial_quadrature_converges_to_total_induced_charge():
    """Issue #42 check: integrating sampled sigma(rho) over the plane converges to -q."""
    q, d = 2e-9, 1.0
    # Change of variables rho = d * tan(theta), theta in [0, pi/2) -> dA = 2 pi d^2 tan(theta) sec^2(theta) dtheta
    n_pts = 400
    theta = (np.arange(n_pts) + 0.5) * (0.5 * math.pi / n_pts)
    dtheta = 0.5 * math.pi / n_pts
    rho = d * np.tan(theta)
    # Keep finite coordinates well within ±1e5 m
    mask = rho < 5e4
    rho, theta = rho[mask], theta[mask]
    model = {
        "model_version": 1,
        "kind": "grounded_conducting_plane",
        "plane": {"origin_m": [0, 0, 0], "normal": [0, 0, 1]},
        "free_charges": [{"id": "q1", "position_m": [0, 0, d], "charge_C": q}],
        "surface_probes": [{"id": f"p_{i}", "position_m": [float(r), 0.0, 0.0]} for i, r in enumerate(rho)],
    }
    rep = run(model)
    sigmas = np.array([row["sigma_C_per_m2"] for row in rep["surface_probes"]])
    jacobian = 2.0 * math.pi * d * d * np.tan(theta) / (np.cos(theta) ** 2)
    q_integrated = float(np.sum(sigmas * jacobian * dtheta))
    assert q_integrated == pytest.approx(-q, rel=1e-4)


def test_oblique_non_unit_plane_multi_charge_composition_and_boundary_conditions():
    """Unfamiliar tilted non-unit plane [1, 1, 1] through [1, 2, 3] with two unequal charges."""
    o = np.array([1.0, 2.0, 3.0])
    n_raw = np.array([1.0, 1.0, 1.0])
    n_hat = n_raw / np.linalg.norm(n_raw)
    # Place q1 at o + n_raw = (2,3,4) (height sqrt(3)), q2 at o + 2*n_raw + (1,-1,0) = (4,3,5) (height 2*sqrt(3))
    r1 = np.array([2.0, 3.0, 4.0])
    r2 = np.array([4.0, 3.0, 5.0])
    q1, q2 = 4e-9, -1.5e-9
    # Surface point on plane: (o + (1, -1, 0)) = (2, 1, 3) -> (p - o) . n_raw = 0 exact!
    p_surf = np.array([2.0, 1.0, 3.0])
    # Near-plane vacuum probe at p_surf + 1e-6 * n_raw
    p_near = p_surf + 1e-6 * n_raw
    # Conductor-side probe at o - n_raw = (0, 1, 2)
    p_cond = np.array([0.0, 1.0, 2.0])

    model = {
        "model_version": 1,
        "kind": "grounded_conducting_plane",
        "plane": {"origin_m": o.tolist(), "normal": n_raw.tolist()},
        "free_charges": [
            {"id": "c1", "position_m": r1.tolist(), "charge_C": q1},
            {"id": "c2", "position_m": r2.tolist(), "charge_C": q2},
        ],
        "probes": [
            {"id": "near_vac", "position_m": p_near.tolist()},
            {"id": "in_cond", "position_m": p_cond.tolist()},
        ],
        "surface_probes": [{"id": "s0", "position_m": p_surf.tolist()}],
        "charge_force_observations": [
            {"id": "fc1", "charge_id": "c1"},
            {"id": "fc2", "charge_id": "c2"},
        ],
    }
    rep = run(model)
    assert rep["status"] == "ok"
    assert rep["total_induced_charge_C"] == pytest.approx(-(q1 + q2), rel=1e-15)

    # Surface probe: E_vacuum_side is purely normal to the oblique plane (zero tangential component!)
    s0 = rep["surface_probes"][0]
    e_vac = np.array(s0["E_vacuum_side_N_C"])
    e_tan = e_vac - np.dot(e_vac, n_hat) * n_hat
    assert np.linalg.norm(e_tan) < 1e-14 * np.linalg.norm(e_vac)
    assert np.dot(e_vac, n_hat) * epsilon_0 == pytest.approx(s0["sigma_C_per_m2"], rel=2e-15)

    # Conductor interior: exact zero E and V
    probes = {p["probe_id"]: p for p in rep["probes"]}
    assert probes["in_cond"]["E_N_C"] == [0.0, 0.0, 0.0]
    assert probes["in_cond"]["V_V"] == 0.0

    # Near-plane vacuum probe: V is tiny (vanishes linearly with s -> 0) and E closely matches E(0+)
    e_near = np.array(probes["near_vac"]["E_N_C"])
    assert np.allclose(e_near, e_vac, rtol=1e-4)

    # Mutual free-charge forces obey Newton's third law (equal and opposite)
    forces = {f["id"]: f for f in rep["charge_force_observations"]}
    f12 = np.array(forces["fc1"]["other_free_charges_force_N"])
    f21 = np.array(forces["fc2"]["other_free_charges_force_N"])
    assert f12 == pytest.approx(-f21, rel=2e-15, abs=0)


def test_example_through_cli_and_fresh_output_safety(tmp_path, capsys):
    dest = tmp_path / "gp_report.json"
    raw = EXAMPLE.read_bytes()
    assert main(["grounded-plane", str(EXAMPLE), "--output", str(dest)]) == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep == json.loads(dest.read_bytes())
    assert rep["report_version"] == 1
    assert rep["kind"] == "grounded_conducting_plane"
    assert rep["input_sha256"] == hashlib.sha256(raw).hexdigest()
    assert rep["status"] == "ok"
    assert rep["total_induced_charge_C"] == pytest.approx(-1e-9, rel=1e-15)

    # Fresh-output protection
    saved = dest.read_bytes()
    assert main(["grounded-plane", str(EXAMPLE), "--output", str(dest)]) == 2
    assert dest.read_bytes() == saved


def test_domain_and_numerical_errors_produce_partial_status(tmp_path):
    model = {
        "model_version": 1,
        "kind": "grounded_conducting_plane",
        "plane": {"origin_m": [0, 0, 0], "normal": [0, 0, 1]},
        "free_charges": [
            {"id": "q1", "position_m": [0, 0, 1], "charge_C": 1e-9},
            {"id": "q2", "position_m": [0, 0, 1], "charge_C": 1e-9},
        ],
        "probes": [
            {"id": "on_plane", "position_m": [1, 0, 0]},
            {"id": "on_charge", "position_m": [0, 0, 1]},
            {"id": "good_cond", "position_m": [0, 0, -2]},
        ],
        "charge_force_observations": [{"id": "f1", "charge_id": "q1"}],
    }
    rep = run(model)
    assert rep["status"] == "partial"
    probes = {p["probe_id"]: p for p in rep["probes"]}
    assert probes["on_plane"]["status"] == "domain_error"
    assert probes["on_plane"]["V_V"] == 0.0 and probes["on_plane"]["E_N_C"] is None
    assert probes["on_charge"]["status"] == "domain_error"
    assert probes["on_charge"]["E_N_C"] is None and probes["on_charge"]["V_V"] is None
    assert probes["good_cond"]["status"] == "ok"
    assert rep["charge_force_observations"][0]["status"] == "domain_error"
    assert rep["system_interaction_energy"]["status"] == "domain_error"

    src = tmp_path / "partial_gp.json"
    src.write_text(json.dumps(model), encoding="utf-8")
    assert main(["grounded-plane", str(src)]) == 1

    # Subnormal force underflow (q = 1e-200 C -> F ~ 1e-390 N) must report numerical_error, not 0.0
    tiny = _single_charge_model(q=1e-200, d=1.0)
    r_tiny = run(tiny)
    assert r_tiny["charge_force_observations"][0]["status"] == "numerical_error"
    assert r_tiny["charge_force_observations"][0]["total_force_N"] is None


@pytest.mark.parametrize(
    "mutator",
    [
        lambda m: m.update(model_version=2),
        lambda m: m.update(kind="static_magnetic_field"),
        lambda m: m.update(extra_key=1),
        lambda m: m["plane"].update(normal=[0, 0, 0]),
        lambda m: m.update(free_charges=[]),
        lambda m: m["free_charges"][0].update(position_m=[0, 0, 0]),
        lambda m: m["free_charges"][0].update(position_m=[0, 0, -1]),
        lambda m: m["surface_probes"][0].update(position_m=[0, 0, 0.5]),
        lambda m: m["charge_force_observations"][0].update(charge_id="missing"),
        lambda m: (m.pop("probes"), m.pop("surface_probes"), m.pop("charge_force_observations")),
        lambda m: m["free_charges"][0].update(charge_C=True),
    ],
)
def test_schema_and_geometry_refusals(mutator):
    model = json.loads(EXAMPLE.read_bytes())
    mutator(model)
    with pytest.raises(ValueError):
        run(model)


def test_capabilities_lists_grounded_plane():
    caps = get_capabilities()
    assert "grounded_plane" in caps["commands"]
    gp = caps["grounded_conducting_plane"]
    assert gp["model_version"] == 1
    assert gp["kind"] == "grounded_conducting_plane"
    assert gp["example"] == "examples/conductors/grounded_plane_charges.json"


def test_cancellation_safe_and_permutation_invariant_across_field_surface_force_and_energy():
    """Regression for PR #78 P2: 72-decade cancellation across charge permutations."""
    import itertools

    charges = [
        {"id": "a", "position_m": [1, 0, 1], "charge_C": 1e-9},
        {"id": "tiny", "position_m": [2, 0, 1], "charge_C": 1e-80},
        {"id": "b", "position_m": [-1, 0, 1], "charge_C": 1e-9},
    ]
    # Exact analytic E_x at p=(0,0,1) from tiny alone:
    # free disp = (-2, 0, 0), r = 2; image at (2, 0, -1), disp = (-2, 0, 2), r = sqrt(8)
    expected_ex = K_E * 1e-80 * (-2.0 / 8.0 + 2.0 / (8.0**1.5))

    for perm in itertools.permutations(charges):
        model = {
            "model_version": 1,
            "kind": "grounded_conducting_plane",
            "plane": {"origin_m": [0, 0, 0], "normal": [0, 0, 1]},
            "free_charges": list(perm),
            "probes": [{"id": "p", "position_m": [0, 0, 1]}],
            "surface_probes": [{"id": "s", "position_m": [0, 0, 0]}],
            "charge_force_observations": [{"id": "ft", "charge_id": "tiny"}],
        }
        rep = run(model)
        assert rep["status"] == "ok"
        assert rep["probes"][0]["E_N_C"][0] == pytest.approx(expected_ex, rel=1e-14, abs=0)

    # Analogous 72-decade cancellation in surface density sigma, charge force F_x, and energy
    opp_charges = [
        {"id": "pos", "position_m": [1, 0, 1], "charge_C": 1e-9},
        {"id": "tiny", "position_m": [0, 0, 1], "charge_C": 1e-80},
        {"id": "neg", "position_m": [-1, 0, 1], "charge_C": -1e-9},
    ]
    expected_sigma0 = -1e-80 / (2.0 * math.pi)
    # At tiny=(0,0,1): pos and neg have symmetric +x / -x displacements with opposite charges -> F_x adds, F_z cancels!
    # Check sigma at (0,0,0) where pos and neg cancel identically, leaving only tiny!
    for perm in itertools.permutations(opp_charges):
        model = {
            "model_version": 1,
            "kind": "grounded_conducting_plane",
            "plane": {"origin_m": [0, 0, 0], "normal": [0, 0, 1]},
            "free_charges": list(perm),
            "surface_probes": [{"id": "s0", "position_m": [0, 0, 0]}],
            "charge_force_observations": [{"id": "ft", "charge_id": "tiny"}],
        }
        rep = run(model)
        assert rep["status"] == "ok"
        assert rep["surface_probes"][0]["sigma_C_per_m2"] == pytest.approx(expected_sigma0, rel=1e-14, abs=0)
        # On tiny at (0,0,1), pos and neg have opposite charges at symmetric x=+-1, z=1:
        # their free-charge and image-charge F_z contributions cancel identically, leaving only tiny's own image force!
        # Wait: tiny's own image force F_z = -(1e-80)^2 / (16 pi eps0) ~ -1e-151 N (normal binary64!).
        expected_fz_tiny = -(1e-80**2) / (16.0 * math.pi * epsilon_0)
        assert rep["charge_force_observations"][0]["total_force_N"][2] == pytest.approx(expected_fz_tiny, rel=1e-14, abs=0)

    # Assembly energy cancellation: two equal-and-opposite image-pair contributions + tiny charge
    # Verify system_interaction_energy is permutation-invariant across all 6 orderings
    u_vals = []
    for perm in itertools.permutations(opp_charges):
        rep = run({
            "model_version": 1,
            "kind": "grounded_conducting_plane",
            "plane": {"origin_m": [0, 0, 0], "normal": [0, 0, 1]},
            "free_charges": list(perm),
            "surface_probes": [{"id": "s0", "position_m": [0, 0, 0]}],
        })
        u_vals.append(rep["system_interaction_energy"]["value_J"])
    assert len(set(u_vals)) == 1


def test_four_charge_geometric_near_cancellation_beyond_160_digits():
    """Regression for PR #78 Round 2 P2: quadratic delta=1e-90 perturbation (~1e-180 residual)
    must not falsely return 0.0 at 160 digits; matches independent 400-digit Decimal reference."""
    from decimal import Decimal, localcontext
    from fractions import Fraction

    delta = 1e-90
    q = 1e-9
    model = {
        "model_version": 1,
        "kind": "grounded_conducting_plane",
        "plane": {"origin_m": [0, 0, 0], "normal": [0, 0, 1]},
        "free_charges": [
            {"id": "a", "position_m": [1, delta, 1], "charge_C": q},
            {"id": "b", "position_m": [-1, -delta, 1], "charge_C": q},
            {"id": "c", "position_m": [0, 1, 1], "charge_C": -q},
            {"id": "d", "position_m": [0, -1, 1], "charge_C": -q},
        ],
        "probes": [{"id": "p", "position_m": [0, 0, 2]}],
        "surface_probes": [{"id": "s", "position_m": [0, 0, 0]}],
    }
    rep = run(model)
    assert rep["status"] == "ok"

    # Independent 400-digit analytic reference using exact binary64 Fraction inputs
    pi_64 = Decimal("3.1415926535897932384626433832795028841971693993751058209749445923")
    with localcontext() as ctx:
        ctx.prec = 400
        d2_f = Fraction(delta) ** 2
        d2 = Decimal(d2_f.numerator) / Decimal(d2_f.denominator)
        q_f = Fraction(q)
        q_d = Decimal(q_f.numerator) / Decimal(q_f.denominator)
        eps_f = Fraction(epsilon_0)
        eps_d = Decimal(eps_f.numerator) / Decimal(eps_f.denominator)
        k_d = Decimal(1) / (Decimal(4) * pi_64 * eps_d)

        # At p=(0,0,2): free r^2 = 2 + d^2 (a,b) vs 2 (c,d); image r^2 = 10 + d^2 (a,b) vs 10 (c,d)
        r_f1 = (Decimal(2) + d2).sqrt()
        r_f0 = Decimal(2).sqrt()
        r_i1 = (Decimal(10) + d2).sqrt()
        r_i0 = Decimal(10).sqrt()
        # Two charges each for (+q) and (-q)
        v_ref = float(Decimal(2) * k_d * q_d * ((Decimal(1) / r_f1 - Decimal(1) / r_f0) - (Decimal(1) / r_i1 - Decimal(1) / r_i0)))
        ez_ref = float(
            Decimal(2) * k_d * q_d * (
                (Decimal(1) / (r_f1**3) - Decimal(1) / (r_f0**3))
                - Decimal(3) * (Decimal(1) / (r_i1**3) - Decimal(1) / (r_i0**3))
            )
        )
        # Surface sigma at s=(0,0,0): r^2 = 2 + d^2 (a,b) vs 2 (c,d), height = 1
        sig_ref = float(-Decimal(2) * q_d * (Decimal(1) / (r_f1**3) - Decimal(1) / (r_f0**3)) / (Decimal(2) * pi_64))

    probe = rep["probes"][0]
    surf = rep["surface_probes"][0]
    assert probe["E_N_C"][2] == pytest.approx(ez_ref, rel=1e-13, abs=0)
    assert probe["V_V"] == pytest.approx(v_ref, rel=1e-13, abs=0)
    assert surf["sigma_C_per_m2"] == pytest.approx(sig_ref, rel=1e-13, abs=0)
    assert probe["E_N_C"][2] != 0.0 and probe["V_V"] != 0.0 and surf["sigma_C_per_m2"] != 0.0
    # Exact symmetry in x and y still proves exact zero without false error
    assert probe["E_N_C"][0] == 0.0 and probe["E_N_C"][1] == 0.0


def test_moderate_60_charge_composition_avoids_quartic_slowdown():
    """Regression for PR #78 Round 3 P2: 60 generic charges complete quickly in O(N^2), not O(N^4)."""
    import random
    import time

    rng = random.Random(345)
    model = {
        "model_version": 1,
        "kind": "grounded_conducting_plane",
        "plane": {"origin_m": [0, 0, 0], "normal": [0, 0, 1]},
        "free_charges": [
            {
                "id": f"q_{i}",
                "position_m": [rng.uniform(-3.0, 3.0), rng.uniform(-3.0, 3.0), rng.uniform(0.5, 3.0)],
                "charge_C": 1e-9,
            }
            for i in range(60)
        ],
        "surface_probes": [{"id": "s", "position_m": [0, 0, 0]}],
    }
    t0 = time.perf_counter()
    rep = run(model)
    elapsed = time.perf_counter() - t0
    assert rep["status"] == "ok"
    assert rep["system_interaction_energy"]["status"] == "ok"
    assert rep["surface_probes"][0]["status"] == "ok"
    assert elapsed < 3.0

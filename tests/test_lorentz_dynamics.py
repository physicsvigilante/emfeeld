import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pytest
from scipy.constants import c, epsilon_0, mu_0

from emfeeld.capabilities import get_capabilities
from emfeeld.cli import main
from emfeeld.dynamics import Particle
from emfeeld.lorentz_dynamics import NonrelativisticLimitError, evaluate, integrate_lorentz
from emfeeld.magnetic_probes import UniformMagneticField
from emfeeld.wire_magnetism import InfiniteStraightWire


EXAMPLE = Path(__file__).resolve().parents[1] / "examples/magnetic/crossed_field_trajectories.json"


def packet():
    return json.loads(EXAMPLE.read_bytes())


def run(model):
    return evaluate(json.dumps(model).encode())


def test_crossed_field_example_cli_and_analytic_cycloid(tmp_path, capsys):
    dest = tmp_path / "lorentz_report.json"
    raw = EXAMPLE.read_bytes()
    assert main(["lorentz-motion", str(EXAMPLE), "--output", str(dest)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report == json.loads(dest.read_bytes())
    assert report["report_version"] == 1
    assert report["kind"] == "lorentz_motion"
    assert report["input_sha256"] == hashlib.sha256(raw).hexdigest()
    assert report["constants_SI"] == {"mu_0_T_m_per_A": mu_0, "epsilon_0_F_per_m": epsilon_0, "c_m_per_s": c}
    assert report["status"] == "ok"

    rows = {r["id"]: r for r in report["trajectories"]}
    # E = (0, 2, 0), B = (0, 0, 0.5), q/m = 1 -> omega_c = 0.5 rad/s, T = 4*pi s, v_drift = E/B = 4 m/s
    T = 4.0 * math.pi
    omega = 0.5
    v_drift = 4.0

    # 1. Velocity selector: exact straight line along +x
    sel = rows["velocity_selected"]
    assert sel["final_position_m"] == pytest.approx([v_drift * T, 0.0, 0.0], rel=1e-10, abs=1e-10)
    assert sel["final_velocity_m_s"] == pytest.approx([v_drift, 0.0, 0.0], rel=1e-10, abs=1e-10)
    assert sel["energy_balance"]["normalized_residual"] < 1e-12

    # 2. Cycloid from rest: x(t) = (E/B)(t - sin(wt)/w), y(t) = (E/(B*w))(1 - cos(wt))
    cyc = rows["cycloid_from_rest"]
    t = np.asarray(cyc["time_s"])
    pos = np.asarray(cyc["position_m"])
    expected_x = v_drift * (t - np.sin(omega * t) / omega)
    expected_y = (v_drift / omega) * (1.0 - np.cos(omega * t))
    assert np.allclose(pos[:, 0], expected_x, rtol=1e-8, atol=1e-8)
    assert np.allclose(pos[:, 1], expected_y, rtol=1e-8, atol=1e-8)
    assert np.allclose(pos[:, 2], 0.0, atol=1e-12)
    assert cyc["energy_balance"]["normalized_residual"] < 1e-10

    # 3. Helical drift: same cycloid in xy plus uniform z(t) = 1.0 * t
    hel = rows["helical_drift"]
    hpos = np.asarray(hel["position_m"])
    assert np.allclose(hpos[:, 0], expected_x, rtol=1e-8, atol=1e-8)
    assert np.allclose(hpos[:, 1], expected_y, rtol=1e-8, atol=1e-8)
    assert np.allclose(hpos[:, 2], t, rtol=1e-10, atol=1e-10)
    assert hel["energy_balance"]["normalized_residual"] < 1e-10

    # Fresh-output protection
    original = dest.read_bytes()
    assert main(["lorentz-motion", str(EXAMPLE), "--output", str(dest)]) == 2
    assert dest.read_bytes() == original


def test_pure_uniform_magnetic_helix_exact_solution_and_zero_work():
    B = 0.4
    q = -2e-6
    m = 4e-6
    # signed cyclotron frequency: omega_signed = q * B / m = -0.2 rad/s
    omega = q * B / m
    v_perp = 3.0
    v_par = -1.5
    duration = 2.0 * math.pi / abs(omega)
    times = np.linspace(0.0, duration, 161)

    traj = integrate_lorentz(
        [UniformMagneticField((0.0, 0.0, B))],
        Particle(mass_kg=m, charge_C=q, position_m=(0.0, 0.0, 0.0), velocity_m_s=(v_perp, 0.0, v_par)),
        times,
        rtol=1e-11,
        position_atol_m=1e-11,
        velocity_atol_m_s=1e-11,
        max_step_s=duration / 200.0,
    )
    # dvx/dt = omega * vy, dvy/dt = -omega * vx with vx(0) = v_perp, vy(0) = 0:
    # vx(t) = v_perp cos(omega t), vy(t) = -v_perp sin(omega t)
    # x(t) = (v_perp / omega) sin(omega t), y(t) = (v_perp / omega) (cos(omega t) - 1)
    x_exp = (v_perp / omega) * np.sin(omega * times)
    y_exp = (v_perp / omega) * (np.cos(omega * times) - 1.0)
    z_exp = v_par * times
    assert np.allclose(traj.position_m[:, 0], x_exp, rtol=1e-9, atol=1e-9)
    assert np.allclose(traj.position_m[:, 1], y_exp, rtol=1e-9, atol=1e-9)
    assert np.allclose(traj.position_m[:, 2], z_exp, rtol=1e-10, atol=1e-10)
    # Pure magnetic field: potential is identically zero and kinetic energy is conserved
    assert np.all(traj.potential_J == 0.0)
    assert traj.energy_balance["normalized_residual"] < 1e-10


def test_nonuniform_straight_wire_conserves_energy_and_canonical_axial_momentum():
    """Independent invariant check: for a wire along +z, A_z(rho) = -(mu0 I / 2pi) ln(rho),
    so both kinetic energy K and canonical axial momentum p_z = m v_z + q A_z(rho) are exact invariants."""
    I = 5000.0
    q = 1e-2
    m = 1e-6
    wire = InfiniteStraightWire(origin_m=(0.0, 0.0, 0.0), axis_direction=(0.0, 0.0, 1.0), current_A=I)
    p = Particle(mass_kg=m, charge_C=q, position_m=(1.0, 0.0, 0.0), velocity_m_s=(0.2, 0.0, 1.5))
    times = np.linspace(0.0, 1.0, 101)
    traj = integrate_lorentz([wire], p, times, rtol=1e-11, position_atol_m=1e-11, velocity_atol_m_s=1e-11, max_step_s=0.005)

    rho = np.hypot(traj.position_m[:, 0], traj.position_m[:, 1])
    # Verify nontrivial radial deflection occurred
    assert np.max(np.abs(rho - rho[0])) > 0.05

    A_z = -(mu_0 * I / (2.0 * math.pi)) * np.log(rho)
    p_z = m * traj.velocity_m_s[:, 2] + q * A_z
    assert np.max(np.abs(p_z - p_z[0])) / abs(p_z[0]) < 1e-9
    assert traj.energy_balance["normalized_residual"] < 1e-9


def test_capabilities_lists_lorentz_motion():
    caps = get_capabilities()
    assert "lorentz_motion" in caps["commands"]
    lm = caps["lorentz_motion"]
    assert lm["model_version"] == 1
    assert lm["kind"] == "lorentz_motion"
    assert lm["example"] == "examples/magnetic/crossed_field_trajectories.json"


def test_per_particle_domain_and_nonrelativistic_errors_produce_partial_status(tmp_path):
    model = {
        "model_version": 1,
        "kind": "lorentz_motion",
        "magnetic_sources": [
            {"id": "wire", "type": "infinite_straight_wire", "origin_m": [0, 0, 0], "axis_direction": [0, 0, 1], "current_A": 10},
        ],
        "electric_sources": [
            {"id": "e_accel", "type": "uniform", "field_N_C": [1e10, 0, 0], "origin_m": [0, 0, 0]},
        ],
        "particles": [
            {"id": "good_neutral", "mass_kg": 1.0, "charge_C": 0.0, "position_m": [1, 0, 0], "velocity_m_s": [0, 1, 0]},
            {"id": "on_wire_axis", "mass_kg": 1.0, "charge_C": 1.0, "position_m": [0, 0, 0], "velocity_m_s": [0, 1, 0]},
            {"id": "exceeds_c", "mass_kg": 1e-6, "charge_C": 1.0, "position_m": [2, 0, 0], "velocity_m_s": [0, 0, 0]},
        ],
        "time": {"duration_s": 0.1, "samples": 11},
    }
    report = run(model)
    assert report["status"] == "partial"
    rows = {r["id"]: r for r in report["trajectories"]}
    assert rows["good_neutral"]["status"] == "ok"
    assert rows["on_wire_axis"]["status"] == "domain_error"
    assert rows["exceeds_c"]["status"] == "nonrelativistic_error"

    src = tmp_path / "partial_lorentz.json"
    src.write_text(json.dumps(model), encoding="utf-8")
    assert main(["lorentz-motion", str(src)]) == 1


@pytest.mark.parametrize("change", [
    lambda m: m.update(model_version=2),
    lambda m: m.update(kind="static_magnetic_field"),
    lambda m: m.update(magnetic_sources=[]),
    lambda m: m["electric_sources"].append({"id": "uniform_B", "type": "uniform", "field_N_C": [0, 1, 0], "origin_m": [0, 0, 0]}),
    lambda m: m["electric_sources"].append({"id": "sheet", "type": "plane", "center_m": [0, 0, 0], "normal": [0, 0, 1], "surface_density_C_m2": 1e-9}),
    lambda m: m["electric_sources"].append({"id": "shell", "type": "shell", "center_m": [0, 0, 0], "radius_m": 1.0, "charge_C": 1e-9}),
    lambda m: m["particles"][0].update(mass_kg=0),
    lambda m: m["particles"][0].update(mass_kg=-1.0),
    lambda m: m["particles"][0].update(velocity_m_s=[c, 0, 0]),
    lambda m: m["particles"][1].update(id="velocity_selected"),
    lambda m: m["time"].update(duration_s=0),
    lambda m: m["time"].update(samples=1),
    lambda m: m["time"].update(samples=True),
    lambda m: m["time"].update(unknown_opt=1.0),
])
def test_schema_refusals(change):
    model = packet()
    change(model)
    with pytest.raises(ValueError):
        run(model)


def test_direct_api_refuses_subluminal_violation():
    with pytest.raises(NonrelativisticLimitError):
        integrate_lorentz(
            [UniformMagneticField((0.0, 0.0, 1.0))],
            Particle(mass_kg=1.0, charge_C=1.0, position_m=(0.0, 0.0, 0.0), velocity_m_s=(c, 0.0, 0.0)),
            np.linspace(0.0, 1.0, 10),
        )


def test_zero_current_wire_matches_zero_uniform_field_beyond_probe_cap():
    """Regression for PR #75 Finding 1: trajectories crossing x=1e5 m are not stopped by probe cap."""
    base = {
        "model_version": 1,
        "kind": "lorentz_motion",
        "electric_sources": [],
        "particles": [
            {
                "id": "free_particle",
                "mass_kg": 1.0,
                "charge_C": 0.0,
                "position_m": [99999.0, 0.0, 0.0],
                "velocity_m_s": [2.0, 0.0, 0.0],
            }
        ],
        "time": {"duration_s": 2.0, "samples": 21},
    }
    wire_model = dict(
        base,
        magnetic_sources=[
            {
                "id": "zero_wire",
                "type": "infinite_straight_wire",
                "origin_m": [0, 0, 0],
                "axis_direction": [0, 0, 1],
                "current_A": 0.0,
            }
        ],
    )
    uniform_model = dict(
        base,
        magnetic_sources=[
            {"id": "zero_uniform", "type": "uniform_magnetic_field", "B_T": [0.0, 0.0, 0.0]}
        ],
    )
    r_wire = run(wire_model)
    r_unif = run(uniform_model)
    assert r_wire["status"] == "ok"
    assert r_unif["status"] == "ok"
    assert r_wire["trajectories"][0]["final_position_m"] == pytest.approx([100003.0, 0.0, 0.0], rel=1e-12, abs=0)
    assert r_wire["trajectories"][0]["position_m"] == r_unif["trajectories"][0]["position_m"]


def test_extreme_q_over_m_underflow_still_integrates_exact_cyclotron_and_rejects_unrepresentable():
    """Regression for PR #75 Finding 2: exact Fraction acceleration avoids q/m underflow collapse."""
    extreme_valid = {
        "model_version": 1,
        "kind": "lorentz_motion",
        "magnetic_sources": [
            {"id": "huge_B", "type": "uniform_magnetic_field", "B_T": [0.0, 0.0, 1e300]}
        ],
        "electric_sources": [],
        "particles": [
            {
                "id": "cyclotron_extreme",
                "mass_kg": 1e150,
                "charge_C": 1e-200,
                "position_m": [0.0, 0.0, 0.0],
                "velocity_m_s": [1e-50, 0.0, 0.0],
            }
        ],
        "time": {"duration_s": 1e50, "samples": 201, "velocity_atol_m_s": 1e-70},
    }
    report = run(extreme_valid)
    assert report["status"] == "ok"
    row = report["trajectories"][0]
    assert row["status"] == "ok"
    # Signed cyclotron omega = (q * B) / m = 1e-50 rad/s, omega * T = 1 rad
    # x(T) = sin(1), y(T) = cos(1) - 1, z(T) = 0
    assert row["final_position_m"] == pytest.approx([math.sin(1.0), math.cos(1.0) - 1.0, 0.0], rel=1e-8, abs=1e-10)
    assert row["energy_balance"]["normalized_residual"] < 1e-9

    # Truly unrepresentable nonzero acceleration (1e-350 m/s^2) must fail, not silently report ok
    unrepresentable = {
        "model_version": 1,
        "kind": "lorentz_motion",
        "magnetic_sources": [
            {"id": "unit_B", "type": "uniform_magnetic_field", "B_T": [0.0, 0.0, 1.0]}
        ],
        "electric_sources": [],
        "particles": [
            {
                "id": "underflow_accel",
                "mass_kg": 1e150,
                "charge_C": 1e-200,
                "position_m": [0.0, 0.0, 0.0],
                "velocity_m_s": [1.0, 0.0, 0.0],
            }
        ],
        "time": {"duration_s": 1.0, "samples": 11},
    }
    r_fail = run(unrepresentable)
    assert r_fail["status"] == "failed"
    assert r_fail["trajectories"][0]["status"] == "numerical_error"

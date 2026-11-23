"""Regression tests for Issue #85 numerical conditioning findings F01–F04."""
from __future__ import annotations

import json
import math

import numpy as np
import pytest
from scipy.constants import G, epsilon_0, mu_0

from emfeeld.dynamics import Particle, integrate, kinetic_energy_array
from emfeeld.fields import InfiniteLine, UniformField
from emfeeld.lorentz_dynamics import integrate_lorentz
from emfeeld.magnetic_probes import (
    UniformMagneticField,
    evaluate as evaluate_magnetic,
)
from emfeeld.observations import evaluate_observations, run_packet
from emfeeld.wire_magnetism import InfiniteStraightWire

K = 1.0 / (4.0 * math.pi * epsilon_0)


# ---------------------------------------------------------------------------
# F01 — Legacy electric dynamics representable acceleration without q/m underflow
# ---------------------------------------------------------------------------

def test_f01_legacy_electric_dynamics_avoids_q_over_m_underflow():
    tr = integrate(
        UniformField("electric", (1e300, 0.0, 0.0)),
        Particle(1e150, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 1e-200),
        [0.0, 1e26],
    )
    # Exact acceleration a = (1e-200 / 1e150) * 1e300 = 1e-50 m/s^2.
    # At t = 1e26 s: x = 0.5 * a * t^2 = 50 m, vx = a * t = 1e-24 m/s.
    assert math.isclose(float(tr.position_m[-1, 0]), 50.0, rel_tol=1e-12, abs_tol=0.0)
    assert math.isclose(float(tr.velocity_m_s[-1, 0]), 1e-24, rel_tol=1e-12, abs_tol=0.0)
    assert float(tr.position_m[-1, 1]) == 0.0
    assert float(tr.position_m[-1, 2]) == 0.0
    assert math.isclose(float(tr.kinetic_J[-1]), 5e101, rel_tol=1e-12, abs_tol=0.0)
    assert math.isclose(float(tr.potential_J[-1]), -5e101, rel_tol=1e-12, abs_tol=0.0)


def test_f01_run_packet_trajectory_sample_recovers_50m_displacement():
    packet = {
        "observation_schema_version": 1,
        "scene": {
            "schema_version": 1,
            "title": "F01 underflowed q/m witness",
            "kind": "electric",
            "sources": [{"type": "uniform", "field_N_C": [1e300, 0.0, 0.0], "origin_m": [0.0, 0.0, 0.0]}],
            "particles": [{
                "mass_kg": 1e150,
                "charge_C": 1e-200,
                "position_m": [0.0, 0.0, 0.0],
                "velocity_m_s": [0.0, 0.0, 0.0],
            }],
            "duration_s": 1e26,
            "samples": 2,
            "bounds_m": [-100.0, 100.0, -100.0, 100.0, -100.0, 100.0],
        },
        "observations": [{
            "id": "final_pos",
            "type": "trajectory_sample",
            "particle_index": 0,
            "quantity": "position",
            "sample_index": 1,
        }],
    }
    report = run_packet(packet)
    assert report["status"] == "ok"
    row = report["results"][0]
    assert row["status"] == "ok"
    assert math.isclose(row["value"][0], 50.0, rel_tol=1e-12, abs_tol=0.0)


def test_f01_unrepresentable_electric_acceleration_raises_floating_point_error():
    # (1e-200 / 1e200) * 1.0 = 1e-400 -> genuinely unrepresentable nonzero acceleration.
    with pytest.raises(FloatingPointError, match="lost precision"):
        integrate(
            UniformField("electric", (1.0, 0.0, 0.0)),
            Particle(1e200, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 1e-200),
            [0.0, 1.0],
        )


# ---------------------------------------------------------------------------
# F02 — Opposing straight-wire and multi-source magnetic cancellation
# ---------------------------------------------------------------------------

def test_f02_opposing_straight_wires_recover_nonzero_residual_and_force():
    p = {
        "model_version": 2,
        "kind": "static_magnetic_field",
        "sources": [
            {
                "id": "a",
                "type": "infinite_straight_wire",
                "origin_m": [0.0, 0.0, 0.0],
                "axis_direction": [0.0, 0.0, 1.0],
                "current_A": 10.0,
            },
            {
                "id": "b",
                "type": "infinite_straight_wire",
                "origin_m": [0.0, 0.0, 0.0],
                "axis_direction": [0.0, 0.0, 1.0],
                "current_A": -9.999999999999998,
            },
        ],
        "probes": [{"id": "p", "position_m": [1.0, 0.0, 0.0]}],
        "force_observations": [{
            "id": "f",
            "probe_id": "p",
            "charge_C": 1e22,
            "velocity_m_s": [0.0, 0.0, 1.0],
        }],
    }
    r = evaluate_magnetic(json.dumps(p).encode("utf-8"))
    assert r["status"] == "ok"
    total_b = r["probes"][0]["total_B_T"]
    expected_by = mu_0 * (10.0 - 9.999999999999998) / (2.0 * math.pi * 1.0)
    assert total_b[0] == 0.0
    assert total_b[2] == 0.0
    assert math.isclose(total_b[1], expected_by, rel_tol=1e-12, abs_tol=0.0)

    # Individual contribution rows are still preserved.
    assert len(r["probes"][0]["contributions"]) == 2
    assert r["probes"][0]["contributions"][0]["status"] == "ok"
    assert r["probes"][0]["contributions"][1]["status"] == "ok"

    # Downstream magnetic force q (v x B) = 1e22 * (0,0,1) x (0, By, 0) = (-1e22 * By, 0, 0).
    force_row = r["force_observations"][0]
    assert force_row["status"] == "ok"
    assert math.isclose(force_row["force_N"][0], -1e22 * expected_by, rel_tol=1e-12, abs_tol=0.0)
    assert force_row["force_N"][1] == 0.0
    assert force_row["force_N"][2] == 0.0


def test_f02_exact_equal_and_opposite_coincident_wires_cancel_to_exact_zero():
    # Two wires on the same geometric line (different origins along z, opposite axis & same current).
    p = {
        "model_version": 1,
        "kind": "static_magnetic_field",
        "sources": [
            {
                "id": "a",
                "type": "infinite_straight_wire",
                "origin_m": [0.0, 0.0, 0.0],
                "axis_direction": [0.0, 0.0, 1.0],
                "current_A": 10.0,
            },
            {
                "id": "b",
                "type": "infinite_straight_wire",
                "origin_m": [0.0, 0.0, 5.0],
                "axis_direction": [0.0, 0.0, -1.0],
                "current_A": 10.0,
            },
        ],
        "probes": [{"id": "p", "position_m": [1.0, 0.0, 0.0]}],
    }
    r = evaluate_magnetic(json.dumps(p).encode("utf-8"))
    assert r["status"] == "ok"
    assert r["probes"][0]["total_B_T"] == [0.0, 0.0, 0.0]


def test_f02_lorentz_dynamics_uses_wire_cancellation_refinement():
    w1 = InfiniteStraightWire((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 10.0)
    w2 = InfiniteStraightWire((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), -9.999999999999998)
    expected_by = mu_0 * (10.0 - 9.999999999999998) / (2.0 * math.pi * 1.0)
    # Particle moving along +z with huge charge so Lorentz acceleration along -x is O(1 m/s^2).
    tr = integrate_lorentz(
        [w1, w2],
        Particle(1.0, (1.0, 0.0, 0.0), (0.0, 0.0, 1.0), 1e20),
        [0.0, 0.01],
    )
    # Initial acceleration ax = -q * vz * By / m; over dt = 0.01 s, vx ~ ax * dt < 0.
    assert tr.velocity_m_s[-1, 0] < 0.0
    assert math.isclose(float(tr.velocity_m_s[-1, 0]), -1e20 * expected_by * 0.01, rel_tol=1e-2, abs_tol=0.0)


# ---------------------------------------------------------------------------
# F03 — InfiniteLine exponent-scaled field and overflow-free log-ratio potential
# ---------------------------------------------------------------------------

def test_f03_infinite_line_field_avoids_numerator_underflow():
    row = evaluate_observations(
        InfiniteLine("electric", 1e-300),
        [{"id": "E", "type": "field", "position_m": [1e-100, 0.0, 0.0]}],
    )[0]
    assert row["status"] == "ok"
    expected_ex = 2.0 * K * 1e-300 / 1e-100
    assert math.isclose(row["value"][0], expected_ex, rel_tol=1e-13, abs_tol=0.0)
    assert row["value"][1] == 0.0
    assert row["value"][2] == 0.0


def test_f03_infinite_line_potential_avoids_ratio_overflow_and_preserves_near_unity():
    line = InfiniteLine("electric", 1e-300, reference_radius=1e-300)
    row = evaluate_observations(
        line,
        [{"id": "V", "type": "potential", "position_m": [1e100, 0.0, 0.0]}],
    )[0]
    assert row["status"] == "ok"
    # ln(1e100 / 1e-300) = 400 * ln(10).
    expected_v = -2.0 * K * 1e-300 * (400.0 * math.log(10.0))
    assert math.isclose(row["value"], expected_v, rel_tol=1e-13, abs_tol=0.0)

    # Near-unity check: exact binary64 rho = 1 + 2^-40, reference_radius = 1.0.
    eps = 2.0 ** -40
    line_unit = InfiniteLine("electric", 1e-9, reference_radius=1.0)
    near_v = float(line_unit.potential([1.0 + eps, 0.0, 0.0]))
    expected_near = -2.0 * K * 1e-9 * math.log1p(eps)
    assert math.isclose(near_v, expected_near, rel_tol=1e-13, abs_tol=0.0)

    # Exact reference radius gives exact zero potential.
    assert float(line_unit.potential([1.0, 0.0, 0.0])) == 0.0


def test_f03_infinite_line_unrepresentable_underflow_raises_numerical_error():
    # strength = 1e-300, rho = 1e100 -> 2*K*1e-300 / 1e100 ~ 1.8e-390 -> underflows to 0.
    row = evaluate_observations(
        InfiniteLine("electric", 1e-300),
        [{"id": "E", "type": "field", "position_m": [1e100, 0.0, 0.0]}],
    )[0]
    assert row["status"] == "numerical_error"


# ---------------------------------------------------------------------------
# F04 — Kinetic-energy exact accumulation without premature 0.5*m underflow
# ---------------------------------------------------------------------------

def test_f04_lorentz_and_legacy_dynamics_compute_representable_subnormal_kinetic_energy():
    m = math.ulp(0.0)
    expected_k = 2.0 * m  # 0.5 * m * 2^2 = 2 * m = 1e-323 J

    tr_lorentz = integrate_lorentz(
        [UniformMagneticField((0.0, 0.0, 0.0))],
        Particle(m, (0.0, 0.0, 0.0), (2.0, 0.0, 0.0), 1.0),
        [0.0, 1.0],
    )
    assert math.isclose(float(tr_lorentz.position_m[-1, 0]), 2.0, rel_tol=1e-14, abs_tol=0.0)
    assert tr_lorentz.kinetic_J.tolist() == [expected_k, expected_k]

    tr_legacy = integrate(
        UniformField("electric", (0.0, 0.0, 0.0)),
        Particle(m, (0.0, 0.0, 0.0), (2.0, 0.0, 0.0), 0.0),
        [0.0, 1.0],
    )
    assert math.isclose(float(tr_legacy.position_m[-1, 0]), 2.0, rel_tol=1e-14, abs_tol=0.0)
    assert tr_legacy.kinetic_J.tolist() == [expected_k, expected_k]


def test_f04_unrepresentable_nonzero_kinetic_energy_raises():
    m = math.ulp(0.0)
    # 0.5 * ulp(0.0) * 0.5^2 = 0.125 * ulp(0.0) -> genuinely underflows to 0.0.
    with pytest.raises(FloatingPointError, match="underflowed to zero"):
        kinetic_energy_array(m, np.array([[0.5, 0.0, 0.0]]))
    # Truly zero velocity still returns 0.0 cleanly.
    assert kinetic_energy_array(m, np.array([[0.0, 0.0, 0.0]])).tolist() == [0.0]


# ---------------------------------------------------------------------------
# PR #87 Round 2 regressions (F03 P2-1, P2-2 + F02 segment/mixed cancellation)
# ---------------------------------------------------------------------------

def test_r2_p2_1_line_potential_one_ulp_and_power_of_two_boundaries():
    from decimal import Decimal, localcontext
    from fractions import Fraction

    # Witness 1: adjacent float above r0 = 1.9 (not a power of two).
    r0 = 1.9
    rho_up = math.nextafter(r0, math.inf)
    got_up = float(InfiniteLine("electric", 1e-9, reference_radius=r0).potential([rho_up, 0.0, 0.0]))
    with localcontext() as ctx:
        ctx.prec = 80
        ratio_f = Fraction(rho_up) / Fraction(r0)
        ln_exact = (Decimal(ratio_f.numerator) / Decimal(ratio_f.denominator)).ln()
        expected_up = float(Decimal(-2) * Decimal.from_float(K) * Decimal.from_float(1e-9) * ln_exact)
    assert math.isclose(got_up, expected_up, rel_tol=1e-14, abs_tol=0.0)

    # Witness 2: adjacent float below power-of-two boundary r0 = 1.0.
    r0_pow2 = 1.0
    rho_down = math.nextafter(r0_pow2, 0.0)
    got_down = float(InfiniteLine("electric", 1e-9, reference_radius=r0_pow2).potential([rho_down, 0.0, 0.0]))
    with localcontext() as ctx:
        ctx.prec = 80
        ratio_f2 = Fraction(rho_down) / Fraction(r0_pow2)
        ln_exact2 = (Decimal(ratio_f2.numerator) / Decimal(ratio_f2.denominator)).ln()
        expected_down = float(Decimal(-2) * Decimal.from_float(K) * Decimal.from_float(1e-9) * ln_exact2)
    assert math.isclose(got_down, expected_down, rel_tol=1e-14, abs_tol=0.0)


def test_r2_p2_2_line_field_tilted_axis_extreme_scale_preserves_representable_x():
    line = InfiniteLine("electric", 1e-100, direction=(1e-250, 0.0, 1.0))
    got = line.field([0.0, 1e-100, 1e-100])
    expected_ex = -2.0 * K * 1e-250
    expected_ey = 2.0 * K
    assert math.isclose(float(got[0]), expected_ex, rel_tol=1e-13, abs_tol=0.0)
    assert math.isclose(float(got[1]), expected_ey, rel_tol=1e-13, abs_tol=0.0)
    assert float(got[2]) == 0.0


def test_r2_f02_finite_segment_symmetry_and_mixed_wire_uniform_cancellation():
    # (a) Symmetric pair of finite segments cancels x-component to exact zero while retaining z.
    seg_model = {
        "model_version": 1,
        "kind": "static_magnetic_field",
        "sources": [
            {
                "id": "s_right",
                "type": "finite_straight_wire_segment",
                "start_m": [1.0, -1.0, 0.0],
                "end_m": [1.0, 1.0, 0.0],
                "current_A": 5.0,
            },
            {
                "id": "s_left",
                "type": "finite_straight_wire_segment",
                "start_m": [-1.0, 1.0, 0.0],
                "end_m": [-1.0, -1.0, 0.0],
                "current_A": 5.0,
            },
        ],
        "probes": [{"id": "axis", "position_m": [0.0, 0.0, 1.0]}],
    }
    seg_rep = evaluate_magnetic(json.dumps(seg_model).encode("utf-8"))
    assert seg_rep["status"] == "ok"
    b_seg = seg_rep["probes"][0]["total_B_T"]
    assert b_seg[0] == 0.0
    assert b_seg[1] == 0.0
    assert b_seg[2] > 0.0

    # (b) Mixed-type cancellation: infinite wire + nearly cancelling uniform magnetic field.
    b_wire = mu_0 * 10.0 / (2.0 * math.pi * 1.0)
    b_unif = -math.nextafter(b_wire, math.inf)
    mixed_model = {
        "model_version": 1,
        "kind": "static_magnetic_field",
        "sources": [
            {
                "id": "w",
                "type": "infinite_straight_wire",
                "origin_m": [0.0, 0.0, 0.0],
                "axis_direction": [0.0, 0.0, 1.0],
                "current_A": 10.0,
            },
            {
                "id": "u",
                "type": "uniform_magnetic_field",
                "B_T": [0.0, b_unif, 0.0],
            },
        ],
        "probes": [{"id": "p", "position_m": [1.0, 0.0, 0.0]}],
    }
    mixed_rep = evaluate_magnetic(json.dumps(mixed_model).encode("utf-8"))
    assert mixed_rep["status"] == "ok"
    total_by = mixed_rep["probes"][0]["total_B_T"][1]
    # Wire field at 128-digit precision minus nextafter(b_wire, +inf) is strictly negative and ~ -1 ULP.
    assert total_by < 0.0
    assert abs(total_by) <= 2.0 * math.ulp(b_wire)


# ---------------------------------------------------------------------------
# PR #87 Round 3 regressions (pre-geometry exact fallback & V3 strict errstate)
# ---------------------------------------------------------------------------

def test_r3_p2_1_micro_radius_off_axis_and_v3_strict_errstate_line_field():
    from emfeeld.fields import DomainError

    # Witness A: direct API off-axis probe where float np.cross underflows to 0.
    line_a = InfiniteLine("electric", 1e-300, direction=(1e-250, 0.0, 1.0))
    got_a = line_a.field([0.0, 0.0, 1e-100])
    # Exact: 2*K*1e-300 * (-1e-350, 0, 1e-600) / 1e-700 = (-2*K*1e50, 0, 2*K*1e-200).
    assert math.isclose(float(got_a[0]), -2.0 * K * 1e50, rel_tol=1e-13, abs_tol=0.0)
    assert float(got_a[1]) == 0.0
    assert math.isclose(float(got_a[2]), 2.0 * K * 1e-200, rel_tol=1e-13, abs_tol=0.0)

    # Exact-path singularity guard still rejects points genuinely on the axis.
    with pytest.raises(DomainError, match="singular on its axis"):
        line_a.field([0.0, 0.0, 0.0])

    # Witness B: works under strict np.errstate(all="raise") AND in full V3 electromagnetic composition.
    line_b = InfiniteLine("electric", 1e-300, direction=(1e-150, 0.0, 1.0))
    probe_b = [0.0, 1e-200, 1e-200]
    with np.errstate(all="raise"):
        got_b = line_b.field(probe_b)
    expected_bx = -2.0 * K * 1e-250
    expected_by = 2.0 * K * 1e-100
    assert math.isclose(float(got_b[0]), expected_bx, rel_tol=1e-13, abs_tol=0.0)
    assert math.isclose(float(got_b[1]), expected_by, rel_tol=1e-13, abs_tol=0.0)
    assert float(got_b[2]) == 0.0

    v3_packet = {
        "model_version": 3,
        "kind": "static_electromagnetic_field",
        "sources": [
            {"id": "b0", "type": "uniform_magnetic_field", "B_T": [0.0, 0.0, 0.0]},
        ],
        "electric_sources": [
            {
                "id": "line0",
                "type": "line",
                "charge_per_m_C_m": 1e-300,
                "reference_radius_m": 1.0,
                "center_m": [0.0, 0.0, 0.0],
                "direction": [1e-150, 0.0, 1.0],
            },
        ],
        "probes": [{"id": "p", "position_m": probe_b}],
        "force_observations": [
            {"id": "f0", "probe_id": "p", "charge_C": 1.0, "velocity_m_s": [0.0, 0.0, 0.0]},
        ],
    }
    v3_rep = evaluate_magnetic(json.dumps(v3_packet).encode("utf-8"))
    assert v3_rep["status"] == "ok"
    e_probe = v3_rep["electric_probes"][0]
    assert e_probe["status"] == "ok"
    assert math.isclose(e_probe["total_E_N_C"][0], expected_bx, rel_tol=1e-13, abs_tol=0.0)
    assert math.isclose(e_probe["total_E_N_C"][1], expected_by, rel_tol=1e-13, abs_tol=0.0)
    assert e_probe["total_E_N_C"][2] == 0.0


# ---------------------------------------------------------------------------
# PR #87 Round 4 regression (representable subnormal line field/potential under all="raise")
# ---------------------------------------------------------------------------

def test_r4_p2_1_subnormal_line_field_and_potential_under_strict_errstate_and_v3():
    line = InfiniteLine("electric", 1e-320, reference_radius=1.0)
    expected_e1 = 2.0 * K * 1e-320  # ~1.79749035e-310 (representable IEEE-754 subnormal)
    expected_e2 = K * 1e-320        # ~8.98745175e-311 (representable IEEE-754 subnormal)
    expected_v2 = -2.0 * K * 1e-320 * math.log(2.0)

    # Direct single-point and vectorized calls under np.errstate(all="raise").
    with np.errstate(all="raise"):
        e_single = line.field([1.0, 0.0, 0.0])
        e_vec = line.field([[1.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
        v_single = line.potential([2.0, 0.0, 0.0])
        v_vec = line.potential([[2.0, 0.0, 0.0], [4.0, 0.0, 0.0]])

    assert math.isclose(float(e_single[0]), expected_e1, rel_tol=1e-10, abs_tol=0.0)
    assert float(e_single[1]) == 0.0 and float(e_single[2]) == 0.0
    assert math.isclose(float(e_vec[0, 0]), expected_e1, rel_tol=1e-10, abs_tol=0.0)
    assert math.isclose(float(e_vec[1, 0]), expected_e2, rel_tol=1e-10, abs_tol=0.0)
    assert math.isclose(float(v_single), expected_v2, rel_tol=1e-10, abs_tol=0.0)
    assert math.isclose(float(v_vec[0]), expected_v2, rel_tol=1e-10, abs_tol=0.0)
    assert math.isclose(float(v_vec[1]), 2.0 * expected_v2, rel_tol=1e-10, abs_tol=0.0)

    # True underflow-to-zero and overflow are still explicitly refused under all="raise".
    with np.errstate(all="raise"):
        with pytest.raises(FloatingPointError, match="underflowed to zero"):
            line.field([1e20, 0.0, 0.0])
        with pytest.raises(FloatingPointError):
            InfiniteLine("electric", 1e305, reference_radius=1.0).field([1.0, 0.0, 0.0])

    # Full V3 static_electromagnetic_field composition (which runs inside np.errstate(all="raise")).
    v3_packet = {
        "model_version": 3,
        "kind": "static_electromagnetic_field",
        "sources": [
            {"id": "b0", "type": "uniform_magnetic_field", "B_T": [0.0, 0.0, 0.0]},
        ],
        "electric_sources": [
            {
                "id": "line0",
                "type": "line",
                "charge_per_m_C_m": 1e-320,
                "reference_radius_m": 1.0,
                "center_m": [0.0, 0.0, 0.0],
                "direction": [0.0, 0.0, 1.0],
            },
        ],
        "probes": [{"id": "p", "position_m": [1.0, 0.0, 0.0]}],
        "force_observations": [
            {"id": "f0", "probe_id": "p", "charge_C": 1e100, "velocity_m_s": [0.0, 0.0, 0.0]},
        ],
    }
    v3_rep = evaluate_magnetic(json.dumps(v3_packet).encode("utf-8"))
    assert v3_rep["status"] == "ok"
    e_probe = v3_rep["electric_probes"][0]
    assert e_probe["status"] == "ok"
    assert math.isclose(e_probe["total_E_N_C"][0], expected_e1, rel_tol=1e-10, abs_tol=0.0)
    assert e_probe["total_E_N_C"][1] == 0.0 and e_probe["total_E_N_C"][2] == 0.0
    f_obs = v3_rep["force_observations"][0]
    assert f_obs["status"] == "ok"
    assert math.isclose(f_obs["force_N"][0], 1e100 * expected_e1, rel_tol=1e-10, abs_tol=0.0)
    assert f_obs["force_N"][1] == 0.0 and f_obs["force_N"][2] == 0.0

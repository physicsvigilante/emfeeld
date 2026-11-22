import json
import math
from pathlib import Path

import numpy as np
import pytest
from scipy.constants import mu_0

from emfeeld.capabilities import get_capabilities
from emfeeld.cli import main
from emfeeld.lorentz_dynamics import evaluate as evaluate_lorentz
from emfeeld.lorentz_presentation import prepare_from_report
from emfeeld.magnetic_probes import evaluate as evaluate_magnetic
from emfeeld.wire_magnetism import InfiniteStraightWire, WireAxisError
from emfeeld.wire_segment import FiniteStraightWireSegment


SQUARE_EXAMPLE = Path(__file__).resolve().parents[1] / "examples/magnetic/square_loop_field.json"


def _trig_biot_savart(a, b, current, p):
    """Independent textbook trigonometric Biot-Savart formula for a finite straight segment."""
    a, b, p = np.asarray(a, float), np.asarray(b, float), np.asarray(p, float)
    L = b - a
    u = L / np.linalg.norm(L)
    r1 = p - a
    r2 = p - b
    cross = np.cross(u, r1)
    d_perp = np.linalg.norm(cross)
    e_phi = cross / d_perp
    # cos(alpha1) = u . r1 / |r1|, cos(alpha2) = u . r2 / |r2|
    c1 = np.dot(u, r1) / np.linalg.norm(r1)
    c2 = np.dot(u, r2) / np.linalg.norm(r2)
    return (mu_0 * current / (4.0 * math.pi * d_perp)) * (c1 - c2) * e_phi


def test_square_loop_example_cli_matches_exact_analytic_center_and_axis(tmp_path, capsys):
    dest = tmp_path / "square_loop_report.json"
    assert main(["magnetic-field", str(SQUARE_EXAMPLE), "--output", str(dest)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report == json.loads(dest.read_bytes())
    assert report["status"] == "ok"

    rows = {r["probe_id"]: r for r in report["probes"]}
    # Square loop of half-side a = 1 m, I = 5 A:
    # B_z(z) = 2 * mu_0 * I * a^2 / (pi * (a^2 + z^2) * sqrt(2*a^2 + z^2))
    a, I = 1.0, 5.0
    b_center = math.sqrt(2.0) * mu_0 * I / (math.pi * a)
    assert rows["center"]["total_B_T"] == pytest.approx([0.0, 0.0, b_center], rel=2e-15, abs=1e-22)

    z = 1.0
    b_z1 = 2.0 * mu_0 * I * a * a / (math.pi * (a * a + z * z) * math.sqrt(2.0 * a * a + z * z))
    assert rows["axis_z1"]["total_B_T"] == pytest.approx([0.0, 0.0, b_z1], rel=2e-15, abs=1e-22)

    # Off-axis point agrees with independent sum of 4 trigonometric expressions
    p_off = [0.5, 0.25, 0.5]
    edges = [([-1, -1, 0], [1, -1, 0]), ([1, -1, 0], [1, 1, 0]), ([1, 1, 0], [-1, 1, 0]), ([-1, 1, 0], [-1, -1, 0])]
    expected_off = sum(_trig_biot_savart(s, e, I, p_off) for s, e in edges)
    assert rows["off_axis"]["total_B_T"] == pytest.approx(expected_off.tolist(), rel=2e-15, abs=0)


def test_oblique_segment_additivity_and_reversal_symmetry():
    a = (-1.2, 0.4, -0.7)
    b = (2.3, -1.1, 1.8)
    m = tuple(0.35 * ai + 0.65 * bi for ai, bi in zip(a, b))
    p = (0.5, 1.7, -0.3)
    I = 3.7

    whole = FiniteStraightWireSegment(a, b, I)
    part1 = FiniteStraightWireSegment(a, m, I)
    part2 = FiniteStraightWireSegment(m, b, I)
    reversed_geom = FiniteStraightWireSegment(b, a, I)
    reversed_curr = FiniteStraightWireSegment(a, b, -I)

    b_whole = whole.field_at(p)
    b_expected = _trig_biot_savart(a, b, I, p)
    assert b_whole == pytest.approx(b_expected, rel=2e-15, abs=0)
    assert (part1.field_at(p) + part2.field_at(p)) == pytest.approx(b_whole, rel=2e-15, abs=0)
    assert reversed_geom.field_at(p) == pytest.approx(-b_whole, rel=2e-15, abs=0)
    assert reversed_curr.field_at(p) == pytest.approx(-b_whole, rel=2e-15, abs=0)


def test_long_segment_converges_to_infinite_wire():
    I = 4.2
    seg = FiniteStraightWireSegment((0, 0, -2e4), (0, 0, 2e4), I)
    inf_wire = InfiniteStraightWire((0, 0, 0), (0, 0, 1), I)
    p = (1.5, -0.5, 0.25)
    assert seg.field_at(p) == pytest.approx(inf_wire.field_at(p), rel=1e-8, abs=0)


def test_collinear_extension_exact_zero_and_near_collinear_cancellation_free():
    seg = FiniteStraightWireSegment((0, 0, -1), (0, 0, 1), 5.0)
    # Strictly on collinear extension outside segment: exact zero (NOT singular!)
    assert seg.field_at((0, 0, 5.0)).tolist() == [0.0, 0.0, 0.0]
    assert seg.field_at((0, 0, -5.0)).tolist() == [0.0, 0.0, 0.0]

    # Very small transverse offset d_perp = 1e-11 on collinear extension at z = 5:
    # Analytic: B_y = (mu_0 I / (4 pi d)) * ( (z+1)/sqrt((z+1)^2+d^2) - (z-1)/sqrt((z-1)^2+d^2) )
    # Leading Taylor expansion: B_y = (mu_0 I / (4 pi)) * d / 2 * (1/(z-1)^2 - 1/(z+1)^2)
    d = 1e-11
    z = 5.0
    # Using exact small-d Taylor expansion accurate to O(d^2 / 16) ~ 1e-23:
    b_y_exact = (mu_0 * 5.0 / (4.0 * math.pi)) * (d / 2.0) * (1.0 / (z - 1.0) ** 2 - 1.0 / (z + 1.0) ** 2)
    b_num = seg.field_at((d, 0.0, z))
    assert b_num[0] == 0.0 and b_num[2] == 0.0
    assert b_num[1] == pytest.approx(b_y_exact, rel=1e-14, abs=0)


def test_on_segment_and_endpoint_singularities_vs_zero_current():
    seg = FiniteStraightWireSegment((0, 0, -1), (0, 0, 1), 5.0)
    for bad_pt in [(0, 0, 0), (0, 0, -1), (0, 0, 1), (1e-15, 0, 0.3)]:
        with pytest.raises(WireAxisError):
            seg.field_at(bad_pt)

    zero_seg = FiniteStraightWireSegment((0, 0, -1), (0, 0, 1), 0.0)
    assert zero_seg.field_at((0, 0, 0)).tolist() == [0.0, 0.0, 0.0]
    assert zero_seg.field_at((0, 0, 1)).tolist() == [0.0, 0.0, 0.0]


def test_composability_in_v4_exact_displacement_and_lorentz_motion():
    # 1. V4 wire-force observation using finite_straight_wire_segment at large origin (100, 0, 0), offset 4e-12
    v4_model = {
        "model_version": 4,
        "kind": "static_magnetic_field",
        "sources": [
            {"id": "target_x", "type": "infinite_straight_wire", "origin_m": [100, 0, 0], "axis_direction": [1, 0, 0], "current_A": 1},
            {"id": "seg_z", "type": "finite_straight_wire_segment", "start_m": [100, 0, -1], "end_m": [100, 0, 1], "current_A": 5},
        ],
        "wire_force_observations": [
            {"id": "near_cross", "wire_id": "target_x", "axis_distance_m": 4e-12},
        ],
    }
    v4_rep = evaluate_magnetic(json.dumps(v4_model).encode())
    assert v4_rep["status"] == "ok"
    row = v4_rep["wire_force_observations"][0]
    # Segment z in [-1, 1] at d = 4e-12 has sin(theta) = 1 / sqrt(1 + 16e-24) = 1 to float64 precision!
    expected_fz = mu_0 * 5.0 / (2.0 * math.pi * 4e-12)
    assert row["force_per_length_N_per_m"] == pytest.approx([0.0, 0.0, expected_fz], rel=2e-15, abs=0)

    # 2. Lorentz trajectory through a 4-segment square loop: zero magnetic work + presentation cues
    sq = json.loads(SQUARE_EXAMPLE.read_bytes())
    lorentz_model = {
        "model_version": 1,
        "kind": "lorentz_motion",
        "magnetic_sources": sq["sources"],
        "electric_sources": [],
        "particles": [
            {"id": "ion", "mass_kg": 1e-10, "charge_C": 1e-3, "position_m": [0.2, 0.0, -0.5], "velocity_m_s": [0.1, 0.2, 1.0]},
        ],
        "time": {"duration_s": 1.0, "samples": 51},
    }
    l_rep = evaluate_lorentz(json.dumps(lorentz_model).encode())
    assert l_rep["status"] == "ok"
    tr = l_rep["trajectories"][0]
    assert tr["status"] == "ok"
    assert tr["energy_balance"]["normalized_residual"] < 1e-9
    # Verify nontrivial magnetic deflection occurred
    assert abs(tr["final_velocity_m_s"][0] - 0.1) > 1e-3 or abs(tr["final_velocity_m_s"][1] - 0.2) > 1e-3

    # Presentation extracts all 4 finite_straight_wire_segment schematic cues
    pres = prepare_from_report(l_rep, source_model=lorentz_model)
    assert len(pres.sources) == 4
    assert all(s.kind == "finite_straight_wire_segment" and s.end_m is not None for s in pres.sources)


def test_lorentz_unbounded_beyond_probe_cap_with_segment():
    model = {
        "model_version": 1,
        "kind": "lorentz_motion",
        "magnetic_sources": [
            {"id": "seg", "type": "finite_straight_wire_segment", "start_m": [0, 0, -1], "end_m": [0, 0, 1], "current_A": 0.0}
        ],
        "electric_sources": [],
        "particles": [
            {"id": "free", "mass_kg": 1.0, "charge_C": 0.0, "position_m": [99999.0, 0.0, 0.0], "velocity_m_s": [2.0, 0.0, 0.0]}
        ],
        "time": {"duration_s": 2.0, "samples": 11},
    }
    rep = evaluate_lorentz(json.dumps(model).encode())
    assert rep["status"] == "ok"
    assert rep["trajectories"][0]["final_position_m"] == pytest.approx([100003.0, 0.0, 0.0], rel=1e-12, abs=0)


@pytest.mark.parametrize(
    "start, end, current",
    [
        ([0, 0, 0], [0, 0, 0], 5.0),
        ([1e5, 0, 0], [1e5, 0, 1e-10], 5.0),
        ([2e5, 0, 0], [0, 0, 1], 5.0),
        ([0, 0, 0], [0, 0, 1], 1e-7),
        ([0, 0, 0], [0, 0, 1], 2e4),
        ([0, 0, 0], [0, 0, 1], True),
    ],
)
def test_segment_validation_refusals(start, end, current):
    with pytest.raises(ValueError):
        FiniteStraightWireSegment(start, end, current)


def test_capabilities_lists_finite_straight_wire_segment():
    caps = get_capabilities()
    assert "finite_straight_wire_segment" in caps["static_magnetic_field"]["sources"]
    assert "finite_straight_wire_segment" in caps["lorentz_motion"]["magnetic_sources"]


def test_presentation_bounds_frame_distant_finite_segment_with_stationary_particle():
    """Regression for PR #77 P2: finite wire segment endpoints are included in 3D scene bounds."""
    model = {
        "model_version": 1,
        "kind": "lorentz_motion",
        "magnetic_sources": [
            {
                "id": "far_seg",
                "type": "finite_straight_wire_segment",
                "start_m": [50.0, 0.0, 0.0],
                "end_m": [50.0, 1.0, 0.0],
                "current_A": 5.0,
            }
        ],
        "electric_sources": [],
        "particles": [
            {
                "id": "still",
                "mass_kg": 1.0,
                "charge_C": 0.0,
                "position_m": [0.0, 0.0, 0.0],
                "velocity_m_s": [0.0, 0.0, 0.0],
            }
        ],
        "time": {"duration_s": 1.0, "samples": 2},
    }
    rep = evaluate_lorentz(json.dumps(model).encode())
    pres = prepare_from_report(rep, source_model=model)
    xmin, xmax, ymin, ymax, zmin, zmax = pres.bounds_m
    assert xmin < 0.0 and xmax > 50.0
    assert ymin < 0.0 and ymax > 1.0
    assert zmin < 0.0 and zmax > 0.0
    # Marker stays visibly scaled to the framed scene span (~2.2% of span)
    span = max(xmax - xmin, ymax - ymin, zmax - zmin)
    assert pres.trajectories[0].marker_radius_m == pytest.approx(0.022 * span, rel=1e-12)

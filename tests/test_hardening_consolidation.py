"""Regressions for PR #82 project hardening and consolidation findings."""
from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pytest

from emfeeld.capabilities import get_capabilities
from emfeeld.circular_loop_source import CircularCurrentLoop
from emfeeld.dipole_lesson import parse_lesson as parse_dipole_lesson
from emfeeld.grounded_plane import evaluate as evaluate_plane
from emfeeld.lorentz_dynamics import _total_magnetic_field, evaluate as evaluate_lorentz, integrate_lorentz
from emfeeld.magnetic_probes import UniformMagneticField, evaluate as evaluate_magnetic
from emfeeld.model_revisions import decode as decode_revision
from emfeeld.observations import load_packet
from emfeeld.scene import scene_from_json
from emfeeld.dynamics import Particle


def test_grounded_plane_parallel_translation_membership_and_near_charge_guard():
    # Off-surface point halfway between x=0 plane and free charge must be refused even when
    # translated parallel to the plane by y = 100000 m.
    base = {
        "model_version": 1,
        "kind": "grounded_conducting_plane",
        "plane": {"origin_m": [0.0, 100000.0, 0.0], "normal": [1.0, 0.0, 0.0]},
        "free_charges": [{"id": "q", "position_m": [4e-9, 100000.0, 0.0], "charge_C": 1e-9}],
    }
    with pytest.raises(ValueError, match="does not lie on the conducting plane"):
        evaluate_plane(json.dumps({
            **base,
            "surface_probes": [{"id": "off", "position_m": [2e-9, 100000.0, 0.0]}],
        }).encode("utf-8"))

    # True surface foot [0, 100000, 0] matches untranslated [0, 0, 0] exactly.
    rep_shifted = evaluate_plane(json.dumps({
        **base,
        "surface_probes": [{"id": "foot", "position_m": [0.0, 100000.0, 0.0]}],
    }).encode("utf-8"))
    rep_origin = evaluate_plane(json.dumps({
        "model_version": 1,
        "kind": "grounded_conducting_plane",
        "plane": {"origin_m": [0.0, 0.0, 0.0], "normal": [1.0, 0.0, 0.0]},
        "free_charges": [{"id": "q", "position_m": [4e-9, 0.0, 0.0], "charge_C": 1e-9}],
        "surface_probes": [{"id": "foot", "position_m": [0.0, 0.0, 0.0]}],
    }).encode("utf-8"))
    assert rep_shifted["status"] == "ok" and rep_origin["status"] == "ok"
    sig_exp = -1e-9 / (2.0 * math.pi * (4e-9) ** 2)
    assert math.isclose(rep_shifted["surface_probes"][0]["sigma_C_per_m2"], sig_exp, rel_tol=1e-13)
    assert math.isclose(
        rep_shifted["surface_probes"][0]["sigma_C_per_m2"],
        rep_origin["surface_probes"][0]["sigma_C_per_m2"],
        rel_tol=1e-14,
    )

    # Normal-direction ULP offset next to a very close charge fails closed (numerical_error).
    x_off = 90000.0 + 4.0 * math.ulp(90000.0)
    rep_ulp = evaluate_plane(json.dumps({
        "model_version": 1,
        "kind": "grounded_conducting_plane",
        "plane": {"origin_m": [90000.0, 0.0, 0.0], "normal": [1.0, 0.0, 0.0]},
        "free_charges": [{"id": "q", "position_m": [90000.0 + 4e-9, 0.0, 0.0], "charge_C": 1e-9}],
        "surface_probes": [{"id": "near_off", "position_m": [x_off, 0.0, 0.0]}],
    }).encode("utf-8"))
    assert rep_ulp["status"] == "partial" or rep_ulp["status"] == "failed"
    assert rep_ulp["surface_probes"][0]["status"] == "numerical_error"
    assert rep_ulp["surface_probes"][0]["sigma_C_per_m2"] is None


def test_helmholtz_symmetry_plane_and_anti_helmholtz_midpoint():
    # Ordinary Helmholtz pair probed off-axis in its z=0 reflection-symmetry plane:
    # radial B_x cancels identically by symmetry, axial B_z adds cleanly.
    helmholtz_sources = [
        {"id": "bot", "type": "circular_current_loop", "center_m": [0, 0, -0.5], "normal": [0, 0, 1], "radius_m": 1.0, "current_A": 5.0},
        {"id": "top", "type": "circular_current_loop", "center_m": [0, 0, 0.5], "normal": [0, 0, 1], "radius_m": 1.0, "current_A": 5.0},
    ]
    rep = evaluate_magnetic(json.dumps({
        "model_version": 1,
        "kind": "static_magnetic_field",
        "sources": helmholtz_sources,
        "probes": [{"id": "sym_plane", "position_m": [0.25, 0.0, 0.0]}],
    }).encode("utf-8"))
    assert rep["status"] == "ok"
    tot = rep["probes"][0]["total_B_T"]
    assert tot[0] == 0.0 and tot[1] == 0.0
    assert math.isclose(tot[2], 4.487855391711768e-6, rel_tol=1e-13)

    # Anti-Helmholtz pair (opposite currents) at midpoint (0,0,0): exact zero in probes AND Lorentz motion.
    anti_sources = [
        {"id": "bot", "type": "circular_current_loop", "center_m": [0, 0, -0.5], "normal": [0, 0, 1], "radius_m": 1.0, "current_A": 5.0},
        {"id": "top", "type": "circular_current_loop", "center_m": [0, 0, 0.5], "normal": [0, 0, 1], "radius_m": 1.0, "current_A": -5.0},
    ]
    rep_anti = evaluate_magnetic(json.dumps({
        "model_version": 1,
        "kind": "static_magnetic_field",
        "sources": anti_sources,
        "probes": [{"id": "mid", "position_m": [0.0, 0.0, 0.0]}],
    }).encode("utf-8"))
    assert rep_anti["status"] == "ok"
    assert rep_anti["probes"][0]["total_B_T"] == [0.0, 0.0, 0.0]

    # Stationary particle at anti-Helmholtz midpoint stays stationary with status=ok.
    rep_lorentz = evaluate_lorentz(json.dumps({
        "model_version": 1,
        "kind": "lorentz_motion",
        "magnetic_sources": anti_sources,
        "electric_sources": [],
        "particles": [
            {"id": "rest", "mass_kg": 1e-6, "charge_C": 1e-3, "position_m": [0.0, 0.0, 0.0], "velocity_m_s": [0.0, 0.0, 0.0]},
        ],
        "time": {"duration_s": 0.1, "samples": 11},
    }).encode("utf-8"))
    assert rep_lorentz["status"] == "ok"
    assert rep_lorentz["trajectories"][0]["final_position_m"] == [0.0, 0.0, 0.0]
    assert rep_lorentz["trajectories"][0]["final_velocity_m_s"] == [0.0, 0.0, 0.0]

    # Stationary particle in Helmholtz symmetry plane [0.25, 0, 0] with velocity along z also succeeds.
    rep_helm_lorentz = evaluate_lorentz(json.dumps({
        "model_version": 1,
        "kind": "lorentz_motion",
        "magnetic_sources": helmholtz_sources,
        "electric_sources": [],
        "particles": [
            {"id": "p", "mass_kg": 1e-6, "charge_C": 1e-3, "position_m": [0.25, 0.0, 0.0], "velocity_m_s": [0.0, 0.0, 0.1]},
        ],
        "time": {"duration_s": 0.1, "samples": 11},
    }).encode("utf-8"))
    assert rep_helm_lorentz["status"] == "ok"


def test_underflow_json_token_1e_400_rejected_across_all_public_loaders(tmp_path: Path):
    # 1. Direct scene JSON loader
    scene_raw = (
        '{"schema_version": 1, "title": "t", "kind": "electric", '
        '"sources": [{"type": "point", "charge_C": 1e-400}], '
        '"bounds_m": [-1, 1, -1, 1, -1, 1]}'
    )
    with pytest.raises(ValueError, match="not representable"):
        scene_from_json(scene_raw)

    # 2. Observation-packet loader
    pkt_path = tmp_path / "underflow_packet.json"
    pkt_path.write_text(
        '{"observation_schema_version": 1, "scene": ' + scene_raw + ', '
        '"observations": [{"id": "e1", "type": "field", "position_m": [1, 0, 0]}]}',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="not representable"):
        load_packet(pkt_path)

    # 3. Native model revision / import decoder
    with pytest.raises(ValueError, match="not representable"):
        decode_revision(scene_raw.encode("utf-8"))

    # 4. Dipole lesson loader
    dipole_raw = (
        '{"lesson_version": 1, "lesson_type": "electric_dipole", "charge_C": 1e-400, '
        '"positive_position_m": [0.5, 0, 0], "negative_position_m": [-0.5, 0, 0], '
        '"external_field_N_C": [0, 1, 0], "torque_origin_m": [0, 0, 0]}'
    )
    with pytest.raises(ValueError, match="not representable"):
        parse_dipole_lesson(dipole_raw)


def test_capabilities_catalogue_and_lorentz_docs_consistency():
    caps = get_capabilities()
    unsupported = caps["unsupported"]
    assert "conductor polarization/image-charge response" not in unsupported
    assert "rings/disks/finite rods/nonuniform radial density sources" not in unsupported
    assert any("general or multi-body conductor" in item for item in unsupported)
    assert any("electric/gravity rings" in item and "circular_current_loop" in item for item in unsupported)
    assert caps["lorentz_motion"]["electric_sources"].startswith("required (possibly empty)")

    lorentz_doc = Path("docs/LORENTZ_MOTION_V1.md").read_text(encoding="utf-8")
    assert "circular_current_loop" in lorentz_doc
    assert "required (possibly empty)" in lorentz_doc


def test_lorentz_rtol_below_scipy_float64_floor_rejected():
    base = {
        "model_version": 1,
        "kind": "lorentz_motion",
        "magnetic_sources": [{"id": "b", "type": "uniform_magnetic_field", "B_T": [0, 0, 1.0]}],
        "electric_sources": [],
        "particles": [{"id": "p", "mass_kg": 1.0, "charge_C": 1.0, "position_m": [0, 0, 0], "velocity_m_s": [1, 0, 0]}],
        "time": {"duration_s": 0.1, "samples": 11, "rtol": 1e-30},
    }
    with pytest.raises(ValueError, match="rtol must be at least"):
        evaluate_lorentz(json.dumps(base).encode("utf-8"))

    with pytest.raises(ValueError, match="rtol must be at least"):
        integrate_lorentz(
            [UniformMagneticField((0.0, 0.0, 1.0))],
            Particle(1.0, (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), 1.0),
            np.linspace(0.0, 0.1, 11),
            rtol=1e-30,
        )

    # Valid attainable rtol succeeds with zero warnings and records exact rtol.
    base["time"]["rtol"] = 1e-13
    rep = evaluate_lorentz(json.dumps(base).encode("utf-8"))
    assert rep["status"] == "ok"
    assert rep["solver"]["rtol"] == 1e-13


def test_proportional_normal_cancellation_above_256_raw_magnitudes_static_and_lorentz():
    # Exact R2 witness: 257 coincident unit-radius loops with normals [0,0,1]..[0,0,257]
    # and currents summing to exact 0. Must cancel in both static probes and Lorentz motion,
    # matching the unscaled [0,0,1] normal reference.
    currents = [1.0] * 129 + [-1.0] * 127 + [-2.0]
    scaled_sources = [
        {
            "id": f"l{i}",
            "type": "circular_current_loop",
            "center_m": [0.0, 0.0, 0.0],
            "normal": [0.0, 0.0, float(i + 1)],
            "radius_m": 1.0,
            "current_A": current,
        }
        for i, current in enumerate(currents)
    ]
    unit_sources = [{**s, "normal": [0.0, 0.0, 1.0]} for s in scaled_sources]

    for sources in (scaled_sources, unit_sources):
        static_pkt = {
            "model_version": 1,
            "kind": "static_magnetic_field",
            "sources": sources,
            "probes": [{"id": "p", "position_m": [0.0, 0.0, 0.0]}],
        }
        rep = evaluate_magnetic(json.dumps(static_pkt).encode("utf-8"))
        assert rep["status"] == "ok"
        assert rep["probes"][0]["status"] == "ok"
        assert rep["probes"][0]["total_B_T"] == [0.0, 0.0, 0.0]

        loop_objs = [
            CircularCurrentLoop(
                center_m=tuple(s["center_m"]),
                normal=tuple(s["normal"]),
                radius_m=s["radius_m"],
                current_A=s["current_A"],
            )
            for s in sources
        ]
        B_lorentz = _total_magnetic_field(loop_objs, np.array([0.0, 0.0, 0.0]))
        assert np.array_equal(B_lorentz, np.zeros(3))

    # Non-coincident mirror-reflected (Helmholtz + anti-Helmholtz) loops with 257 distinct
    # raw normal magnitudes also reduce to one primitive normal class and match unit normals.
    mirror_scaled = []
    for i in range(257):
        scale = float(i + 1)
        mirror_scaled.append({
            "id": f"top_{i}",
            "type": "circular_current_loop",
            "center_m": [0.0, 0.0, 0.5],
            "normal": [0.0, 0.0, scale],
            "radius_m": 1.0,
            "current_A": 1.0,
        })
        mirror_scaled.append({
            "id": f"bot_{i}",
            "type": "circular_current_loop",
            "center_m": [0.0, 0.0, -0.5],
            "normal": [0.0, 0.0, scale + 0.5],
            "radius_m": 1.0,
            "current_A": -1.0,
        })
    mirror_unit = [{**s, "normal": [0.0, 0.0, 1.0]} for s in mirror_scaled]
    for sources in (mirror_scaled, mirror_unit):
        rep = evaluate_magnetic(json.dumps({
            "model_version": 1,
            "kind": "static_magnetic_field",
            "sources": sources,
            "probes": [{"id": "mid", "position_m": [0.0, 0.0, 0.0]}],
        }).encode("utf-8"))
        assert rep["status"] == "ok"
        assert rep["probes"][0]["total_B_T"] == [0.0, 0.0, 0.0]

    # 300 coincident opposite pairs with distinct non-square-equivalent oblique normals [1, k, 0]
    # cancel in O(N) before generalized observation-point grouping.
    oblique_pairs = []
    for k in range(1, 301):
        oblique_pairs.append({
            "id": f"op_{k}",
            "type": "circular_current_loop",
            "center_m": [0.0, 0.0, 0.0],
            "normal": [1.0, float(k), 0.0],
            "radius_m": 1.0,
            "current_A": 1.0,
        })
        oblique_pairs.append({
            "id": f"om_{k}",
            "type": "circular_current_loop",
            "center_m": [0.0, 0.0, 0.0],
            "normal": [2.0, float(2 * k), 0.0],
            "radius_m": 1.0,
            "current_A": -1.0,
        })
    rep_oblique = evaluate_magnetic(json.dumps({
        "model_version": 1,
        "kind": "static_magnetic_field",
        "sources": oblique_pairs,
        "probes": [{"id": "origin", "position_m": [0.0, 0.0, 0.0]}],
    }).encode("utf-8"))
    assert rep_oblique["status"] == "ok"
    assert rep_oblique["probes"][0]["total_B_T"] == [0.0, 0.0, 0.0]


def test_question_first_trial_rejects_underflow_to_zero_end_to_end(tmp_path):
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location(
        "question_first_trial_v1_hardening",
        root / "verification/question_first_trial_v1.py",
    )
    trial = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(trial)

    q_path = tmp_path / "question.json"
    q_path.write_bytes((root / "examples/question_first_v1/developer_question.json").read_bytes())
    lock = tmp_path / "lock"
    trial.freeze(q_path, lock)

    raw_packet = (root / "examples/question_first_v1/developer_packet.json").read_text(encoding="utf-8")
    # Inject a nonzero float64 underflow token into a field component that would
    # otherwise silently decode as 0.0 and yield a misleading "ok" report.
    assert "[0, -2, 0]" in raw_packet
    bad_packet = tmp_path / "underflow_packet.json"
    bad_packet.write_text(raw_packet.replace("[0, -2, 0]", "[0, 1e-400, 0]", 1), encoding="utf-8")
    out = tmp_path / "attempt"
    with pytest.raises(ValueError, match="not representable as finite float64"):
        trial.assess(lock, bad_packet, out)
    assert not out.exists()

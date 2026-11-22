"""Regressions for PR #82 project hardening and consolidation findings."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from emfeeld.capabilities import get_capabilities
from emfeeld.dipole_lesson import parse_lesson as parse_dipole_lesson
from emfeeld.grounded_plane import evaluate as evaluate_plane
from emfeeld.lorentz_dynamics import evaluate as evaluate_lorentz, integrate_lorentz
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

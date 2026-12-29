"""Qualified bounded sweeps for static_magnetic_field and lorentz_motion (Issue #85 F14 / Issue #84 M1A).

Tests unfamiliar mixed compositions, independent closed-form analytic references,
negative-charge reversal, bad probes, stale computed dependencies, comparison
overflow, preflight kind/category/gauge refusals, CLI exit codes, and discovery
alignment against runtime admission.
"""
from __future__ import annotations

from copy import deepcopy
import math
from pathlib import Path
import shutil

import numpy as np
import pytest
from scipy.constants import mu_0

from emfeeld import model_runs, sweeps
from emfeeld.capabilities import get_capabilities
from emfeeld.model_revisions import ModelStore, RevisionError, decode, encode, put, sha256


def _write(path: Path, data) -> Path:
    put(path, encode(data))
    return path


def _inventory(folder: Path) -> dict[str, str]:
    return {p.relative_to(folder).as_posix(): sha256(p.read_bytes())
            for p in folder.rglob("*") if p.is_file()}


def _origin(reason: str = "Sweep qualification fixture") -> dict:
    return {
        "origin": "illustrative_choice",
        "reason": reason,
        "evidence": "Explicit test fixture",
    }


def _interpretation(statement: str = "Bounded magnetic/Lorentz sweep test") -> dict:
    return {
        "statement": statement,
        "assumptions": ["Fixed prescribed sources; independent nonrelativistic test particles"],
        "requirements": [
            "fixed_prescribed_sources",
            "independent_nonrelativistic_test_particles",
        ],
        "unresolved": [],
        "scenario_intent": "illustrative_exploration",
    }


def _setup_magnetic_sweep_fixture(tmp_path: Path, doc: dict, probes: list[dict]):
    src = _write(tmp_path / "mag_source.json", doc)
    assign = _write(
        tmp_path / "mag_assign.json",
        {
            "import_version": 1,
            "model_id": "mag-sweep",
            "revision_id": "root",
            "source_sha256": sha256(src.read_bytes()),
            "source_ids": [s["id"] for s in doc["sources"]],
            "particle_ids": [],
            "default_origin": _origin(),
            "interpretation": _interpretation("Mixed magnetostatic sweep fixture"),
        },
    )
    store, ref = ModelStore.import_legacy(src, assign, tmp_path / "store")
    inv = {
        "investigation_version": 1,
        "id": "mag-inv",
        "model_id": ref["model_id"],
        "observations": [
            {"id": p["id"], "type": "magnetic_field", "position_m": p["position_m"]}
            for p in probes
        ],
    }
    ana = {"analysis_version": 1, "id": "mag-ana", "mode": "static"}
    pres = {
        "presentation_version": 1,
        "id": "mag-view",
        "bounds_m": [-5.0, 5.0, -5.0, 5.0, -5.0, 5.0],
        "entity_order": [s["id"] for s in doc["sources"]],
    }
    paths = [
        _write(tmp_path / name, obj)
        for name, obj in (
            ("root.json", ref),
            ("inv.json", inv),
            ("ana.json", ana),
            ("view.json", pres),
        )
    ]
    base_dir = tmp_path / "base"
    summary = model_runs.execute(store.path, *paths, base_dir, run_id="root-mag-run")
    assert summary["execution_complete"], summary
    return store, ref, base_dir


def _setup_lorentz_sweep_fixture(
    tmp_path: Path,
    doc: dict,
    observations: list[dict],
    *,
    checks: dict | None = None,
    computed_inputs: list[dict] | None = None,
):
    src = _write(tmp_path / "lor_source.json", doc)
    assign_obj = {
        "import_version": 1,
        "model_id": "lor-sweep",
        "revision_id": "root",
        "source_sha256": sha256(src.read_bytes()),
        "source_ids": (
            [s["id"] for s in doc["magnetic_sources"]]
            + [s["id"] for s in doc["electric_sources"]]
        ),
        "particle_ids": [p["id"] for p in doc["particles"]],
        "default_origin": _origin(),
        "interpretation": _interpretation("Lorentz trajectory sweep fixture"),
    }
    if computed_inputs is not None:
        assign_obj["computed_inputs"] = computed_inputs
    assign = _write(tmp_path / "lor_assign.json", assign_obj)
    store, ref = ModelStore.import_legacy(src, assign, tmp_path / "store")
    inv = {
        "investigation_version": 1,
        "id": "lor-inv",
        "model_id": ref["model_id"],
        "observations": observations,
    }
    ana = {
        "analysis_version": 1,
        "id": "lor-ana",
        "mode": "trajectory",
        "duration_s": doc["time"]["duration_s"],
        "samples": doc["time"]["samples"],
        "checks": checks
        or {
            "position_atol_m": 1e-9,
            "velocity_atol_m_s": 1e-9,
            "rtol": 1e-10,
            "max_normalized_energy_drift": 1e-7,
        },
    }
    if "max_step_s" in doc["time"]:
        ana["max_step_s"] = doc["time"]["max_step_s"]
    pres = {
        "presentation_version": 1,
        "id": "lor-view",
        "bounds_m": [-5.0, 5.0, -5.0, 5.0, -5.0, 5.0],
        "entity_order": assign_obj["source_ids"] + assign_obj["particle_ids"],
    }
    paths = [
        _write(tmp_path / name, obj)
        for name, obj in (
            ("root.json", ref),
            ("inv.json", inv),
            ("ana.json", ana),
            ("view.json", pres),
        )
    ]
    base_dir = tmp_path / "base"
    summary = model_runs.execute(store.path, *paths, base_dir, run_id="root-lor-run")
    assert summary["execution_complete"], summary
    return store, ref, base_dir


def _run(tmp_path: Path, store: ModelStore, base_dir: Path, spec: dict, name: str = "sweep-out"):
    spec_path = _write(tmp_path / f"{name}.spec.json", spec)
    return sweeps.run_sweep(
        spec_path, store_path=store.path, using=base_dir, output=tmp_path / name
    )


def _independent_infinite_wire_B(origin, axis_direction, current_A, point):
    """Independent closed-form infinite straight wire Biot-Savart formula."""
    r = np.asarray(point, dtype=float) - np.asarray(origin, dtype=float)
    d = np.asarray(axis_direction, dtype=float)
    d_hat = d / np.linalg.norm(d)
    rho_vec = r - np.dot(r, d_hat) * d_hat
    rho_sq = float(np.dot(rho_vec, rho_vec))
    assert rho_sq > 0.0
    return (mu_0 * current_A / (2.0 * math.pi * rho_sq)) * np.cross(d_hat, rho_vec)


def _independent_cyclotron_state(q, m, Bz, v0, t):
    """Independent closed-form trajectory for r0=(0,0,0), v0=(v0,0,0), B=(0,0,Bz), E=0."""
    if q == 0.0 or Bz == 0.0:
        return np.array([v0 * t, 0.0, 0.0]), np.array([v0, 0.0, 0.0])
    omega = q * Bz / m
    wt = omega * t
    pos = np.array([v0 * math.sin(wt) / omega, v0 * (math.cos(wt) - 1.0) / omega, 0.0])
    vel = np.array([v0 * math.cos(wt), -v0 * math.sin(wt), 0.0])
    return pos, vel


def _independent_crossed_field_state(q, m, Ey, Bz, vx0, t):
    """Independent closed-form trochoid for r0=(0,0,0), v0=(vx0,0,0), E=(0,Ey,0), B=(0,0,Bz)."""
    omega = q * Bz / m
    vd = Ey / Bz
    dv = vx0 - vd
    wt = omega * t
    pos = np.array([vd * t + dv * math.sin(wt) / omega, dv * (math.cos(wt) - 1.0) / omega, 0.0])
    vel = np.array([vd + dv * math.cos(wt), -dv * math.sin(wt), 0.0])
    return pos, vel


def test_unfamiliar_mixed_magnetic_composition_current_and_B_sweeps(tmp_path):
    """Compose all 4 magnetic primitives; sweep wire current and uniform B against independent math."""
    probes = [
        {"id": "p_a", "position_m": [1.3, -0.4, 0.7]},
        {"id": "p_b", "position_m": [-0.8, 1.1, -0.5]},
    ]
    doc = {
        "model_version": 1,
        "kind": "static_magnetic_field",
        "sources": [
            {
                "id": "wire_tilted",
                "type": "infinite_straight_wire",
                "origin_m": [0.2, -0.1, 0.0],
                "axis_direction": [1.0, 2.0, 2.0],
                "current_A": 2.5,
            },
            {
                "id": "seg_edge",
                "type": "finite_straight_wire_segment",
                "start_m": [-1.0, -0.5, 0.3],
                "end_m": [0.4, 0.8, -0.2],
                "current_A": 1.8,
            },
            {
                "id": "loop_offaxis",
                "type": "circular_current_loop",
                "center_m": [0.0, 0.4, -0.6],
                "normal": [0.0, 1.0, 1.0],
                "radius_m": 0.75,
                "current_A": -1.4,
            },
            {
                "id": "b_bg",
                "type": "uniform_magnetic_field",
                "B_T": [1e-7, -2e-7, 3e-7],
            },
        ],
        "probes": probes,
    }
    store, ref, base_dir = _setup_magnetic_sweep_fixture(tmp_path, doc, probes)
    before_store = _inventory(store.path)
    before_base = _inventory(base_dir)

    # 1. Sweep infinite wire current across zero, sign reversal, and larger current.
    spec_i = {
        "sweep_version": 1,
        "id": "wire-curr",
        "parent": ref,
        "target_id": "wire_tilted",
        "expected_role": "source",
        "category": "component_property",
        "property": "current_A",
        "expected_value": 2.5,
        "values": [0.0, -3.5, 5.0],
        "scenario_intent": "teacher_hypothesis",
        "provenance": _origin("Sweep tilted wire current including zero and reversal"),
    }
    report = _run(tmp_path, store, base_dir, spec_i, name="sweep-curr")
    assert report["status"] == "complete"
    assert [m["status"] for m in report["members"]] == ["complete", "complete", "complete"]
    assert sweeps.inspect_sweep(tmp_path / "sweep-curr") == report
    assert _inventory(base_dir) == before_base
    for rel, digest in before_store.items():
        assert sha256((store.path / rel).read_bytes()) == digest

    for member in report["members"]:
        cmp_doc = decode((tmp_path / "sweep-curr" / member["comparison_path"]).read_bytes())
        assert cmp_doc["status"] == "complete"
        delta_i = member["value"] - 2.5
        by_id = {row["id"]: row for row in cmp_doc["measurements"]}
        for probe in probes:
            row = by_id[probe["id"]]
            assert row["comparison"] == "variant_minus_baseline"
            assert row["unit"] == "T"
            expected_delta = _independent_infinite_wire_B(
                [0.2, -0.1, 0.0], [1.0, 2.0, 2.0], delta_i, probe["position_m"]
            )
            np.testing.assert_allclose(row["difference"], expected_delta, rtol=1e-13, atol=1e-22)

    # 2. Sweep uniform background B_T via external_input on the same pinned parent.
    spec_b = {
        "sweep_version": 1,
        "id": "bg-field",
        "parent": ref,
        "target_id": "b_bg",
        "expected_role": "source",
        "category": "external_input",
        "property": "B_T",
        "expected_value": [1e-7, -2e-7, 3e-7],
        "values": [[0.0, 0.0, 0.0], [-1e-7, 2e-7, -3e-7]],
        "scenario_intent": "illustrative_exploration",
        "provenance": _origin("Sweep uniform background magnetic field"),
    }
    report_b = _run(tmp_path, store, base_dir, spec_b, name="sweep-bg")
    assert report_b["status"] == "complete"
    assert sweeps.inspect_sweep(tmp_path / "sweep-bg") == report_b
    for member in report_b["members"]:
        cmp_doc = decode((tmp_path / "sweep-bg" / member["comparison_path"]).read_bytes())
        expected_delta = np.asarray(member["value"]) - np.asarray([1e-7, -2e-7, 3e-7])
        for row in cmp_doc["measurements"]:
            np.testing.assert_allclose(row["difference"], expected_delta, rtol=1e-14, atol=1e-22)


def test_magnetic_sweep_retains_bad_probe_partial_and_rejected_geometry_members(tmp_path):
    """Shifting a wire onto a probe yields partial member; invalid radius/segment yields rejected."""
    probes = [{"id": "p0", "position_m": [1.0, 0.0, 0.0]}]
    doc = {
        "model_version": 1,
        "kind": "static_magnetic_field",
        "sources": [
            {
                "id": "wire_z",
                "type": "infinite_straight_wire",
                "origin_m": [0.0, 0.0, 0.0],
                "axis_direction": [0.0, 0.0, 1.0],
                "current_A": 2.0,
            },
            {
                "id": "loop_xy",
                "type": "circular_current_loop",
                "center_m": [0.0, 0.0, 0.0],
                "normal": [0.0, 0.0, 1.0],
                "radius_m": 0.5,
                "current_A": 1.0,
            },
            {
                "id": "seg_1",
                "type": "finite_straight_wire_segment",
                "start_m": [0.0, 2.0, -1.0],
                "end_m": [0.0, 2.0, 1.0],
                "current_A": 1.0,
            },
        ],
        "probes": probes,
    }
    store, ref, base_dir = _setup_magnetic_sweep_fixture(tmp_path, doc, probes)

    # Wire origin_m moved right onto probe p0=[1,0,0] in member 1; valid shift in member 2.
    spec_origin = {
        "sweep_version": 1,
        "id": "wire-pos",
        "parent": ref,
        "target_id": "wire_z",
        "expected_role": "source",
        "category": "component_property",
        "property": "origin_m",
        "expected_value": [0.0, 0.0, 0.0],
        "values": [[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]],
        "scenario_intent": "teacher_hypothesis",
        "provenance": _origin("Move wire axis onto probe and away from probe"),
    }
    rep_origin = _run(tmp_path, store, base_dir, spec_origin, name="sweep-origin")
    assert rep_origin["status"] == "partial"
    assert [m["status"] for m in rep_origin["members"]] == ["partial", "complete"]
    assert rep_origin["members"][0]["decision"] == "accepted"
    assert rep_origin["members"][0]["unfulfilled_requests"] == {"p0": "domain_error"}
    assert "comparison_path" not in rep_origin["members"][0]
    assert sweeps.inspect_sweep(tmp_path / "sweep-origin") == rep_origin

    # Invalid loop radius (0.0) rejected in member 1; valid radius (2.0) completes in member 2.
    spec_rad = {
        "sweep_version": 1,
        "id": "loop-rad",
        "parent": ref,
        "target_id": "loop_xy",
        "expected_role": "source",
        "category": "component_property",
        "property": "radius_m",
        "expected_value": 0.5,
        "values": [0.0, 2.0],
        "scenario_intent": "teacher_hypothesis",
        "provenance": _origin("Test zero-radius rejection alongside valid loop radius"),
    }
    rep_rad = _run(tmp_path, store, base_dir, spec_rad, name="sweep-rad")
    assert rep_rad["status"] == "partial"
    assert [m["status"] for m in rep_rad["members"]] == ["rejected", "complete"]
    assert rep_rad["members"][0]["reference"] is None
    assert sweeps.inspect_sweep(tmp_path / "sweep-rad") == rep_rad

    # Zero-length finite segment (end_m == start_m) rejected in member 1; valid segment completes.
    spec_seg = {
        "sweep_version": 1,
        "id": "seg-end",
        "parent": ref,
        "target_id": "seg_1",
        "expected_role": "source",
        "category": "component_property",
        "property": "end_m",
        "expected_value": [0.0, 2.0, 1.0],
        "values": [[0.0, 2.0, -1.0], [0.0, 2.0, 2.0]],
        "scenario_intent": "teacher_hypothesis",
        "provenance": _origin("Test degenerate zero-length segment rejection"),
    }
    rep_seg = _run(tmp_path, store, base_dir, spec_seg, name="sweep-seg")
    assert rep_seg["status"] == "partial"
    assert [m["status"] for m in rep_seg["members"]] == ["rejected", "complete"]
    assert sweeps.inspect_sweep(tmp_path / "sweep-seg") == rep_seg


def test_lorentz_cyclotron_B_charge_reversal_and_mass_sweeps_match_closed_form(tmp_path):
    """Analytic cyclotron checks for sweeping B_T (with sign flip), charge_C (reversal & zero), and mass_kg."""
    doc = {
        "model_version": 1,
        "kind": "lorentz_motion",
        "magnetic_sources": [
            {"id": "b_uni", "type": "uniform_magnetic_field", "B_T": [0.0, 0.0, 1.0]}
        ],
        "electric_sources": [],
        "particles": [
            {
                "id": "ion",
                "mass_kg": 1.0,
                "charge_C": 1.0,
                "position_m": [0.0, 0.0, 0.0],
                "velocity_m_s": [1.0, 0.0, 0.0],
            }
        ],
        "time": {"duration_s": 0.5, "samples": 11},
    }
    obs = [
        {"id": "r_end", "type": "trajectory_sample", "particle_id": "ion", "quantity": "position", "sample_index": 10},
        {"id": "v_end", "type": "trajectory_sample", "particle_id": "ion", "quantity": "velocity", "sample_index": 10},
        {"id": "spd_end", "type": "trajectory_sample", "particle_id": "ion", "quantity": "speed", "sample_index": 10},
        {"id": "ke_end", "type": "trajectory_sample", "particle_id": "ion", "quantity": "kinetic_energy", "sample_index": 10},
        {"id": "pe_end", "type": "trajectory_sample", "particle_id": "ion", "quantity": "potential_energy", "sample_index": 10},
        {"id": "te_end", "type": "trajectory_sample", "particle_id": "ion", "quantity": "total_energy", "sample_index": 10},
    ]
    store, ref, base_dir = _setup_lorentz_sweep_fixture(tmp_path, doc, obs)
    base_pos, base_vel = _independent_cyclotron_state(1.0, 1.0, 1.0, 1.0, 0.5)

    # 1. Sweep B_T across 2 T, 3 T, and reversed -1 T.
    spec_b = {
        "sweep_version": 1,
        "id": "cyc-b",
        "parent": ref,
        "target_id": "b_uni",
        "expected_role": "source",
        "category": "external_input",
        "property": "B_T",
        "expected_value": [0.0, 0.0, 1.0],
        "values": [[0.0, 0.0, 2.0], [0.0, 0.0, 3.0], [0.0, 0.0, -1.0]],
        "scenario_intent": "teacher_hypothesis",
        "provenance": _origin("Cyclotron frequency and reversal sweep in Bz"),
    }
    rep_b = _run(tmp_path, store, base_dir, spec_b, name="sweep-cyc-b")
    assert rep_b["status"] == "complete"
    assert sweeps.inspect_sweep(tmp_path / "sweep-cyc-b") == rep_b
    for member in rep_b["members"]:
        bz = member["value"][2]
        exp_pos, exp_vel = _independent_cyclotron_state(1.0, 1.0, bz, 1.0, 0.5)
        cmp_doc = decode((tmp_path / "sweep-cyc-b" / member["comparison_path"]).read_bytes())
        by_id = {row["id"]: row for row in cmp_doc["measurements"]}
        assert by_id["r_end"]["time_s"] == 0.5
        np.testing.assert_allclose(by_id["r_end"]["variant"], exp_pos, rtol=1e-9, atol=1e-9)
        np.testing.assert_allclose(by_id["r_end"]["difference"], exp_pos - base_pos, rtol=1e-9, atol=1e-9)
        np.testing.assert_allclose(by_id["v_end"]["variant"], exp_vel, rtol=1e-9, atol=1e-9)
        np.testing.assert_allclose(by_id["spd_end"]["difference"], 0.0, atol=1e-9)
        np.testing.assert_allclose(by_id["ke_end"]["difference"], 0.0, atol=1e-9)
        np.testing.assert_allclose(by_id["pe_end"]["difference"], 0.0, atol=1e-12)
        np.testing.assert_allclose(by_id["te_end"]["difference"], 0.0, atol=1e-9)

    # 2. Sweep particle charge_C: negative reversal (-1 C), neutral (0 C), doubled (+2 C).
    spec_q = {
        "sweep_version": 1,
        "id": "cyc-q",
        "parent": ref,
        "target_id": "ion",
        "expected_role": "particle",
        "category": "component_property",
        "property": "charge_C",
        "expected_value": 1.0,
        "values": [-1.0, 0.0, 2.0],
        "scenario_intent": "teacher_hypothesis",
        "provenance": _origin("Negative-charge reversal and neutral straight-line limit"),
    }
    rep_q = _run(tmp_path, store, base_dir, spec_q, name="sweep-cyc-q")
    assert rep_q["status"] == "complete"
    assert sweeps.inspect_sweep(tmp_path / "sweep-cyc-q") == rep_q
    for member in rep_q["members"]:
        q = member["value"]
        exp_pos, exp_vel = _independent_cyclotron_state(q, 1.0, 1.0, 1.0, 0.5)
        cmp_doc = decode((tmp_path / "sweep-cyc-q" / member["comparison_path"]).read_bytes())
        by_id = {row["id"]: row for row in cmp_doc["measurements"]}
        np.testing.assert_allclose(by_id["r_end"]["variant"], exp_pos, rtol=1e-9, atol=1e-9)
        np.testing.assert_allclose(by_id["v_end"]["variant"], exp_vel, rtol=1e-9, atol=1e-9)
        if q == -1.0:
            # Exact mirror symmetry in y under charge reversal.
            assert by_id["r_end"]["variant"][1] == pytest.approx(-base_pos[1], rel=1e-9, abs=1e-9)
        if q == 0.0:
            np.testing.assert_allclose(by_id["r_end"]["variant"], [0.5, 0.0, 0.0], atol=1e-12)

    # 3. Sweep particle mass_kg with one rejected nonpositive mass and one valid mass.
    spec_m = {
        "sweep_version": 1,
        "id": "cyc-m",
        "parent": ref,
        "target_id": "ion",
        "expected_role": "particle",
        "category": "component_property",
        "property": "mass_kg",
        "expected_value": 1.0,
        "values": [-0.5, 2.0],
        "scenario_intent": "teacher_hypothesis",
        "provenance": _origin("Test invalid mass rejection and heavier-ion cyclotron sweep"),
    }
    rep_m = _run(tmp_path, store, base_dir, spec_m, name="sweep-cyc-m")
    assert rep_m["status"] == "partial"
    assert [m["status"] for m in rep_m["members"]] == ["rejected", "complete"]
    assert sweeps.inspect_sweep(tmp_path / "sweep-cyc-m") == rep_m
    exp_pos_2, exp_vel_2 = _independent_cyclotron_state(1.0, 2.0, 1.0, 1.0, 0.5)
    cmp_m = decode((tmp_path / "sweep-cyc-m" / rep_m["members"][1]["comparison_path"]).read_bytes())
    by_id_m = {row["id"]: row for row in cmp_m["measurements"]}
    np.testing.assert_allclose(by_id_m["r_end"]["variant"], exp_pos_2, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(by_id_m["v_end"]["variant"], exp_vel_2, rtol=1e-9, atol=1e-9)


def test_lorentz_velocity_selector_launch_velocity_sweep_matches_trochoid(tmp_path):
    """Crossed E=(0,Ey,0) and B=(0,0,Bz): baseline balanced v=Ey/Bz, sweep vx above/below."""
    Ey, Bz = 2.0, 1.0
    vd = Ey / Bz  # 2.0 m/s
    doc = {
        "model_version": 1,
        "kind": "lorentz_motion",
        "magnetic_sources": [
            {"id": "b_sel", "type": "uniform_magnetic_field", "B_T": [0.0, 0.0, Bz]}
        ],
        "electric_sources": [
            {"id": "e_sel", "type": "uniform", "field_N_C": [0.0, Ey, 0.0], "origin_m": [0.0, 0.0, 0.0]}
        ],
        "particles": [
            {
                "id": "beam",
                "mass_kg": 1.0,
                "charge_C": 1.0,
                "position_m": [0.0, 0.0, 0.0],
                "velocity_m_s": [vd, 0.0, 0.0],
            }
        ],
        "time": {"duration_s": 1.0, "samples": 21},
    }
    obs = [
        {"id": "r_end", "type": "trajectory_sample", "particle_id": "beam", "quantity": "position", "sample_index": 20},
        {"id": "v_end", "type": "trajectory_sample", "particle_id": "beam", "quantity": "velocity", "sample_index": 20},
        {"id": "ke_end", "type": "trajectory_sample", "particle_id": "beam", "quantity": "kinetic_energy", "sample_index": 20},
        {"id": "pe_end", "type": "trajectory_sample", "particle_id": "beam", "quantity": "potential_energy", "sample_index": 20},
        {"id": "te_end", "type": "trajectory_sample", "particle_id": "beam", "quantity": "total_energy", "sample_index": 20},
    ]
    store, ref, base_dir = _setup_lorentz_sweep_fixture(tmp_path, doc, obs)
    spec = {
        "sweep_version": 1,
        "id": "vel-sel",
        "parent": ref,
        "target_id": "beam",
        "expected_role": "particle",
        "category": "initial_condition",
        "property": "velocity_m_s",
        "expected_value": [vd, 0.0, 0.0],
        "values": [[1.0, 0.0, 0.0], [3.0, 0.0, 0.0]],
        "scenario_intent": "teacher_hypothesis",
        "provenance": _origin("Detune launch speed below and above velocity-selector drift speed"),
    }
    report = _run(tmp_path, store, base_dir, spec, name="sweep-sel")
    assert report["status"] == "complete"
    assert sweeps.inspect_sweep(tmp_path / "sweep-sel") == report
    base_pos, _ = _independent_crossed_field_state(1.0, 1.0, Ey, Bz, vd, 1.0)
    np.testing.assert_allclose(base_pos, [2.0, 0.0, 0.0], atol=1e-12)
    for member in report["members"]:
        vx0 = member["value"][0]
        exp_pos, exp_vel = _independent_crossed_field_state(1.0, 1.0, Ey, Bz, vx0, 1.0)
        exp_ke = 0.5 * float(np.dot(exp_vel, exp_vel))
        exp_pe = -1.0 * Ey * exp_pos[1]
        exp_te = 0.5 * vx0 * vx0
        cmp_doc = decode((tmp_path / "sweep-sel" / member["comparison_path"]).read_bytes())
        by_id = {row["id"]: row for row in cmp_doc["measurements"]}
        np.testing.assert_allclose(by_id["r_end"]["variant"], exp_pos, rtol=1e-8, atol=1e-8)
        np.testing.assert_allclose(by_id["r_end"]["difference"], exp_pos - base_pos, rtol=1e-8, atol=1e-8)
        np.testing.assert_allclose(by_id["v_end"]["variant"], exp_vel, rtol=1e-8, atol=1e-8)
        np.testing.assert_allclose(by_id["ke_end"]["variant"], exp_ke, rtol=1e-8, atol=1e-8)
        np.testing.assert_allclose(by_id["pe_end"]["variant"], exp_pe, rtol=1e-8, atol=1e-8)
        np.testing.assert_allclose(by_id["te_end"]["variant"], exp_te, rtol=1e-8, atol=1e-8)


def test_unfamiliar_mixed_lorentz_wire_loop_electric_sweep_preserves_independent_particles(tmp_path):
    """Sweep wire current in a mixed wire + loop + uniform E model with two independent particles."""
    doc = {
        "model_version": 1,
        "kind": "lorentz_motion",
        "magnetic_sources": [
            {
                "id": "wire_z",
                "type": "infinite_straight_wire",
                "origin_m": [0.0, 0.0, 0.0],
                "axis_direction": [0.0, 0.0, 1.0],
                "current_A": 5.0,
            },
            {
                "id": "loop_xy",
                "type": "circular_current_loop",
                "center_m": [0.0, 0.0, -1.5],
                "normal": [0.0, 0.0, 1.0],
                "radius_m": 1.0,
                "current_A": 2.0,
            },
        ],
        "electric_sources": [
            {"id": "e_z", "type": "uniform", "field_N_C": [0.0, 0.0, 0.1], "origin_m": [0.0, 0.0, 0.0]}
        ],
        "particles": [
            {
                "id": "charged",
                "mass_kg": 1.0,
                "charge_C": 1.0,
                "position_m": [1.5, 0.0, 0.0],
                "velocity_m_s": [0.0, 0.5, 0.2],
            },
            {
                "id": "neutral",
                "mass_kg": 1.0,
                "charge_C": 0.0,
                "position_m": [2.0, 0.5, 0.0],
                "velocity_m_s": [0.1, -0.2, 0.3],
            },
        ],
        "time": {"duration_s": 0.4, "samples": 9},
    }
    obs = [
        {"id": "q_pos", "type": "trajectory_sample", "particle_id": "charged", "quantity": "position", "sample_index": 8},
        {"id": "n_pos", "type": "trajectory_sample", "particle_id": "neutral", "quantity": "position", "sample_index": 8},
    ]
    store, ref, base_dir = _setup_lorentz_sweep_fixture(tmp_path, doc, obs)
    spec = {
        "sweep_version": 1,
        "id": "mixed-wire",
        "parent": ref,
        "target_id": "wire_z",
        "expected_role": "source",
        "category": "component_property",
        "property": "current_A",
        "expected_value": 5.0,
        "values": [0.0, -5.0],
        "scenario_intent": "teacher_hypothesis",
        "provenance": _origin("Sweep wire current in mixed wire+loop+E Lorentz scene"),
    }
    report = _run(tmp_path, store, base_dir, spec, name="sweep-mixed")
    assert report["status"] == "complete"
    assert sweeps.inspect_sweep(tmp_path / "sweep-mixed") == report
    for member in report["members"]:
        cmp_doc = decode((tmp_path / "sweep-mixed" / member["comparison_path"]).read_bytes())
        by_id = {row["id"]: row for row in cmp_doc["measurements"]}
        # Neutral particle is completely unaffected by changing wire current.
        np.testing.assert_allclose(by_id["n_pos"]["difference"], [0.0, 0.0, 0.0], atol=1e-15)
        # Charged particle moves differently when wire current changes.
        assert np.linalg.norm(by_id["q_pos"]["difference"]) > 1e-8


def test_f14_unsupported_kind_rejected_at_preflight_and_inspect(tmp_path, monkeypatch):
    """Unsupported parent kinds and tampered forbidden categories fail preflight and inspect_sweep."""
    doc = {
        "model_version": 1,
        "kind": "static_magnetic_field",
        "sources": [{"id": "b0", "type": "uniform_magnetic_field", "B_T": [0.0, 0.0, 1.0]}],
        "probes": [{"id": "p0", "position_m": [0.0, 0.0, 0.0]}],
    }
    store, ref, base_dir = _setup_magnetic_sweep_fixture(tmp_path, doc, doc["probes"])
    parent, _ = store.read(ref)
    fake_parent = deepcopy(parent)
    fake_parent["kind"] = "grounded_conducting_plane"
    spec = {
        "sweep_version": 1,
        "id": "bad-kind",
        "parent": ref,
        "target_id": "b0",
        "expected_role": "source",
        "category": "external_input",
        "property": "B_T",
        "expected_value": [0.0, 0.0, 1.0],
        "values": [[0.0, 0.0, 2.0]],
        "scenario_intent": "illustrative_exploration",
        "provenance": _origin("Unsupported kind test"),
    }
    with pytest.raises(RevisionError, match="not qualified for model kind") as exc_info:
        sweeps.validate_spec(spec, fake_parent)
    assert exc_info.value.code == "unsupported_kind"

    # Run a valid sweep, then verify inspect_sweep rejects both a tampered forbidden category
    # in inputs/sweep.json and an unsupported parent kind returned by baseline inspection.
    report = _run(tmp_path, store, base_dir, spec, name="sweep-valid")
    assert report["status"] == "complete"
    out = tmp_path / "sweep-valid"

    tampered_cat_dir = tmp_path / "sweep-tampered-cat"
    shutil.copytree(out, tampered_cat_dir)
    bad_captured = decode((tampered_cat_dir / "inputs/sweep.json").read_bytes())
    bad_captured["category"] = "component_property"
    (tampered_cat_dir / "inputs/sweep.json").write_bytes(encode(bad_captured))
    (tampered_cat_dir / "integrity.json").write_bytes(encode({"files": sweeps._inventory(tampered_cat_dir)}))
    with pytest.raises(RevisionError) as exc_cat:
        sweeps.inspect_sweep(tampered_cat_dir)
    assert exc_cat.value.code == "unsupported_change"

    orig_inspect = model_runs.inspect_run

    def fake_inspect(path, *, expected_reference=None):
        run, rev, summary, rep = orig_inspect(path, expected_reference=expected_reference)
        if Path(path) == out / "baseline":
            rev = deepcopy(rev)
            rev["kind"] = "grounded_conducting_plane"
        return run, rev, summary, rep

    monkeypatch.setattr(model_runs, "inspect_run", fake_inspect)
    with pytest.raises(RevisionError) as exc_kind:
        sweeps.inspect_sweep(out)
    assert exc_kind.value.code == "unsupported_kind"


def test_preflight_rejects_gauge_properties_and_wrong_categories_without_mutation(tmp_path):
    """Forbidden gauge properties (uniform.origin_m, line.reference_radius_m) and wrong categories fail preflight."""
    doc = {
        "model_version": 1,
        "kind": "lorentz_motion",
        "magnetic_sources": [
            {"id": "b_uni", "type": "uniform_magnetic_field", "B_T": [0.0, 0.0, 1.0]}
        ],
        "electric_sources": [
            {"id": "e_uni", "type": "uniform", "field_N_C": [0.0, 1.0, 0.0], "origin_m": [0.0, 0.0, 0.0]},
            {
                "id": "e_line",
                "type": "line",
                "charge_per_m_C_m": 1e-11,
                "center_m": [0.0, 5.0, 0.0],
                "direction": [0.0, 0.0, 1.0],
                "reference_radius_m": 1.0,
            },
        ],
        "particles": [
            {
                "id": "ion",
                "mass_kg": 1.0,
                "charge_C": 1.0,
                "position_m": [0.0, 0.0, 0.0],
                "velocity_m_s": [1.0, 0.0, 0.0],
            }
        ],
        "time": {"duration_s": 0.2, "samples": 5},
    }
    obs = [{"id": "r_end", "type": "trajectory_sample", "particle_id": "ion", "quantity": "position", "sample_index": 4}]
    store, ref, base_dir = _setup_lorentz_sweep_fixture(tmp_path, doc, obs)
    before_store = _inventory(store.path)

    bad_cases = [
        # Electric uniform origin_m gauge shift forbidden.
        ("e_uni", "source", "component_property", "origin_m", [0.0, 0.0, 0.0], [[1.0, 0.0, 0.0]]),
        # Electric line reference_radius_m gauge shift forbidden.
        ("e_line", "source", "component_property", "reference_radius_m", 1.0, [2.0]),
        # Wrong category for B_T (requires external_input).
        ("b_uni", "source", "component_property", "B_T", [0.0, 0.0, 1.0], [[0.0, 0.0, 2.0]]),
        # Wrong category for velocity_m_s (requires initial_condition).
        ("ion", "particle", "component_property", "velocity_m_s", [1.0, 0.0, 0.0], [[2.0, 0.0, 0.0]]),
        # Uneditable type field.
        ("b_uni", "source", "component_property", "type", "uniform_magnetic_field", ["infinite_straight_wire"]),
    ]
    for idx, (target, role, category, prop, expected, values) in enumerate(bad_cases):
        spec = {
            "sweep_version": 1,
            "id": f"bad-{idx}",
            "parent": ref,
            "target_id": target,
            "expected_role": role,
            "category": category,
            "property": prop,
            "expected_value": expected,
            "values": values,
            "scenario_intent": "teacher_hypothesis",
            "provenance": _origin("Preflight refusal test"),
        }
        out = tmp_path / f"bad-out-{idx}"
        with pytest.raises(RevisionError) as exc_info:
            sweeps.run_sweep(
                _write(tmp_path / f"bad-spec-{idx}.json", spec),
                store_path=store.path,
                using=base_dir,
                output=out,
            )
        assert exc_info.value.code == "unsupported_change"
        assert not out.exists()
        assert _inventory(store.path) == before_store


def test_lorentz_sweep_retains_stale_computed_dependency_as_partial(tmp_path):
    """Sweeping an input that invalidates a computed_result receipt rejects the child run honestly."""
    doc = {
        "model_version": 1,
        "kind": "lorentz_motion",
        "magnetic_sources": [
            {"id": "b_sel", "type": "uniform_magnetic_field", "B_T": [0.0, 0.0, 1.0]}
        ],
        "electric_sources": [
            {"id": "e_sel", "type": "uniform", "field_N_C": [0.0, 2.0, 0.0], "origin_m": [0.0, 0.0, 0.0]}
        ],
        "particles": [
            {
                "id": "beam",
                "mass_kg": 1.0,
                "charge_C": 1.0,
                "position_m": [0.0, 0.0, 0.0],
                "velocity_m_s": [2.0, 0.0, 0.0],
            }
        ],
        "time": {"duration_s": 0.2, "samples": 5},
    }
    computed = [
        {
            "target_id": "beam",
            "property": "velocity_m_s",
            "provenance": {
                "origin": "computed_result",
                "reason": "Derived selector drift speed v = E/B",
                "evidence": "Analytic velocity selector relation",
            },
            "receipt": {
                "computation_id": "drift-speed-v1",
                "method": "vx = Ey / Bz",
                "unit": "m/s",
                "inputs": [
                    {"target_id": "b_sel", "property": "B_T", "value": [0.0, 0.0, 1.0]},
                    {"target_id": "e_sel", "property": "field_N_C", "value": [0.0, 2.0, 0.0]},
                ],
                "output": {"target_id": "beam", "property": "velocity_m_s", "value": [2.0, 0.0, 0.0]},
                "check": {
                    "passed": True,
                    "method": "exact ratio 2.0 / 1.0",
                    "evidence": "test fixture check",
                },
            },
        }
    ]
    obs = [{"id": "r_end", "type": "trajectory_sample", "particle_id": "beam", "quantity": "position", "sample_index": 4}]
    store, ref, base_dir = _setup_lorentz_sweep_fixture(tmp_path, doc, obs, computed_inputs=computed)
    spec = {
        "sweep_version": 1,
        "id": "stale-b",
        "parent": ref,
        "target_id": "b_sel",
        "expected_role": "source",
        "category": "external_input",
        "property": "B_T",
        "expected_value": [0.0, 0.0, 1.0],
        "values": [[0.0, 0.0, 2.0]],
        "scenario_intent": "teacher_hypothesis",
        "provenance": _origin("Trigger stale dependency on derived drift velocity"),
    }
    spec_path = _write(tmp_path / "stale.spec.json", spec)
    out = tmp_path / "sweep-stale"
    code = sweeps.main(["run", str(spec_path), "--store", str(store.path), "--using", str(base_dir), "--output", str(out)])
    assert code == 1
    report = sweeps.inspect_sweep(out)
    assert report["status"] == "partial"
    assert report["members"][0]["decision"] == "accepted"
    assert report["members"][0]["status"] == "partial"
    child_summary = decode((out / report["members"][0]["run_path"] / "summary.json").read_bytes())
    assert child_summary["status"] == "rejected"
    assert child_summary["code"] == "stale_computation"


def test_magnetic_sweep_comparison_overflow_stays_partial_and_inspectable(tmp_path):
    """F09: Finite B=[-1e308,0,0] swept to [+1e308,0,0] produces numerical_range_error -> partial."""
    probes = [{"id": "p0", "position_m": [0.0, 0.0, 0.0]}]
    doc = {
        "model_version": 1,
        "kind": "static_magnetic_field",
        "sources": [{"id": "b_huge", "type": "uniform_magnetic_field", "B_T": [-1e308, 0.0, 0.0]}],
        "probes": probes,
    }
    store, ref, base_dir = _setup_magnetic_sweep_fixture(tmp_path, doc, probes)
    spec = {
        "sweep_version": 1,
        "id": "overflow-b",
        "parent": ref,
        "target_id": "b_huge",
        "expected_role": "source",
        "category": "external_input",
        "property": "B_T",
        "expected_value": [-1e308, 0.0, 0.0],
        "values": [[1e308, 0.0, 0.0], [-0.5e308, 0.0, 0.0]],
        "scenario_intent": "illustrative_exploration",
        "provenance": _origin("Exercise finite subtraction overflow alongside representable sibling"),
    }
    spec_path = _write(tmp_path / "ovf.spec.json", spec)
    out = tmp_path / "sweep-ovf"
    code = sweeps.main(["run", str(spec_path), "--store", str(store.path), "--using", str(base_dir), "--output", str(out)])
    assert code == 1
    report = sweeps.inspect_sweep(out)
    assert report["status"] == "partial"
    assert [m["status"] for m in report["members"]] == ["partial", "complete"]
    cmp0 = decode((out / report["members"][0]["comparison_path"]).read_bytes())
    assert cmp0["status"] == "partial"
    assert cmp0["measurements"][0]["comparison"] == "numerical_range_error"
    assert cmp0["measurements"][0]["difference"] is None
    # Inspect CLI also returns 1 for partial sweeps.
    assert sweeps.main(["inspect", str(out)]) == 1


def test_lorentz_sweep_partial_singularity_member_and_tamper_detection(tmp_path):
    """Launching a swept Lorentz particle onto an electric point singularity yields partial; tampering is caught."""
    doc = {
        "model_version": 1,
        "kind": "lorentz_motion",
        "magnetic_sources": [
            {"id": "b_uni", "type": "uniform_magnetic_field", "B_T": [0.0, 0.0, 0.5]}
        ],
        "electric_sources": [
            {"id": "q_pt", "type": "point", "charge_C": 1e-9, "center_m": [0.0, 0.0, 0.0]}
        ],
        "particles": [
            {
                "id": "ion",
                "mass_kg": 1e-5,
                "charge_C": 1e-6,
                "position_m": [1.0, 0.0, 0.0],
                "velocity_m_s": [0.0, 0.1, 0.0],
            }
        ],
        "time": {"duration_s": 0.2, "samples": 5},
    }
    obs = [{"id": "r_end", "type": "trajectory_sample", "particle_id": "ion", "quantity": "position", "sample_index": 4}]
    store, ref, base_dir = _setup_lorentz_sweep_fixture(tmp_path, doc, obs)
    before_base = _inventory(base_dir)
    spec = {
        "sweep_version": 1,
        "id": "lor-sing",
        "parent": ref,
        "target_id": "ion",
        "expected_role": "particle",
        "category": "initial_condition",
        "property": "position_m",
        "expected_value": [1.0, 0.0, 0.0],
        "values": [[0.0, 0.0, 0.0], [1.2, 0.0, 0.0]],
        "scenario_intent": "teacher_hypothesis",
        "provenance": _origin("Test singular launch alongside valid sibling"),
    }
    report = _run(tmp_path, store, base_dir, spec, name="sweep-sing")
    assert report["status"] == "partial"
    assert [m["status"] for m in report["members"]] == ["partial", "complete"]
    assert _inventory(base_dir) == before_base
    assert sweeps.inspect_sweep(tmp_path / "sweep-sing") == report

    # Tamper with member-02 comparison and re-seal integrity.json -> inspect_sweep must reject.
    out = tmp_path / "sweep-sing"
    cmp_path = out / report["members"][1]["comparison_path"]
    tampered = decode(cmp_path.read_bytes())
    tampered["measurements"][0]["difference"] = [999.0, 999.0, 999.0]
    cmp_path.write_bytes(encode(tampered))
    (out / "integrity.json").write_bytes(encode({"files": sweeps._inventory(out)}))
    with pytest.raises(RevisionError, match="disagrees"):
        sweeps.inspect_sweep(out)


def test_capabilities_sweep_surface_is_implementation_bound_and_matches_runtime(tmp_path):
    """Capabilities sweep kinds & properties match sweeps.SUPPORTED_KINDS and runtime validate_spec."""
    caps = get_capabilities()
    nm = caps["named_model_workflow"]
    assert nm["sweep_kinds"] == list(sweeps.SUPPORTED_KINDS) == [
        "electric",
        "gravity",
        "static_magnetic_field",
        "static_electromagnetic_field",
        "lorentz_motion",
    ]
    assert nm["scenario_comparison_and_ensemble_kinds"] == ["electric", "gravity"]
    assert "sweeps_and_ensembles_kinds" not in nm

    # Check static_magnetic_field advertised properties against runtime validate_spec.
    mag_doc = {
        "model_version": 1,
        "kind": "static_magnetic_field",
        "sources": [
            {"id": "s_uni", "type": "uniform_magnetic_field", "B_T": [0.0, 0.0, 1.0]},
            {"id": "s_wire", "type": "infinite_straight_wire", "origin_m": [0.0, 0.0, 0.0], "axis_direction": [0.0, 0.0, 1.0], "current_A": 1.0},
            {"id": "s_seg", "type": "finite_straight_wire_segment", "start_m": [0.0, 0.0, 0.0], "end_m": [0.0, 0.0, 1.0], "current_A": 1.0},
            {"id": "s_loop", "type": "circular_current_loop", "center_m": [0.0, 0.0, 0.0], "normal": [0.0, 0.0, 1.0], "radius_m": 1.0, "current_A": 1.0},
        ],
        "probes": [{"id": "p0", "position_m": [2.0, 0.0, 0.0]}],
    }
    mag_dir = tmp_path / "mag"
    mag_dir.mkdir()
    mag_store, mag_ref, _ = _setup_magnetic_sweep_fixture(mag_dir, mag_doc, mag_doc["probes"])
    mag_parent, _ = mag_store.read(mag_ref)
    mag_id_by_type = {s["type"]: s["id"] for s in mag_doc["sources"]}
    for stype, cat_map in nm["static_magnetic_field"]["sweeps"]["source"].items():
        sid = mag_id_by_type[stype]
        for category, props in cat_map.items():
            for prop in props:
                actual = mag_parent["entities"][sid]["properties"][prop]
                new_val = [x + 1.0 for x in actual] if isinstance(actual, list) else actual + 1.0
                sweeps.validate_spec(
                    {
                        "sweep_version": 1,
                        "id": "cap-check",
                        "parent": mag_ref,
                        "target_id": sid,
                        "expected_role": "source",
                        "category": category,
                        "property": prop,
                        "expected_value": actual,
                        "values": [new_val],
                        "scenario_intent": "illustrative_exploration",
                        "provenance": _origin(),
                    },
                    mag_parent,
                )

    # Check lorentz_motion advertised properties against runtime validate_spec
    # (and verify forbidden gauge properties are omitted).
    lor_sweeps = nm["lorentz_motion"]["sweeps"]
    assert "origin_m" not in lor_sweeps["electric_source"]["uniform"].get("component_property", [])
    assert "reference_radius_m" not in lor_sweeps["electric_source"]["line"].get("component_property", [])
    assert "origin_m" in lor_sweeps["magnetic_source"]["infinite_straight_wire"]["component_property"]
    assert lor_sweeps["particle"] == {
        "component_property": ["charge_C", "mass_kg"],
        "initial_condition": ["position_m", "velocity_m_s"],
    }
    lor_doc = {
        "model_version": 1,
        "kind": "lorentz_motion",
        "magnetic_sources": [
            {"id": "m_uni", "type": "uniform_magnetic_field", "B_T": [0.0, 0.0, 1.0]},
            {"id": "m_wire", "type": "infinite_straight_wire", "origin_m": [0.0, 5.0, 0.0], "axis_direction": [0.0, 0.0, 1.0], "current_A": 1.0},
            {"id": "m_seg", "type": "finite_straight_wire_segment", "start_m": [0.0, 6.0, 0.0], "end_m": [0.0, 6.0, 1.0], "current_A": 1.0},
            {"id": "m_loop", "type": "circular_current_loop", "center_m": [0.0, 7.0, 0.0], "normal": [0.0, 0.0, 1.0], "radius_m": 1.0, "current_A": 1.0},
        ],
        "electric_sources": [
            {"id": "e_uni", "type": "uniform", "field_N_C": [0.0, 0.1, 0.0], "origin_m": [0.0, 0.0, 0.0]},
            {"id": "e_pt", "type": "point", "charge_C": 1e-12, "center_m": [0.0, -5.0, 0.0]},
            {"id": "e_sph", "type": "solid_sphere", "charge_C": 1e-12, "radius_m": 0.5, "center_m": [0.0, -7.0, 0.0]},
            {"id": "e_line", "type": "line", "charge_per_m_C_m": 1e-12, "center_m": [0.0, -9.0, 0.0], "direction": [0.0, 0.0, 1.0], "reference_radius_m": 1.0},
        ],
        "particles": [
            {"id": "ion", "mass_kg": 1.0, "charge_C": 1.0, "position_m": [0.0, 0.0, 0.0], "velocity_m_s": [1.0, 0.0, 0.0]}
        ],
        "time": {"duration_s": 0.1, "samples": 3},
    }
    lor_dir = tmp_path / "lor"
    lor_dir.mkdir()
    lor_obs = [{"id": "r0", "type": "trajectory_sample", "particle_id": "ion", "quantity": "position", "sample_index": 2}]
    lor_store, lor_ref, _ = _setup_lorentz_sweep_fixture(lor_dir, lor_doc, lor_obs)
    lor_parent, _ = lor_store.read(lor_ref)
    lor_mag_by_type = {s["type"]: s["id"] for s in lor_doc["magnetic_sources"]}
    lor_elec_by_type = {s["type"]: s["id"] for s in lor_doc["electric_sources"]}
    for group_key, id_map in (("magnetic_source", lor_mag_by_type), ("electric_source", lor_elec_by_type)):
        for stype, cat_map in lor_sweeps[group_key].items():
            sid = id_map[stype]
            for category, props in cat_map.items():
                for prop in props:
                    actual = lor_parent["entities"][sid]["properties"][prop]
                    new_val = [x + 1.0 for x in actual] if isinstance(actual, list) else actual + 1.0
                    sweeps.validate_spec(
                        {
                            "sweep_version": 1,
                            "id": "cap-lor",
                            "parent": lor_ref,
                            "target_id": sid,
                            "expected_role": "source",
                            "category": category,
                            "property": prop,
                            "expected_value": actual,
                            "values": [new_val],
                            "scenario_intent": "illustrative_exploration",
                            "provenance": _origin(),
                        },
                        lor_parent,
                    )
    for category, props in lor_sweeps["particle"].items():
        for prop in props:
            actual = lor_parent["entities"]["ion"]["properties"][prop]
            new_val = [x + 1.0 for x in actual] if isinstance(actual, list) else actual + 1.0
            sweeps.validate_spec(
                {
                    "sweep_version": 1,
                    "id": "cap-lor-p",
                    "parent": lor_ref,
                    "target_id": "ion",
                    "expected_role": "particle",
                    "category": category,
                    "property": prop,
                    "expected_value": actual,
                    "values": [new_val],
                    "scenario_intent": "illustrative_exploration",
                    "provenance": _origin(),
                },
                lor_parent,
            )

    # Bidirectional converse check: every non-advertised (entity, category, property) is refused.
    all_categories = ("component_property", "external_input", "initial_condition", "structural_change")
    for parent_doc, ref_doc, advertised_by_id in (
        (
            mag_parent,
            mag_ref,
            {
                mag_id_by_type[stype]: {
                    (cat, prop) for cat, props in cat_map.items() for prop in props
                }
                for stype, cat_map in nm["static_magnetic_field"]["sweeps"]["source"].items()
            },
        ),
        (
            lor_parent,
            lor_ref,
            {
                **{
                    lor_mag_by_type[stype]: {
                        (cat, prop) for cat, props in cat_map.items() for prop in props
                    }
                    for stype, cat_map in lor_sweeps["magnetic_source"].items()
                },
                **{
                    lor_elec_by_type[stype]: {
                        (cat, prop) for cat, props in cat_map.items() for prop in props
                    }
                    for stype, cat_map in lor_sweeps["electric_source"].items()
                },
                "ion": {
                    (cat, prop) for cat, props in lor_sweeps["particle"].items() for prop in props
                },
            },
        ),
    ):
        for eid, entity in parent_doc["entities"].items():
            admitted_pairs = advertised_by_id[eid]
            for prop, actual in entity["properties"].items():
                new_val = (
                    [x + 1.0 for x in actual]
                    if isinstance(actual, list)
                    else (actual + 1.0 if type(actual) in (int, float) else "other")
                )
                for category in all_categories:
                    if (category, prop) in admitted_pairs:
                        continue
                    with pytest.raises((RevisionError, ValueError)):
                        sweeps.validate_spec(
                            {
                                "sweep_version": 1,
                                "id": "cap-neg",
                                "parent": ref_doc,
                                "target_id": eid,
                                "expected_role": entity["role"],
                                "category": category,
                                "property": prop,
                                "expected_value": actual,
                                "values": [new_val],
                                "scenario_intent": "illustrative_exploration",
                                "provenance": _origin(),
                            },
                            parent_doc,
                        )


def test_lorentz_electric_field_sweep_and_energy_drift_failure_partial(tmp_path):
    """End-to-end electric field_N_C sweep matches trochoid; tight drift threshold yields partial."""
    doc = {
        "model_version": 1,
        "kind": "lorentz_motion",
        "magnetic_sources": [
            {"id": "b_uni", "type": "uniform_magnetic_field", "B_T": [0.0, 0.0, 1.0]}
        ],
        "electric_sources": [
            {"id": "e_uni", "type": "uniform", "field_N_C": [0.0, 1.0, 0.0], "origin_m": [0.0, 0.0, 0.0]}
        ],
        "particles": [
            {
                "id": "ion",
                "mass_kg": 1.0,
                "charge_C": 1.0,
                "position_m": [0.0, 0.0, 0.0],
                "velocity_m_s": [1.0, 0.0, 0.0],
            }
        ],
        "time": {"duration_s": 0.5, "samples": 11, "max_step_s": 0.05},
    }
    obs = [
        {"id": "r_end", "type": "trajectory_sample", "particle_id": "ion", "quantity": "position", "sample_index": 10},
        {"id": "te_end", "type": "trajectory_sample", "particle_id": "ion", "quantity": "total_energy", "sample_index": 10},
    ]
    ef_dir = tmp_path / "ef"
    ef_dir.mkdir()
    store, ref, base_dir = _setup_lorentz_sweep_fixture(ef_dir, doc, obs)
    spec = {
        "sweep_version": 1,
        "id": "efield",
        "parent": ref,
        "target_id": "e_uni",
        "expected_role": "source",
        "category": "external_input",
        "property": "field_N_C",
        "expected_value": [0.0, 1.0, 0.0],
        "values": [[0.0, 2.0, 0.0], [0.0, -1.0, 0.0]],
        "scenario_intent": "teacher_hypothesis",
        "provenance": _origin("Sweep uniform electric field inside crossed-field Lorentz motion"),
    }
    report = _run(tmp_path / "ef", store, base_dir, spec, name="sweep-ef")
    assert report["status"] == "complete"
    assert sweeps.inspect_sweep(tmp_path / "ef" / "sweep-ef") == report
    base_pos, _ = _independent_crossed_field_state(1.0, 1.0, 1.0, 1.0, 1.0, 0.5)
    for member in report["members"]:
        ey = member["value"][1]
        exp_pos, _ = _independent_crossed_field_state(1.0, 1.0, ey, 1.0, 1.0, 0.5)
        cmp_doc = decode((tmp_path / "ef" / "sweep-ef" / member["comparison_path"]).read_bytes())
        by_id = {row["id"]: row for row in cmp_doc["measurements"]}
        np.testing.assert_allclose(by_id["r_end"]["variant"], exp_pos, rtol=1e-8, atol=1e-8)
        np.testing.assert_allclose(by_id["r_end"]["difference"], exp_pos - base_pos, rtol=1e-8, atol=1e-8)
        np.testing.assert_allclose(by_id["te_end"]["variant"], 0.5, rtol=1e-8, atol=1e-8)

    # Energy-drift failure in a swept member: baseline is exact balanced selector (zero drift),
    # while a swept large B_T with an ultra-tight drift limit triggers numerical_checks_passed=False.
    drift_dir = tmp_path / "drift"
    drift_dir.mkdir()
    store_d, ref_d, base_d = _setup_lorentz_sweep_fixture(
        drift_dir,
        doc,
        obs,
        checks={
            "position_atol_m": 1e-6,
            "velocity_atol_m_s": 1e-6,
            "rtol": 1e-4,
            "max_normalized_energy_drift": 1e-12,
        },
    )
    spec_d = {
        "sweep_version": 1,
        "id": "drift-fail",
        "parent": ref_d,
        "target_id": "b_uni",
        "expected_role": "source",
        "category": "external_input",
        "property": "B_T",
        "expected_value": [0.0, 0.0, 1.0],
        "values": [[0.0, 0.0, 20.0]],
        "scenario_intent": "illustrative_exploration",
        "provenance": _origin("Trigger Lorentz energy-drift check failure on swept member"),
    }
    rep_d = _run(drift_dir, store_d, base_d, spec_d, name="sweep-drift")
    assert rep_d["status"] == "partial"
    assert rep_d["members"][0]["decision"] == "accepted"
    assert rep_d["members"][0]["status"] == "partial"
    assert "comparison_path" not in rep_d["members"][0]
    child_sum = decode((drift_dir / "sweep-drift" / rep_d["members"][0]["run_path"] / "summary.json").read_bytes())
    assert child_sum["numerical_checks_passed"] is False
    assert sweeps.inspect_sweep(drift_dir / "sweep-drift") == rep_d


def test_r2_inspect_sweep_blocks_rebound_swapped_substituted_and_forged_members(tmp_path):
    """Regressions for Round 1 P2-1 (Witness A/B), P2-2 (Witness C1/K2), and P3-1 (Witness F/K1)."""
    def _reseal(root: Path):
        (root / "integrity.json").write_bytes(encode({"files": sweeps._inventory(root)}))

    # --- Magnetic fixture for Witnesses A, B, C1 ---
    mag_dir = tmp_path / "mag"
    mag_dir.mkdir()
    probes_orig = [{"id": "p0", "position_m": [2.0, 0.0, 0.0]}]
    doc_mag = {
        "model_version": 1,
        "kind": "static_magnetic_field",
        "sources": [
            {
                "id": "wire_z",
                "type": "infinite_straight_wire",
                "origin_m": [0.0, 0.0, 0.0],
                "axis_direction": [0.0, 0.0, 1.0],
                "current_A": 1.0,
            }
        ],
        "probes": probes_orig,
    }
    store_m, ref_m, base_m = _setup_magnetic_sweep_fixture(mag_dir, doc_mag, probes_orig)
    spec_m = {
        "sweep_version": 1,
        "id": "bind-mag",
        "parent": ref_m,
        "target_id": "wire_z",
        "expected_role": "source",
        "category": "component_property",
        "property": "current_A",
        "expected_value": 1.0,
        "values": [2.0, 3.0],
        "scenario_intent": "teacher_hypothesis",
        "provenance": _origin("Inspect binding regressions"),
    }
    rep_m = _run(mag_dir, store_m, base_m, spec_m, name="sweep-mag")
    assert rep_m["status"] == "complete"
    orig_mag_sweep = mag_dir / "sweep-mag"

    # Witness A: re-bind member-01 to baseline (zero delta) and re-seal.
    wit_a = tmp_path / "wit-a"
    shutil.copytree(orig_mag_sweep, wit_a)
    dec_a = decode((wit_a / "member-01/decision.json").read_bytes())
    dec_a["reference"] = rep_m["parent"]
    (wit_a / "member-01/decision.json").write_bytes(encode(dec_a))
    (wit_a / "member-01/reference.json").write_bytes(encode(rep_m["parent"]))
    zero_cmp = model_runs.compare_runs(wit_a / "baseline", wit_a / "baseline")
    (wit_a / "member-01/comparison.json").write_bytes(encode(zero_cmp))
    sum_a = decode((wit_a / "summary.json").read_bytes())
    sum_a["members"][0]["reference"] = rep_m["parent"]
    sum_a["members"][0]["run_path"] = "baseline"
    (wit_a / "summary.json").write_bytes(encode(sum_a))
    _reseal(wit_a)
    with pytest.raises(RevisionError, match="disagrees with derived revision|must bind"):
        sweeps.inspect_sweep(wit_a)

    # Witness B: swap member-01 and member-02 references, run_paths, and comparisons and re-seal.
    wit_b = tmp_path / "wit-b"
    shutil.copytree(orig_mag_sweep, wit_b)
    d1 = decode((wit_b / "member-01/decision.json").read_bytes())
    d2 = decode((wit_b / "member-02/decision.json").read_bytes())
    d1["reference"], d2["reference"] = d2["reference"], d1["reference"]
    (wit_b / "member-01/decision.json").write_bytes(encode(d1))
    (wit_b / "member-02/decision.json").write_bytes(encode(d2))
    (wit_b / "member-01/reference.json").write_bytes(encode(d1["reference"]))
    (wit_b / "member-02/reference.json").write_bytes(encode(d2["reference"]))
    sum_b = decode((wit_b / "summary.json").read_bytes())
    sum_b["members"][0]["reference"], sum_b["members"][1]["reference"] = (
        sum_b["members"][1]["reference"],
        sum_b["members"][0]["reference"],
    )
    sum_b["members"][0]["run_path"], sum_b["members"][1]["run_path"] = (
        sum_b["members"][1]["run_path"],
        sum_b["members"][0]["run_path"],
    )
    sum_b["members"][0]["comparison_path"], sum_b["members"][1]["comparison_path"] = (
        sum_b["members"][1]["comparison_path"],
        sum_b["members"][0]["comparison_path"],
    )
    (wit_b / "summary.json").write_bytes(encode(sum_b))
    _reseal(wit_b)
    with pytest.raises(RevisionError, match="disagrees with derived revision|must bind"):
        sweeps.inspect_sweep(wit_b)

    # Witness C1: substitute probe [99, 0, 0] runs while inputs/investigation.json claims [2, 0, 0].
    wit_c1 = tmp_path / "wit-c1"
    shutil.copytree(orig_mag_sweep, wit_c1)
    alt_inv = _write(
        tmp_path / "alt-inv.json",
        {
            "investigation_version": 1,
            "id": "mag-inv",
            "model_id": ref_m["model_id"],
            "observations": [{"id": "p0", "type": "magnetic_field", "position_m": [99.0, 0.0, 0.0]}],
        },
    )
    alt_runs = tmp_path / "alt-mag-runs"
    alt_runs.mkdir()
    model_runs.execute(
        store_m.path,
        wit_c1 / "parent.reference.json",
        alt_inv,
        wit_c1 / "inputs/analysis.json",
        wit_c1 / "inputs/presentation.json",
        alt_runs / "baseline",
        run_id=sweeps._member_id("bind-mag", 0),
    )
    shutil.rmtree(wit_c1 / "baseline")
    shutil.copytree(alt_runs / "baseline", wit_c1 / "baseline")
    for idx in (1, 2):
        mdir = wit_c1 / f"member-{idx:02d}"
        alt_child = alt_runs / f"member-{idx:02d}"
        model_runs.execute(
            store_m.path,
            mdir / "reference.json",
            alt_inv,
            wit_c1 / "inputs/analysis.json",
            wit_c1 / "inputs/presentation.json",
            alt_child,
            run_id=sweeps._member_id("bind-mag", idx),
        )
        shutil.rmtree(mdir / "run")
        shutil.copytree(alt_child, mdir / "run")
        (mdir / "comparison.json").write_bytes(encode(model_runs.compare_runs(wit_c1 / "baseline", mdir / "run")))
    _reseal(wit_c1)
    with pytest.raises(RevisionError, match="disagrees with captured sweep inputs"):
        sweeps.inspect_sweep(wit_c1)

    # --- Lorentz fixture for Witness K2 (substituted analysis settings) ---
    lor_dir = tmp_path / "lor"
    lor_dir.mkdir()
    doc_lor = {
        "model_version": 1,
        "kind": "lorentz_motion",
        "magnetic_sources": [{"id": "b_uni", "type": "uniform_magnetic_field", "B_T": [0.0, 0.0, 1.0]}],
        "electric_sources": [],
        "particles": [
            {"id": "ion", "mass_kg": 1.0, "charge_C": 1.0, "position_m": [0.0, 0.0, 0.0], "velocity_m_s": [1.0, 0.0, 0.0]}
        ],
        "time": {"duration_s": 0.5, "samples": 5},
    }
    obs_lor = [{"id": "r_end", "type": "trajectory_sample", "particle_id": "ion", "quantity": "position", "sample_index": 4}]
    store_l, ref_l, base_l = _setup_lorentz_sweep_fixture(lor_dir, doc_lor, obs_lor)
    spec_l = {
        "sweep_version": 1,
        "id": "bind-lor",
        "parent": ref_l,
        "target_id": "b_uni",
        "expected_role": "source",
        "category": "external_input",
        "property": "B_T",
        "expected_value": [0.0, 0.0, 1.0],
        "values": [[0.0, 0.0, 2.0]],
        "scenario_intent": "teacher_hypothesis",
        "provenance": _origin("Inspect Lorentz analysis binding regression"),
    }
    rep_l = _run(lor_dir, store_l, base_l, spec_l, name="sweep-lor")
    assert rep_l["status"] == "complete"
    wit_k2 = tmp_path / "wit-k2"
    shutil.copytree(lor_dir / "sweep-lor", wit_k2)
    loose_ana = _write(
        tmp_path / "loose-ana.json",
        {
            "analysis_version": 1,
            "id": "lor-ana",
            "mode": "trajectory",
            "duration_s": 0.01,
            "samples": 5,
            "checks": {
                "position_atol_m": 1e-2,
                "velocity_atol_m_s": 1e-2,
                "rtol": 1e-2,
                "max_normalized_energy_drift": 1e2,
            },
        },
    )
    alt_l = tmp_path / "alt-lor-runs"
    alt_l.mkdir()
    model_runs.execute(
        store_l.path,
        wit_k2 / "parent.reference.json",
        wit_k2 / "inputs/investigation.json",
        loose_ana,
        wit_k2 / "inputs/presentation.json",
        alt_l / "baseline",
        run_id=sweeps._member_id("bind-lor", 0),
    )
    model_runs.execute(
        store_l.path,
        wit_k2 / "member-01/reference.json",
        wit_k2 / "inputs/investigation.json",
        loose_ana,
        wit_k2 / "inputs/presentation.json",
        alt_l / "member-01",
        run_id=sweeps._member_id("bind-lor", 1),
    )
    shutil.rmtree(wit_k2 / "baseline")
    shutil.copytree(alt_l / "baseline", wit_k2 / "baseline")
    shutil.rmtree(wit_k2 / "member-01/run")
    shutil.copytree(alt_l / "member-01", wit_k2 / "member-01/run")
    (wit_k2 / "member-01/comparison.json").write_bytes(
        encode(model_runs.compare_runs(wit_k2 / "baseline", wit_k2 / "member-01/run"))
    )
    _reseal(wit_k2)
    with pytest.raises(RevisionError, match="disagrees with captured sweep inputs"):
        sweeps.inspect_sweep(wit_k2)

    # --- Witness F: forged decision status "bogus" on a rejected member ---
    rej_dir = tmp_path / "rej"
    rej_dir.mkdir()
    doc_rej = {
        "model_version": 1,
        "kind": "static_magnetic_field",
        "sources": [
            {"id": "loop_xy", "type": "circular_current_loop", "center_m": [0.0, 0.0, 0.0], "normal": [0.0, 0.0, 1.0], "radius_m": 0.5, "current_A": 1.0}
        ],
        "probes": [{"id": "p0", "position_m": [2.0, 0.0, 0.0]}],
    }
    store_r, ref_r, base_r = _setup_magnetic_sweep_fixture(rej_dir, doc_rej, doc_rej["probes"])
    rep_r = _run(
        rej_dir,
        store_r,
        base_r,
        {
            "sweep_version": 1,
            "id": "rej-forged",
            "parent": ref_r,
            "target_id": "loop_xy",
            "expected_role": "source",
            "category": "component_property",
            "property": "radius_m",
            "expected_value": 0.5,
            "values": [0.0],
            "scenario_intent": "teacher_hypothesis",
            "provenance": _origin("Rejected member decision forgery test"),
        },
        name="sweep-rej",
    )
    assert rep_r["members"][0]["status"] == "rejected"
    wit_f = tmp_path / "wit-f"
    shutil.copytree(rej_dir / "sweep-rej", wit_f)
    dec_f = decode((wit_f / "member-01/decision.json").read_bytes())
    dec_f["status"] = "bogus"
    (wit_f / "member-01/decision.json").write_bytes(encode(dec_f))
    sum_f = decode((wit_f / "summary.json").read_bytes())
    sum_f["members"][0]["decision"] = "bogus"
    (wit_f / "summary.json").write_bytes(encode(sum_f))
    _reseal(wit_f)
    with pytest.raises(RevisionError, match="inconsistent summary or decision"):
        sweeps.inspect_sweep(wit_f)

    # --- Witness K1: forged comparison_path on an incomplete member ---
    inc_dir = tmp_path / "inc"
    inc_dir.mkdir()
    store_i, ref_i, base_i = _setup_magnetic_sweep_fixture(inc_dir, doc_mag, probes_orig)
    rep_i = _run(
        inc_dir,
        store_i,
        base_i,
        {
            "sweep_version": 1,
            "id": "inc-cmp",
            "parent": ref_i,
            "target_id": "wire_z",
            "expected_role": "source",
            "category": "component_property",
            "property": "origin_m",
            "expected_value": [0.0, 0.0, 0.0],
            "values": [[2.0, 0.0, 0.0]],
            "scenario_intent": "teacher_hypothesis",
            "provenance": _origin("Incomplete member comparison_path forgery test"),
        },
        name="sweep-inc",
    )
    assert rep_i["members"][0]["status"] == "partial"
    wit_k1 = tmp_path / "wit-k1"
    shutil.copytree(inc_dir / "sweep-inc", wit_k1)
    sum_k1 = decode((wit_k1 / "summary.json").read_bytes())
    sum_k1["members"][0]["comparison_path"] = "nonexistent.json"
    (wit_k1 / "summary.json").write_bytes(encode(sum_k1))
    _reseal(wit_k1)
    with pytest.raises(RevisionError, match="no comparison"):
        sweeps.inspect_sweep(wit_k1)


def test_sweeps_cli_exit_codes_for_magnetic_and_lorentz(tmp_path, capsys):
    """CLI exits 0 for complete sweep, 2 for preflight refusal (without mutating store)."""
    probes = [{"id": "p0", "position_m": [1.0, 0.0, 0.0]}]
    doc = {
        "model_version": 1,
        "kind": "static_magnetic_field",
        "sources": [{"id": "b0", "type": "uniform_magnetic_field", "B_T": [0.0, 0.0, 1.0]}],
        "probes": probes,
    }
    store, ref, base_dir = _setup_magnetic_sweep_fixture(tmp_path, doc, probes)
    good_spec = _write(
        tmp_path / "good.spec.json",
        {
            "sweep_version": 1,
            "id": "cli-ok",
            "parent": ref,
            "target_id": "b0",
            "expected_role": "source",
            "category": "external_input",
            "property": "B_T",
            "expected_value": [0.0, 0.0, 1.0],
            "values": [[0.0, 0.0, 2.0]],
            "scenario_intent": "illustrative_exploration",
            "provenance": _origin("CLI complete sweep test"),
        },
    )
    out_ok = tmp_path / "cli-out-ok"
    assert sweeps.main(["run", str(good_spec), "--store", str(store.path), "--using", str(base_dir), "--output", str(out_ok)]) == 0
    assert sweeps.main(["inspect", str(out_ok)]) == 0

    bad_spec = _write(
        tmp_path / "bad.spec.json",
        {
            "sweep_version": 1,
            "id": "cli-bad",
            "parent": ref,
            "target_id": "b0",
            "expected_role": "source",
            "category": "component_property",
            "property": "B_T",
            "expected_value": [0.0, 0.0, 1.0],
            "values": [[0.0, 0.0, 2.0]],
            "scenario_intent": "illustrative_exploration",
            "provenance": _origin("CLI preflight bad category"),
        },
    )
    out_bad = tmp_path / "cli-out-bad"
    assert sweeps.main(["run", str(bad_spec), "--store", str(store.path), "--using", str(base_dir), "--output", str(out_bad)]) == 2
    assert not out_bad.exists()
    assert "not qualified" in capsys.readouterr().err

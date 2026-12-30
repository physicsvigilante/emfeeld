"""Tests for the LLM-first declarative explore facade (`emfeeld.explore`).

Covers:
  - Zero PyVista/VTK import leaks and capability catalogue binding.
  - All 5 named-model domains (electric, gravity, static_magnetic_field,
    static_electromagnetic_field, lorentz_motion) with independent closed-form
    analytic physics checks, V1/V2/V3 variant compilation, and bounded sweeps.
  - All 3 analytic conductor image domains (grounded_conducting_plane,
    conducting_sphere, conducting_cavity) with independent analytic checks.
  - Strict validation, unresolved/unsupported refusal, output safety, and
    adversarial tamper detection in `inspect_explore`.
  - CLI end-to-end exit codes (`--validate-only`, `--output`, `--inspect`).
"""
from __future__ import annotations

from copy import deepcopy
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import sys

import pytest
from scipy.constants import epsilon_0, mu_0

import emfeeld
from emfeeld import capabilities, cli, explore
from emfeeld._io import file_inventory
from emfeeld.model_revisions import RevisionError, decode, encode


def _prov(origin: str = "illustrative_choice", reason: str = "Explore test fixture") -> dict:
    return {"origin": origin, "reason": reason, "evidence": "tests/test_explore_facade.py"}


def _interp(
    statement: str = "Explore test scenario",
    *,
    unresolved: list[dict] | None = None,
    requirements: list[str] | None = None,
) -> dict:
    doc = {
        "statement": statement,
        "assumptions": ["Prescribed static sources"],
        "unresolved": [] if unresolved is None else unresolved,
        "scenario_intent": "illustrative_exploration",
    }
    if requirements is not None:
        doc["requirements"] = requirements
    return doc


def _reseal(root: Path) -> None:
    (root / "integrity.json").write_bytes(encode({"files": file_inventory(root)}))


def test_explore_imports_no_pyvista_and_matches_capabilities():
    code = (
        "import sys; "
        "import emfeeld, emfeeld.explore, emfeeld.capabilities; "
        "assert not any(m.startswith(('pyvista', 'vtk')) for m in sys.modules)"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr

    assert emfeeld.validate_explore is explore.validate_explore
    assert emfeeld.run_explore is explore.run_explore
    assert emfeeld.inspect_explore is explore.inspect_explore

    cat = capabilities.get_capabilities()
    ef = cat["explore_facade"]
    assert ef["explore_version"] == explore.EXPLORE_VERSION
    assert ef["named_model_kinds"] == list(explore.NAMED_MODEL_KINDS)
    assert ef["conductor_kinds"] == list(explore.CONDUCTOR_KINDS)


def test_explore_electric_v1_v2_v3_variants_and_sweep_analytic(tmp_path):
    q0 = 2.0e-9
    r = 2.0
    spec = {
        "explore_version": 1,
        "id": "elec-combo",
        "title": "Point charge with variants and sweep",
        "kind": "electric",
        "provenance": _prov(),
        "interpretation": _interp("Point charge electrostatics exploration"),
        "model": {
            "sources": [
                {"id": "q1", "type": "point", "center_m": [0.0, 0.0, 0.0], "charge_C": q0}
            ],
        },
        "observations": [
            {"id": "e_x", "type": "field", "position_m": [r, 0.0, 0.0]},
            {"id": "v_x", "type": "potential", "position_m": [r, 0.0, 0.0]},
        ],
        "variants": [
            {
                "id": "double_q",
                "scenario_intent": "teacher_hypothesis",
                "changes": [
                    {
                        "operation": "replace_property",
                        "category": "component_property",
                        "target_id": "q1",
                        "expected_role": "source",
                        "property": "charge_C",
                        "value": 2.0 * q0,
                    }
                ],
            },
            {
                "id": "add_dipole_partner",
                "scenario_intent": "teacher_hypothesis",
                "changes": [
                    {
                        "operation": "add_source",
                        "category": "structural_change",
                        "target_id": "q2",
                        "expected_role": "source",
                        "source": {"type": "point", "center_m": [-2.0, 0.0, 0.0], "charge_C": -q0},
                    }
                ],
            },
            {
                "id": "atomic_shift_and_add",
                "scenario_intent": "teacher_hypothesis",
                "changes": [
                    {
                        "operation": "replace_property",
                        "category": "component_property",
                        "target_id": "q1",
                        "expected_role": "source",
                        "property": "charge_C",
                        "expected_value": q0,
                        "value": 3.0 * q0,
                    },
                    {
                        "operation": "add_source",
                        "category": "structural_change",
                        "target_id": "q3",
                        "expected_role": "source",
                        "source": {"type": "point", "center_m": [0.0, 0.0, 0.0], "charge_C": -q0},
                    },
                ],
            },
        ],
        "sweeps": [
            {
                "id": "q1_sweep",
                "target_id": "q1",
                "expected_role": "source",
                "category": "component_property",
                "property": "charge_C",
                "values": [1.0e-9, 4.0e-9],
                "scenario_intent": "teacher_hypothesis",
            }
        ],
    }

    val = explore.validate_explore(spec)
    assert val["valid_schema"] is True
    assert val["runnable"] is True
    assert val["variant_count"] == 3
    assert val["sweep_count"] == 1
    assert "analysis" in val["defaults_applied"]
    assert "presentation.bounds_m" in val["defaults_applied"]

    out = tmp_path / "exp-elec"
    report = explore.run_explore(spec, out)
    assert report["status"] == "complete"
    assert explore.inspect_explore(out) == report

    # Independent closed-form Coulomb checks
    k = 1.0 / (4.0 * math.pi * epsilon_0)
    by_id = {row["id"]: row for row in report["baseline"]["observations"]}
    assert math.isclose(by_id["e_x"]["value"][0], k * q0 / (r * r), rel_tol=1e-12)
    assert math.isclose(by_id["v_x"]["value"], k * q0 / r, rel_tol=1e-12)

    # Check compiled proposal versions (V1, V2, V3) and signed diffs
    vmap = {v["id"]: v for v in report["variants"]}
    assert vmap["double_q"]["proposal_version"] == 1
    assert vmap["add_dipole_partner"]["proposal_version"] == 2
    assert vmap["atomic_shift_and_add"]["proposal_version"] == 3
    # double_q: dEx = k * (+q0) / r^2
    d_ex_v1 = {m["id"]: m for m in vmap["double_q"]["measurements"]}["e_x"]["difference"][0]
    assert math.isclose(d_ex_v1, k * q0 / (r * r), rel_tol=1e-12)
    # atomic_shift_and_add: net charge goes from q0 to 3*q0 - q0 = 2*q0 -> same dEx as double_q!
    d_ex_v3 = {m["id"]: m for m in vmap["atomic_shift_and_add"]["measurements"]}["e_x"]["difference"][0]
    assert math.isclose(d_ex_v3, k * q0 / (r * r), rel_tol=1e-12)

    # Sweep member 1 (1e-9 C): dEx = k * (-1e-9) / r^2
    sw = report["sweeps"][0]
    assert sw["status"] == "complete"
    m1 = {m["id"]: m for m in sw["members"][0]["measurements"]}
    assert math.isclose(m1["e_x"]["difference"][0], -k * 1.0e-9 / (r * r), rel_tol=1e-12)


def test_explore_gravity_entity_order_override_and_rejection(tmp_path):
    spec = {
        "explore_version": 1,
        "id": "grav-struct",
        "title": "Gravity structural variant presentation check",
        "kind": "gravity",
        "provenance": _prov(),
        "interpretation": _interp("Gravitational point-mass model"),
        "model": {
            "sources": [{"id": "star", "type": "point", "center_m": [0.0, 0.0, 0.0], "mass_kg": 1.0e12}],
            "particles": [
                {"id": "probe1", "mass_kg": 1.0, "position_m": [2.0, 0.0, 0.0], "velocity_m_s": [0.0, 1.0, 0.0]}
            ],
        },
        "observations": [{"id": "g_p", "type": "field", "position_m": [2.0, 0.0, 0.0]}],
        "presentation": {
            "bounds_m": [-4.0, 4.0, -4.0, 4.0, -4.0, 4.0],
            "entity_order": ["star", "probe1"],
        },
        "variants": [
            {
                "id": "missing_pres_override",
                "scenario_intent": "teacher_hypothesis",
                "changes": [
                    {
                        "operation": "add_particle",
                        "category": "structural_change",
                        "target_id": "probe2",
                        "expected_role": "particle",
                        "particle": {"mass_kg": 2.0, "position_m": [0.0, 2.0, 0.0], "velocity_m_s": [-1.0, 0.0, 0.0]},
                    }
                ],
            },
            {
                "id": "with_pres_override",
                "scenario_intent": "teacher_hypothesis",
                "presentation": {
                    "bounds_m": [-4.0, 4.0, -4.0, 4.0, -4.0, 4.0],
                    "entity_order": ["star", "probe1", "probe3"],
                },
                "changes": [
                    {
                        "operation": "add_particle",
                        "category": "structural_change",
                        "target_id": "probe3",
                        "expected_role": "particle",
                        "particle": {"mass_kg": 2.0, "position_m": [0.0, 2.0, 0.0], "velocity_m_s": [-1.0, 0.0, 0.0]},
                    }
                ],
            },
        ],
    }
    out = tmp_path / "exp-grav"
    report = explore.run_explore(spec, out)
    # First variant incomplete (entity_order mismatch), second complete -> global partial.
    assert report["status"] == "partial"
    vmap = {v["id"]: v for v in report["variants"]}
    assert vmap["missing_pres_override"]["status"] == "incomplete"
    assert vmap["with_pres_override"]["status"] == "complete"
    assert explore.inspect_explore(out) == report


def test_explore_static_magnetic_and_static_em_analytic(tmp_path):
    # 1. Two parallel wires: B_y and force per length F/L = mu_0 I1 I2 / (2 pi d)
    mag_spec = {
        "explore_version": 1,
        "id": "parallel-wires",
        "title": "Two parallel straight wires",
        "kind": "static_magnetic_field",
        "provenance": _prov(),
        "interpretation": _interp("Parallel wires Biot-Savart and wire force per length"),
        "model": {
            "sources": [
                {
                    "id": "w1",
                    "type": "infinite_straight_wire",
                    "origin_m": [0.0, 0.0, 0.0],
                    "axis_direction": [0.0, 0.0, 1.0],
                    "current_A": 3.0,
                },
                {
                    "id": "w2",
                    "type": "infinite_straight_wire",
                    "origin_m": [1.0, 0.0, 0.0],
                    "axis_direction": [0.0, 0.0, 1.0],
                    "current_A": 5.0,
                },
            ]
        },
        "observations": [
            {"id": "b_mid", "type": "magnetic_field", "position_m": [0.5, 0.0, 0.0]},
            {"id": "f_w2", "type": "wire_force_per_length", "wire_id": "w2", "axis_distance_m": 0.0},
        ],
        "sweeps": [
            {
                "id": "w1_curr",
                "target_id": "w1",
                "expected_role": "source",
                "category": "component_property",
                "property": "current_A",
                "values": [6.0, -3.0],
                "scenario_intent": "teacher_hypothesis",
            }
        ],
    }
    mag_out = tmp_path / "exp-mag"
    mag_rep = explore.run_explore(mag_spec, mag_out)
    assert mag_rep["status"] == "complete"
    assert explore.inspect_explore(mag_out) == mag_rep
    m_obs = {row["id"]: row for row in mag_rep["baseline"]["observations"]}
    # At x=0.5: w1 (+3A at x=0) gives +y, w2 (+5A at x=1) gives -y
    expected_by = mu_0 * (3.0 - 5.0) / (2.0 * math.pi * 0.5)
    assert math.isclose(m_obs["b_mid"]["value"][1], expected_by, rel_tol=1e-12)
    # Attractive force on w2 in -x direction: -mu_0 * 3 * 5 / (2 pi * 1)
    expected_fx = -mu_0 * 15.0 / (2.0 * math.pi * 1.0)
    assert math.isclose(m_obs["f_w2"]["value"][0], expected_fx, rel_tol=1e-12)

    # 2. static_electromagnetic_field velocity selector + V3 atomic variant
    em_spec = {
        "explore_version": 1,
        "id": "em-selector",
        "title": "Crossed E and B force balance",
        "kind": "static_electromagnetic_field",
        "provenance": _prov(),
        "interpretation": _interp("Crossed E and B force cancellation"),
        "model": {
            "magnetic_sources": [{"id": "b0", "type": "uniform_magnetic_field", "B_T": [0.0, 0.0, 2.0]}],
            "electric_sources": [{"id": "e0", "type": "uniform", "field_N_C": [0.0, 6.0, 0.0], "origin_m": [0.0, 0.0, 0.0]}],
        },
        "observations": [
            {
                "id": "f_sel",
                "type": "electromagnetic_force",
                "position_m": [0.0, 0.0, 0.0],
                "charge_C": 1.0,
                "velocity_m_s": [3.0, 0.0, 0.0],
            },
            {"id": "e_field", "type": "electric_field", "position_m": [0.0, 0.0, 0.0]},
        ],
        "variants": [
            {
                "id": "double_both",
                "scenario_intent": "teacher_hypothesis",
                "changes": [
                    {
                        "operation": "replace_property",
                        "category": "external_input",
                        "target_id": "b0",
                        "expected_role": "source",
                        "property": "B_T",
                        "value": [0.0, 0.0, 4.0],
                    },
                    {
                        "operation": "replace_property",
                        "category": "external_input",
                        "target_id": "e0",
                        "expected_role": "source",
                        "property": "field_N_C",
                        "value": [0.0, 12.0, 0.0],
                    },
                ],
            }
        ],
    }
    em_out = tmp_path / "exp-em"
    em_rep = explore.run_explore(em_spec, em_out)
    assert em_rep["status"] == "complete"
    assert explore.inspect_explore(em_out) == em_rep
    e_obs = {row["id"]: row for row in em_rep["baseline"]["observations"]}
    # v x B = (3,0,0) x (0,0,2) = (0,-6,0); E = (0,+6,0) -> F = 0!
    assert all(abs(c) < 1e-12 for c in e_obs["f_sel"]["value"])
    assert e_obs["e_field"]["value"] == [0.0, 6.0, 0.0]
    # Doubling both E and B preserves zero net force (dF = 0) while dEy = +6 N/C
    v_meas = {m["id"]: m for m in em_rep["variants"][0]["measurements"]}
    assert all(abs(c) < 1e-12 for c in v_meas["f_sel"]["difference"])
    assert math.isclose(v_meas["e_field"]["difference"][1], 6.0, rel_tol=1e-12)


def test_explore_lorentz_motion_cyclotron_and_sweep(tmp_path):
    # q=1, m=1, B=(0,0,1), v0=(1,0,0) -> omega = 1 rad/s, r = 1 m
    # x(t) = sin(t), y(t) = cos(t) - 1
    dur = math.pi / 2.0
    spec = {
        "explore_version": 1,
        "id": "cyclotron-exp",
        "title": "Uniform B cyclotron quarter turn",
        "kind": "lorentz_motion",
        "provenance": _prov(),
        "interpretation": _interp("Nonrelativistic cyclotron motion"),
        "model": {
            "magnetic_sources": [{"id": "b_z", "type": "uniform_magnetic_field", "B_T": [0.0, 0.0, 1.0]}],
            "particles": [
                {
                    "id": "ion",
                    "mass_kg": 1.0,
                    "charge_C": 1.0,
                    "position_m": [0.0, 0.0, 0.0],
                    "velocity_m_s": [1.0, 0.0, 0.0],
                }
            ],
        },
        "analysis": {"mode": "trajectory", "duration_s": dur, "samples": 11},
        "observations": [
            {"id": "pos_end", "type": "trajectory_sample", "particle_id": "ion", "quantity": "position", "sample_index": 10},
            {"id": "ke_end", "type": "trajectory_sample", "particle_id": "ion", "quantity": "kinetic_energy", "sample_index": 10},
        ],
        "sweeps": [
            {
                "id": "b_sweep",
                "target_id": "b_z",
                "expected_role": "source",
                "category": "external_input",
                "property": "B_T",
                "values": [[0.0, 0.0, 2.0]],
                "scenario_intent": "teacher_hypothesis",
            }
        ],
    }
    out = tmp_path / "exp-lor"
    rep = explore.run_explore(spec, out)
    assert rep["status"] == "complete"
    assert explore.inspect_explore(out) == rep
    assert "analysis.checks" in rep["defaults_applied"]

    obs = {row["id"]: row for row in rep["baseline"]["observations"]}
    # At t = pi/2 with Bz=1: x = 1, y = -1, z = 0; KE = 0.5 J
    assert math.isclose(obs["pos_end"]["value"][0], 1.0, abs_tol=1e-8)
    assert math.isclose(obs["pos_end"]["value"][1], -1.0, abs_tol=1e-8)
    assert math.isclose(obs["ke_end"]["value"], 0.5, abs_tol=1e-10)
    # With Bz=2, omega=2, R=0.5: at t=pi/2 (half turn), x=0, y=-1 -> dx = -1, dy = 0, dKE = 0
    m = {row["id"]: row for row in rep["sweeps"][0]["members"][0]["measurements"]}
    assert math.isclose(m["pos_end"]["difference"][0], -1.0, abs_tol=1e-8)
    assert math.isclose(m["pos_end"]["difference"][1], 0.0, abs_tol=1e-8)
    assert abs(m["ke_end"]["difference"]) < 1e-10


def test_explore_all_three_conductor_kinds_analytic(tmp_path):
    # 1. Grounded plane: q at z=1 m -> F_z = -q^2 / (16 pi eps0 d^2)
    q = 2.0e-6
    d = 1.0
    plane_spec = {
        "explore_version": 1,
        "id": "plane-img",
        "title": "Charge above grounded plane",
        "kind": "grounded_conducting_plane",
        "provenance": _prov(),
        "interpretation": _interp("Method of images above grounded plane"),
        "model": {
            "plane": {"origin_m": [0.0, 0.0, 0.0], "normal": [0.0, 0.0, 1.0]},
            "free_charges": [{"id": "q1", "position_m": [0.0, 0.0, d], "charge_C": q}],
            "probes": [{"id": "p_vac", "position_m": [0.0, 0.0, 2.0]}],
            "charge_force_observations": [{"id": "f_q1", "charge_id": "q1"}],
        },
    }
    p_out = tmp_path / "exp-plane"
    p_rep = explore.run_explore(plane_spec, p_out)
    assert p_rep["status"] == "complete"
    assert explore.inspect_explore(p_out) == p_rep
    expected_fz = -(q * q) / (16.0 * math.pi * epsilon_0 * d * d)
    assert math.isclose(
        p_rep["conductor_report"]["charge_force_observations"][0]["total_force_N"][2],
        expected_fz,
        rel_tol=1e-12,
    )

    # 2. Grounded conducting sphere: V_sphere == 0 and total_surface_charge_C == -q * R / a
    R, a = 1.0, 3.0
    sphere_spec = {
        "explore_version": 1,
        "id": "sphere-img",
        "title": "Charge outside grounded sphere",
        "kind": "conducting_sphere",
        "provenance": _prov(),
        "interpretation": _interp("Kelvin images for grounded sphere"),
        "model": {
            "sphere": {"center_m": [0.0, 0.0, 0.0], "radius_m": R, "boundary": "grounded"},
            "free_charges": [{"id": "q1", "position_m": [a, 0.0, 0.0], "charge_C": q}],
            "probes": [{"id": "p_in", "position_m": [0.2, 0.0, 0.0]}],
        },
    }
    s_out = tmp_path / "exp-sphere"
    s_rep = explore.run_explore(sphere_spec, s_out)
    assert s_rep["status"] == "complete"
    assert explore.inspect_explore(s_out) == s_rep
    assert s_rep["conductor_report"]["sphere_potential_V"] == 0.0
    assert math.isclose(s_rep["conductor_report"]["total_surface_charge_C"], -q * R / a, rel_tol=1e-12)

    # 3. Grounded conducting cavity: complete shielding (outer surface charge == 0, inner == -q)
    cav_spec = {
        "explore_version": 1,
        "id": "cavity-img",
        "title": "Charge inside grounded cavity",
        "kind": "conducting_cavity",
        "provenance": _prov(),
        "interpretation": _interp("Kelvin images inside grounded cavity"),
        "model": {
            "cavity": {
                "center_m": [0.0, 0.0, 0.0],
                "inner_radius_m": 1.0,
                "outer_radius_m": 2.0,
                "boundary": "grounded",
            },
            "free_charges": [{"id": "q1", "position_m": [0.4, 0.0, 0.0], "charge_C": q}],
            "probes": [{"id": "p_ext", "position_m": [3.0, 0.0, 0.0]}],
        },
    }
    c_out = tmp_path / "exp-cavity"
    c_rep = explore.run_explore(cav_spec, c_out)
    assert c_rep["status"] == "complete"
    assert explore.inspect_explore(c_out) == c_rep
    assert math.isclose(c_rep["conductor_report"]["inner_surface_charge_C"], -q, rel_tol=1e-12)
    assert c_rep["conductor_report"]["outer_surface_charge_C"] == 0.0
    assert c_rep["conductor_report"]["probes"][0]["E_N_C"] == [0.0, 0.0, 0.0]


@pytest.mark.parametrize("bad_ver", [0, 2, 1.0, True, "1"])
def test_explore_rejects_invalid_version_and_conductor_forbidden_keys(tmp_path, bad_ver):
    spec = {
        "explore_version": bad_ver,
        "id": "bad",
        "title": "Bad",
        "kind": "electric",
        "provenance": _prov(),
        "interpretation": _interp(),
        "model": {"sources": [{"id": "q1", "type": "point", "center_m": [0, 0, 0], "charge_C": 1e-9}]},
        "observations": [{"id": "e1", "type": "field", "position_m": [1, 0, 0]}],
    }
    with pytest.raises(ValueError, match="explore_version 1"):
        explore.validate_explore(spec)

    # Conductor kind must reject variants/sweeps/observations
    bad_cond = {
        "explore_version": 1,
        "id": "bad-cond",
        "title": "Bad conductor",
        "kind": "grounded_conducting_plane",
        "provenance": _prov(),
        "interpretation": _interp(),
        "model": {
            "plane": {"origin_m": [0.0, 0.0, 0.0], "normal": [0.0, 0.0, 1.0]},
            "free_charges": [{"id": "q1", "position_m": [0.0, 0.0, 1.0], "charge_C": 1e-6}],
            "probes": [{"id": "p1", "position_m": [0.0, 0.0, 2.0]}],
        },
        "variants": [],
    }
    with pytest.raises(ValueError, match="do not accept top-level"):
        explore.validate_explore(bad_cond)


def test_explore_refuses_unresolved_facts_and_unsupported_laws(tmp_path):
    # Named model with unresolved fact
    spec_nm = {
        "explore_version": 1,
        "id": "unres-nm",
        "title": "Unresolved electric model",
        "kind": "electric",
        "provenance": _prov(),
        "interpretation": _interp(
            unresolved=[{"description": "Charge magnitude not stated", "affects": "static"}]
        ),
        "model": {"sources": [{"id": "q1", "type": "point", "center_m": [0, 0, 0], "charge_C": 1e-9}]},
        "observations": [{"id": "e1", "type": "field", "position_m": [1, 0, 0]}],
        "variants": [
            {
                "id": "v1",
                "scenario_intent": "teacher_hypothesis",
                "changes": [
                    {
                        "operation": "replace_property",
                        "category": "component_property",
                        "target_id": "q1",
                        "expected_role": "source",
                        "property": "charge_C",
                        "value": 2e-9,
                    }
                ],
            }
        ],
    }
    v = explore.validate_explore(spec_nm)
    assert v["valid_schema"] is True
    assert v["runnable"] is False
    out_nm = tmp_path / "out-unres-nm"
    rep_nm = explore.run_explore(spec_nm, out_nm)
    assert rep_nm["status"] == "rejected"
    assert rep_nm["baseline"]["status"] == "rejected"
    assert rep_nm["variants"][0]["status"] == "skipped_baseline_incomplete"
    assert not (out_nm / "variants").exists()
    assert explore.inspect_explore(out_nm) == rep_nm

    # Conductor model with unsupported requirement
    spec_cond = {
        "explore_version": 1,
        "id": "unsup-cond",
        "title": "Relativistic conductor request",
        "kind": "grounded_conducting_plane",
        "provenance": _prov(),
        "interpretation": _interp(requirements=["fixed_prescribed_sources", "relativistic_radiation"]),
        "model": {
            "plane": {"origin_m": [0.0, 0.0, 0.0], "normal": [0.0, 0.0, 1.0]},
            "free_charges": [{"id": "q1", "position_m": [0.0, 0.0, 1.0], "charge_C": 1e-6}],
            "probes": [{"id": "p1", "position_m": [0.0, 0.0, 2.0]}],
        },
    }
    vc = explore.validate_explore(spec_cond)
    assert vc["valid_schema"] is True
    assert vc["runnable"] is False
    out_c = tmp_path / "out-unsup-cond"
    rep_c = explore.run_explore(spec_cond, out_c)
    assert rep_c["status"] == "rejected"
    assert rep_c["conductor_report"] is None
    assert not (out_c / "native").exists()
    assert explore.inspect_explore(out_c) == rep_c


def test_explore_baseline_domain_error_and_output_safety(tmp_path):
    spec = {
        "explore_version": 1,
        "id": "dom-err",
        "title": "Probe directly on point charge",
        "kind": "electric",
        "provenance": _prov(),
        "interpretation": _interp(),
        "model": {"sources": [{"id": "q1", "type": "point", "center_m": [0, 0, 0], "charge_C": 1e-9}]},
        "observations": [{"id": "e_sing", "type": "field", "position_m": [0, 0, 0]}],
        "sweeps": [
            {
                "id": "sw1",
                "target_id": "q1",
                "expected_role": "source",
                "category": "component_property",
                "property": "charge_C",
                "values": [2e-9],
                "scenario_intent": "teacher_hypothesis",
            }
        ],
    }
    spec_path = tmp_path / "spec.json"
    spec_path.write_bytes(encode(spec))

    out = tmp_path / "sealed-out"
    rep = explore.run_explore(spec_path, out)
    assert rep["status"] == "partial"
    assert rep["baseline"]["observations"][0]["status"] == "domain_error"
    assert rep["sweeps"][0]["status"] == "skipped_baseline_incomplete"
    assert explore.inspect_explore(out) == rep

    # Output safety: cannot overwrite existing dir, cannot write inside sealed explore dir, cannot overwrite input
    with pytest.raises(FileExistsError):
        explore.run_explore(spec_path, out)
    with pytest.raises(ValueError, match="outside existing saved evidence"):
        explore.run_explore(spec_path, out / "nested-new")
    with pytest.raises(ValueError, match="overwrite or enclose"):
        explore.run_explore(spec_path, spec_path)


def test_inspect_explore_adversarial_tamper_detection(tmp_path):
    spec = {
        "explore_version": 1,
        "id": "tamper-test",
        "title": "Adversarial tamper test",
        "kind": "electric",
        "provenance": _prov(),
        "interpretation": _interp(),
        "model": {"sources": [{"id": "q1", "type": "point", "center_m": [0, 0, 0], "charge_C": 1e-9}]},
        "observations": [{"id": "e1", "type": "field", "position_m": [2, 0, 0]}],
        "variants": [
            {
                "id": "v1",
                "scenario_intent": "teacher_hypothesis",
                "changes": [
                    {
                        "operation": "replace_property",
                        "category": "component_property",
                        "target_id": "q1",
                        "expected_role": "source",
                        "property": "charge_C",
                        "value": 2e-9,
                    }
                ],
            },
            {
                "id": "v2",
                "scenario_intent": "teacher_hypothesis",
                "changes": [
                    {
                        "operation": "replace_property",
                        "category": "component_property",
                        "target_id": "q1",
                        "expected_role": "source",
                        "property": "charge_C",
                        "value": 3e-9,
                    }
                ],
            },
        ],
        "sweeps": [
            {
                "id": "sw1",
                "target_id": "q1",
                "expected_role": "source",
                "category": "component_property",
                "property": "charge_C",
                "values": [4e-9],
                "scenario_intent": "teacher_hypothesis",
            }
        ],
    }
    good = tmp_path / "good"
    explore.run_explore(spec, good)

    # 1. Forged explore_report.json observation value + re-sealed integrity.json
    t1 = tmp_path / "t1"
    shutil.copytree(good, t1)
    rep = decode((t1 / "explore_report.json").read_bytes())
    rep["baseline"]["observations"][0]["value"][0] = 999.0
    (t1 / "explore_report.json").write_bytes(encode(rep))
    _reseal(t1)
    with pytest.raises(RevisionError, match="disagrees with verified native runs"):
        explore.inspect_explore(t1)

    # 2. Re-bind variant v1 to baseline run + zero comparison + re-seal
    t2 = tmp_path / "t2"
    shutil.copytree(good, t2)
    root_ref = decode((t2 / "compiled/root.reference.json").read_bytes())
    dec = decode((t2 / "variants/v1/apply/decision.json").read_bytes())
    dec["reference"] = root_ref
    (t2 / "variants/v1/apply/decision.json").write_bytes(encode(dec))
    outc = decode((t2 / "variants/v1/apply/outcome.json").read_bytes())
    outc["decision"] = dec
    (t2 / "variants/v1/apply/outcome.json").write_bytes(encode(outc))
    shutil.rmtree(t2 / "variants/v1/apply/run")
    shutil.copytree(t2 / "baseline", t2 / "variants/v1/apply/run")
    _reseal(t2)
    with pytest.raises(RevisionError, match="disagrees with"):
        explore.inspect_explore(t2)

    # 3. Plant extra file in top-level explore dir + re-seal
    t3 = tmp_path / "t3"
    shutil.copytree(good, t3)
    (t3 / "stray.txt").write_text("planted", encoding="utf-8")
    _reseal(t3)
    with pytest.raises(RevisionError, match="unexpected top-level entries"):
        explore.inspect_explore(t3)

    # 4. Bool explore_version aliasing in explore_report.json + re-seal
    t4 = tmp_path / "t4"
    shutil.copytree(good, t4)
    rep4 = decode((t4 / "explore_report.json").read_bytes())
    rep4["explore_version"] = True
    (t4 / "explore_report.json").write_bytes(encode(rep4))
    _reseal(t4)
    with pytest.raises(RevisionError, match="invalid explore_version"):
        explore.inspect_explore(t4)

    # 5. Tamper conductor native/result.json + explore_report.json + re-seal
    cond_spec = {
        "explore_version": 1,
        "id": "cond-tamper",
        "title": "Conductor tamper",
        "kind": "grounded_conducting_plane",
        "provenance": _prov(),
        "interpretation": _interp(),
        "model": {
            "plane": {"origin_m": [0.0, 0.0, 0.0], "normal": [0.0, 0.0, 1.0]},
            "free_charges": [{"id": "q1", "position_m": [0.0, 0.0, 1.0], "charge_C": 1e-6}],
            "probes": [{"id": "p1", "position_m": [0.0, 0.0, 2.0]}],
        },
    }
    cg = tmp_path / "cond-good"
    explore.run_explore(cond_spec, cg)
    ct = tmp_path / "cond-tampered"
    shutil.copytree(cg, ct)
    cres = decode((ct / "native/result.json").read_bytes())
    cres["probes"][0]["E_N_C"][2] = 12345.0
    (ct / "native/result.json").write_bytes(encode(cres))
    crep = decode((ct / "explore_report.json").read_bytes())
    crep["conductor_report"] = cres
    (ct / "explore_report.json").write_bytes(encode(crep))
    _reseal(ct)
    with pytest.raises(RevisionError, match="disagrees with conductor evaluation"):
        explore.inspect_explore(ct)


    # 6. Tamper sweep inputs/investigation.json + re-seal both sweep and explore
    t6 = tmp_path / "t6"
    shutil.copytree(good, t6)
    sw_inv_path = t6 / "sweeps/sw1/inputs/investigation.json"
    sw_inv = decode(sw_inv_path.read_bytes())
    sw_inv["observations"][0]["position_m"] = [5.0, 0.0, 0.0]
    sw_inv_path.write_bytes(encode(sw_inv))
    _reseal(t6 / "sweeps/sw1")
    _reseal(t6)
    with pytest.raises(RevisionError, match="disagrees with compiled settings"):
        explore.inspect_explore(t6)

    # 7. Rejected variants (old_value_mismatch + missing target) leave no empty dirs and pass inspect_explore
    rej_spec = {
        "explore_version": 1,
        "id": "rej-vars",
        "title": "Rejected variant handling",
        "kind": "electric",
        "provenance": _prov(),
        "interpretation": _interp(),
        "model": {"sources": [{"id": "q1", "type": "point", "center_m": [0, 0, 0], "charge_C": 1e-9}]},
        "observations": [{"id": "e1", "type": "field", "position_m": [2, 0, 0]}],
        "variants": [
            {
                "id": "bad_expected",
                "scenario_intent": "teacher_hypothesis",
                "changes": [
                    {
                        "operation": "replace_property",
                        "category": "component_property",
                        "target_id": "q1",
                        "expected_role": "source",
                        "property": "charge_C",
                        "expected_value": 999.0,
                        "value": 2e-9,
                    }
                ],
            },
            {
                "id": "missing_target",
                "scenario_intent": "teacher_hypothesis",
                "changes": [
                    {
                        "operation": "replace_property",
                        "category": "component_property",
                        "target_id": "no_such_source",
                        "expected_role": "source",
                        "property": "charge_C",
                        "value": 2e-9,
                    }
                ],
            },
        ],
    }
    rej_out = tmp_path / "rej-out"
    rej_rep = explore.run_explore(rej_spec, rej_out)
    assert rej_rep["status"] == "partial"
    assert rej_rep["variants"][0]["status"] == "rejected"
    assert rej_rep["variants"][1]["status"] == "rejected"
    assert not (rej_out / "variants/missing_target").exists()
    assert explore.inspect_explore(rej_out) == rej_rep


def test_explore_cli_validate_run_and_inspect(tmp_path, capsys):
    spec = {
        "explore_version": 1,
        "id": "cli-smoke",
        "title": "CLI smoke test",
        "kind": "static_magnetic_field",
        "provenance": _prov(),
        "interpretation": _interp(),
        "model": {
            "sources": [{"id": "b0", "type": "uniform_magnetic_field", "B_T": [0.0, 0.0, 1.5]}]
        },
        "observations": [{"id": "p0", "type": "magnetic_field", "position_m": [0.0, 0.0, 0.0]}],
    }
    spec_file = tmp_path / "spec.json"
    spec_file.write_bytes(encode(spec))

    rc_val = cli.main(["explore", str(spec_file), "--validate-only"])
    assert rc_val == 0
    val_out = json.loads(capsys.readouterr().out)
    assert val_out["valid_schema"] is True and val_out["runnable"] is True

    out_dir = tmp_path / "cli-run"
    rc_run = cli.main(["explore", str(spec_file), "--output", str(out_dir)])
    assert rc_run == 0
    run_out = json.loads(capsys.readouterr().out)
    assert run_out["status"] == "complete"
    assert run_out["baseline"]["observations"][0]["value"] == [0.0, 0.0, 1.5]

    rc_insp = cli.main(["explore", "--inspect", str(out_dir)])
    assert rc_insp == 0
    insp_out = json.loads(capsys.readouterr().out)
    assert insp_out == run_out

    # Existing output -> exit 2
    rc_dup = cli.main(["explore", str(spec_file), "--output", str(out_dir)])
    assert rc_dup == 2


def test_explore_r1_fixes_gauge_partial_variant_and_defaults_parity(tmp_path):
    # P1-1: Gauge-incompatible variant comparison must downgrade variant + global status to 'partial' and CLI exit 1.
    spec = {
        "explore_version": 1,
        "id": "gauge-var",
        "title": "Gauge incompatible potential comparison",
        "kind": "electric",
        "provenance": _prov(),
        "interpretation": _interp("Point charge plus uniform field potential gauge check"),
        "model": {"sources": [{"id": "q1", "type": "point", "center_m": [0, 0, 0], "charge_C": 1e-9}]},
        "observations": [{"id": "v1", "type": "potential", "position_m": [2, 0, 0]}],
        "presentation": {"bounds_m": [-20.0, 20.0, -20.0, 20.0, -20.0, 20.0], "entity_order": ["q1"]},
        "variants": [
            {
                "id": "add_uni",
                "scenario_intent": "teacher_hypothesis",
                "presentation": {"entity_order": ["q1", "u1"]},  # P2-5: inherits top-level [-20, 20]^3
                "changes": [
                    {
                        "operation": "add_source",
                        "category": "structural_change",
                        "target_id": "u1",
                        "expected_role": "source",
                        "source": {"type": "uniform", "field_N_C": [1.0, 0.0, 0.0], "origin_m": [0.0, 0.0, 0.0]},
                    }
                ],
            }
        ],
        "sweeps": [
            {
                "id": "sw_q",
                "target_id": "q1",
                "expected_role": "source",
                "category": "component_property",
                "property": "charge_C",
                "values": [2e-9],
                "scenario_intent": "teacher_hypothesis",
            }
        ],
    }
    val = explore.validate_explore(spec)
    assert val["defaults_applied"].get("sweep_expected_values") == ["sw_q:q1.charge_C"]

    spec_path = tmp_path / "gauge.json"
    spec_path.write_bytes(encode(spec))
    out = tmp_path / "gauge-out"
    rc = cli.main(["explore", str(spec_path), "--output", str(out)])
    assert rc == 1
    rep = decode((out / "explore_report.json").read_bytes())
    assert rep["status"] == "partial"
    assert rep["variants"][0]["status"] == "partial"
    assert rep["variants"][0]["comparison_status"] == "partial"
    assert rep["variants"][0]["measurements"][0]["comparison"] == "incompatible_potential_gauge"
    # P2-5: variant presentation inherited top-level bounds [-20, 20]^3, not default [-5, 5]^3
    vpres = decode((out / "compiled/variants/add_uni_presentation.json").read_bytes())
    assert vpres["bounds_m"] == [-20.0, 20.0, -20.0, 20.0, -20.0, 20.0]
    # Nit 2: validate_explore and run_explore agree on defaults_applied
    assert rep["defaults_applied"] == val["defaults_applied"]
    assert explore.inspect_explore(out) == rep


def test_explore_r1_fixes_conductor_preflight_and_provenance(tmp_path):
    # P1-2: off-surface surface_probes and explicit null net_charge_C / net_conductor_charge_C
    # must fail validate_explore and fail run_explore WITHOUT creating output directory.
    bad_specs = [
        {
            "explore_version": 1,
            "id": "bad-plane-sp",
            "title": "Off-plane surface probe",
            "kind": "grounded_conducting_plane",
            "provenance": _prov(),
            "interpretation": _interp(),
            "model": {
                "plane": {"origin_m": [0, 0, 0], "normal": [0, 0, 1]},
                "free_charges": [{"id": "q1", "position_m": [0, 0, 1], "charge_C": 1e-6}],
                "surface_probes": [{"id": "sp1", "position_m": [0, 0, 2]}],
            },
        },
        {
            "explore_version": 1,
            "id": "bad-sphere-sp",
            "title": "Off-sphere surface probe",
            "kind": "conducting_sphere",
            "provenance": _prov(),
            "interpretation": _interp(),
            "model": {
                "sphere": {"center_m": [0, 0, 0], "radius_m": 1.0, "boundary": "grounded"},
                "free_charges": [{"id": "q1", "position_m": [3, 0, 0], "charge_C": 1e-6}],
                "surface_probes": [{"id": "sp1", "position_m": [2, 0, 0]}],
            },
        },
        {
            "explore_version": 1,
            "id": "bad-sphere-null",
            "title": "Grounded sphere with explicit null net_charge_C",
            "kind": "conducting_sphere",
            "provenance": _prov(),
            "interpretation": _interp(),
            "model": {
                "sphere": {"center_m": [0, 0, 0], "radius_m": 1.0, "boundary": "grounded", "net_charge_C": None},
                "free_charges": [{"id": "q1", "position_m": [3, 0, 0], "charge_C": 1e-6}],
                "probes": [{"id": "p1", "position_m": [2, 0, 0]}],
            },
        },
        {
            "explore_version": 1,
            "id": "bad-cavity-sp",
            "title": "Off-cavity inner surface probe",
            "kind": "conducting_cavity",
            "provenance": _prov(),
            "interpretation": _interp(),
            "model": {
                "cavity": {"center_m": [0, 0, 0], "inner_radius_m": 1.0, "outer_radius_m": 2.0, "boundary": "grounded"},
                "free_charges": [{"id": "q1", "position_m": [0.4, 0, 0], "charge_C": 1e-6}],
                "surface_probes": [{"id": "sp1", "surface": "inner", "position_m": [0.5, 0, 0]}],
            },
        },
        {
            "explore_version": 1,
            "id": "bad-cavity-null",
            "title": "Neutral cavity with explicit null net_conductor_charge_C",
            "kind": "conducting_cavity",
            "provenance": _prov(),
            "interpretation": _interp(),
            "model": {
                "cavity": {
                    "center_m": [0, 0, 0],
                    "inner_radius_m": 1.0,
                    "outer_radius_m": 2.0,
                    "boundary": "isolated_neutral",
                    "net_conductor_charge_C": None,
                },
                "free_charges": [{"id": "q1", "position_m": [0.4, 0, 0], "charge_C": 1e-6}],
                "probes": [{"id": "p1", "position_m": [3, 0, 0]}],
            },
        },
    ]
    for idx, bspec in enumerate(bad_specs):
        with pytest.raises(ValueError):
            explore.validate_explore(bspec)
        out = tmp_path / f"no-dir-{idx}"
        with pytest.raises(ValueError):
            explore.run_explore(bspec, out)
        assert not out.exists()

    # P2-4: Conductor specs must reject unknown / computed_result top-level provenance
    for bad_origin in ("unknown", "computed_result"):
        cond = {
            "explore_version": 1,
            "id": "bad-prov",
            "title": "Bad conductor provenance",
            "kind": "grounded_conducting_plane",
            "provenance": _prov(origin=bad_origin),
            "interpretation": _interp(),
            "model": {
                "plane": {"origin_m": [0, 0, 0], "normal": [0, 0, 1]},
                "free_charges": [{"id": "q1", "position_m": [0, 0, 1], "charge_C": 1e-6}],
                "probes": [{"id": "p1", "position_m": [0, 0, 2]}],
            },
        }
        with pytest.raises(ValueError, match="explicit literal origin"):
            explore.validate_explore(cond)


def test_explore_r1_fixes_blocked_spec_validates_analysis_and_observations():
    # P2-6: Blocked specs must still strictly validate analysis fields & observations.
    bad_lorentz = {
        "explore_version": 1,
        "id": "bad-blocked-lor",
        "title": "Blocked Lorentz with negative max_step_s",
        "kind": "lorentz_motion",
        "provenance": _prov(),
        "interpretation": _interp(unresolved=[{"description": "B unknown", "affects": "trajectory"}]),
        "model": {
            "magnetic_sources": [{"id": "b0", "type": "uniform_magnetic_field", "B_T": [0, 0, 1]}],
            "particles": [{"id": "ion", "mass_kg": 1.0, "charge_C": 1.0, "position_m": [0, 0, 0], "velocity_m_s": [1, 0, 0]}],
        },
        "analysis": {"mode": "trajectory", "duration_s": 1.0, "samples": 11, "max_step_s": -5.0},
        "observations": [{"id": "p1", "type": "trajectory_sample", "particle_id": "ion", "quantity": "position", "sample_index": 5}],
    }
    with pytest.raises(ValueError, match="max_step_s"):
        explore.validate_explore(bad_lorentz)

    bad_obs_blocked = {
        "explore_version": 1,
        "id": "bad-blocked-obs",
        "title": "Blocked electric with bogus observation type",
        "kind": "electric",
        "provenance": _prov(),
        "interpretation": _interp(unresolved=[{"description": "q unknown", "affects": "static"}]),
        "model": {"sources": [{"id": "q1", "type": "point", "center_m": [0, 0, 0], "charge_C": 1e-9}]},
        "observations": [{"id": "e1", "type": "bogus_obs_type", "position_m": [1, 0, 0]}],
    }
    with pytest.raises(ValueError):
        explore.validate_explore(bad_obs_blocked)


def test_explore_r1_fixes_inspect_explore_deep_tamper_hardening(tmp_path):
    # P1-3 & Nit 1: Cover all 5 semantic tamper bypass classes from PR #94 R1.
    spec = {
        "explore_version": 1,
        "id": "deep-tamper",
        "title": "Deep tamper test",
        "kind": "electric",
        "provenance": _prov(),
        "interpretation": _interp(),
        "model": {"sources": [{"id": "q1", "type": "point", "center_m": [0, 0, 0], "charge_C": 1e-9}]},
        "observations": [{"id": "e1", "type": "field", "position_m": [2, 0, 0]}],
        "variants": [
            {
                "id": "v_ok",
                "scenario_intent": "teacher_hypothesis",
                "changes": [
                    {
                        "operation": "replace_property",
                        "category": "component_property",
                        "target_id": "q1",
                        "expected_role": "source",
                        "property": "charge_C",
                        "value": 2e-9,
                    }
                ],
            },
            {
                "id": "v_rej",
                "scenario_intent": "teacher_hypothesis",
                "changes": [
                    {
                        "operation": "replace_property",
                        "category": "component_property",
                        "target_id": "q1",
                        "expected_role": "source",
                        "property": "charge_C",
                        "expected_value": 999.0,
                        "value": 2e-9,
                    }
                ],
            },
        ],
        "sweeps": [
            {
                "id": "sw1",
                "target_id": "q1",
                "expected_role": "source",
                "category": "component_property",
                "property": "charge_C",
                "values": [3e-9],
                "scenario_intent": "teacher_hypothesis",
            }
        ],
    }
    good = tmp_path / "good"
    explore.run_explore(spec, good)

    # Witness A: Forge valid baseline into "rejected"
    ta = tmp_path / "ta"
    shutil.copytree(good, ta)
    shutil.rmtree(ta / "baseline/native")
    (ta / "baseline/mapping.json").unlink()
    bsum_orig = decode((ta / "baseline/summary.json").read_bytes())
    bsum = {
        "status": "rejected",
        "execution_complete": False,
        "request_statuses": {},
        "evaluation": bsum_orig["evaluation"],
        "code": "forged",
        "reason": "FORGED",
    }
    (ta / "baseline/summary.json").write_bytes(encode(bsum))
    _reseal(ta / "baseline")
    shutil.rmtree(ta / "variants")
    shutil.rmtree(ta / "compiled/variants")
    shutil.rmtree(ta / "sweeps")
    shutil.rmtree(ta / "compiled/sweeps")
    _reseal(ta)
    with pytest.raises(RevisionError, match="passes native lowering"):
        explore.inspect_explore(ta)

    # Witness B: Flip v_rej old_value_mismatch into forged no_op
    tb = tmp_path / "tb"
    shutil.copytree(good, tb)
    from emfeeld.model_revisions import sha256 as _sha256

    for p in (
        tb / "variants/v_rej/apply/decision.json",
        tb / "store/proposals" / _sha256(b"var-v_rej") / "decision.json",
    ):
        d = decode(p.read_bytes())
        d["status"] = "no_op"
        d["reason"] = "FORGED NO_OP"
        p.write_bytes(encode(d))
    outc = decode((tb / "variants/v_rej/apply/outcome.json").read_bytes())
    outc["status"] = "no_op"
    outc["decision"]["status"] = "no_op"
    outc["decision"]["reason"] = "FORGED NO_OP"
    (tb / "variants/v_rej/apply/outcome.json").write_bytes(encode(outc))
    _reseal(tb)
    with pytest.raises(RevisionError, match="disagrees with native revision rules"):
        explore.inspect_explore(tb)

    # Witness C: Plant evil file in store/ and delete accepted revision from store/
    tc = tmp_path / "tc"
    shutil.copytree(good, tc)
    (tc / "store/evil.txt").write_text("x", encoding="utf-8")
    _reseal(tc)
    with pytest.raises(RevisionError, match="unexpected top-level entries in store"):
        explore.inspect_explore(tc)

    tc2 = tmp_path / "tc2"
    shutil.copytree(good, tc2)
    shutil.rmtree(tc2 / "store/revisions" / _sha256(b"var-v_ok"))
    _reseal(tc2)
    with pytest.raises(FileNotFoundError):
        explore.inspect_explore(tc2)

    # Witness D: Tamper apply/REPORT.md or plant file in apply/
    td = tmp_path / "td"
    shutil.copytree(good, td)
    (td / "variants/v_ok/apply/REPORT.md").write_text('{"tampered": true}\n', encoding="utf-8")
    _reseal(td)
    with pytest.raises(RevisionError, match="REPORT.md disagrees"):
        explore.inspect_explore(td)

    td2 = tmp_path / "td2"
    shutil.copytree(good, td2)
    (td2 / "variants/v_ok/apply/evil.txt").write_text("x", encoding="utf-8")
    _reseal(td2)
    with pytest.raises(RevisionError, match="apply/ has unexpected files"):
        explore.inspect_explore(td2)

    # Witness E: Downgrade valid sweep member to forged "rejected" or plant file in sweeps/sw1/
    te = tmp_path / "te"
    shutil.copytree(good, te)
    (te / "sweeps/sw1/evil.txt").write_text("x", encoding="utf-8")
    _reseal(te / "sweeps/sw1")
    _reseal(te)
    with pytest.raises(RevisionError, match="unexpected top-level entries"):
        explore.inspect_explore(te)

    te2 = tmp_path / "te2"
    shutil.copytree(good, te2)
    m_ident = "sweep-sw1-01"
    shutil.rmtree(te2 / "sweeps/sw1/member-01/run")
    (te2 / "sweeps/sw1/member-01/run.REPORT.md").unlink()
    (te2 / "sweeps/sw1/member-01/reference.json").unlink()
    (te2 / "sweeps/sw1/member-01/comparison.json").unlink()
    for p in (
        te2 / "sweeps/sw1/member-01/decision.json",
        te2 / "store/proposals" / _sha256(m_ident.encode()) / "decision.json",
    ):
        d = decode(p.read_bytes())
        d["status"] = "rejected"
        d["reference"] = None
        d["reason"] = "FORGED SWEEP REJECTION"
        p.write_bytes(encode(d))
    sw_sum = decode((te2 / "sweeps/sw1/summary.json").read_bytes())
    sw_sum["status"] = "partial"
    sw_sum["members"][0] = {
        "index": 1,
        "value": 3e-9,
        "revision_id": m_ident,
        "proposal_sha256": sw_sum["members"][0]["proposal_sha256"],
        "decision": "rejected",
        "status": "rejected",
        "reference": None,
        "reason": "FORGED SWEEP REJECTION",
    }
    (te2 / "sweeps/sw1/summary.json").write_bytes(encode(sw_sum))
    _reseal(te2 / "sweeps/sw1")
    _reseal(te2)
    with pytest.raises(RevisionError, match="disagrees with derived revision"):
        explore.inspect_explore(te2)

    # Nit 1: Non-hex implementation_sha256 rejected
    tf = tmp_path / "tf"
    shutil.copytree(good, tf)
    rep = decode((tf / "explore_report.json").read_bytes())
    rep["implementation_sha256"] = {"fake.txt": "Z" * 64}
    (tf / "explore_report.json").write_bytes(encode(rep))
    _reseal(tf)
    with pytest.raises(RevisionError, match="malformed implementation_sha256"):
        explore.inspect_explore(tf)


def test_explore_r2_fixes_forged_metadata_aux_records_and_nits(tmp_path):
    from emfeeld.model_revisions import sha256 as _sha256

    base_spec = {
        "explore_version": 1,
        "id": "r2-hardening",
        "title": "Round 2 integrity hardening",
        "kind": "electric",
        "provenance": _prov(),
        "interpretation": _interp(),
        "model": {"sources": [{"id": "q1", "type": "point", "center_m": [0, 0, 0], "charge_C": 1e-9}]},
        "observations": [{"id": "e1", "type": "field", "position_m": [2, 0, 0]}],
        "variants": [
            {
                "id": "v_ok",
                "scenario_intent": "teacher_hypothesis",
                "changes": [
                    {
                        "operation": "replace_property",
                        "category": "component_property",
                        "target_id": "q1",
                        "expected_role": "source",
                        "property": "charge_C",
                        "value": 2e-9,
                    }
                ],
            },
            {
                "id": "v_part",
                "scenario_intent": "teacher_hypothesis",
                "changes": [
                    {
                        "operation": "replace_property",
                        "category": "component_property",
                        "target_id": "q1",
                        "expected_role": "source",
                        "property": "center_m",
                        "value": [2.0, 0.0, 0.0],
                    }
                ],
            },
        ],
        "sweeps": [
            {
                "id": "sw1",
                "target_id": "q1",
                "expected_role": "source",
                "category": "component_property",
                "property": "charge_C",
                "values": [3e-9],
                "scenario_intent": "teacher_hypothesis",
            }
        ],
    }
    good = tmp_path / "good"
    explore.run_explore(base_spec, good)

    # R2-P1-1 (1): Forged sweep member reason on a complete member
    t_sw_r = tmp_path / "t_sw_r"
    shutil.copytree(good, t_sw_r)
    sws = decode((t_sw_r / "sweeps/sw1/summary.json").read_bytes())
    sws["members"][0]["reason"] = "FORGED COMPLETE REASON"
    (t_sw_r / "sweeps/sw1/summary.json").write_bytes(encode(sws))
    rep = decode((t_sw_r / "explore_report.json").read_bytes())
    rep["sweeps"][0]["members"][0]["reason"] = "FORGED COMPLETE REASON"
    (t_sw_r / "explore_report.json").write_bytes(encode(rep))
    _reseal(t_sw_r / "sweeps/sw1")
    _reseal(t_sw_r)
    with pytest.raises(RevisionError, match="unexpected reason"):
        explore.inspect_explore(t_sw_r)

    # R2-P1-1 (2): Rejected baseline forged render_ready: true
    rej_spec = {
        **{k: v for k, v in base_spec.items() if k not in ("variants", "sweeps")},
        "id": "r2-rej-base",
        "interpretation": _interp(unresolved=[{"description": "q unknown", "affects": "static"}]),
    }
    rej_good = tmp_path / "rej_good"
    explore.run_explore(rej_spec, rej_good)
    t_rr = tmp_path / "t_rr"
    shutil.copytree(rej_good, t_rr)
    bs = decode((t_rr / "baseline/summary.json").read_bytes())
    bs["render_ready"] = True
    (t_rr / "baseline/summary.json").write_bytes(encode(bs))
    _reseal(t_rr / "baseline")
    rep_rr = decode((t_rr / "explore_report.json").read_bytes())
    rep_rr["baseline"]["render_ready"] = True
    (t_rr / "explore_report.json").write_bytes(encode(rep_rr))
    _reseal(t_rr)
    with pytest.raises(RevisionError, match="unexpected keys or values"):
        explore.inspect_explore(t_rr)

    # R2-P1-1 (3): Complete baseline forged code/reason
    t_bc = tmp_path / "t_bc"
    shutil.copytree(good, t_bc)
    bs2 = decode((t_bc / "baseline/summary.json").read_bytes())
    bs2["code"] = "FORGED_CODE"
    bs2["reason"] = "FORGED_REASON"
    (t_bc / "baseline/summary.json").write_bytes(encode(bs2))
    _reseal(t_bc / "baseline")
    _reseal(t_bc)
    with pytest.raises(RevisionError, match="must not carry code or reason"):
        explore.inspect_explore(t_bc)

    # R2-P1-1 (4): Partial variant forged reason
    t_vp = tmp_path / "t_vp"
    shutil.copytree(good, t_vp)
    vs = decode((t_vp / "variants/v_part/apply/run/summary.json").read_bytes())
    vs["reason"] = "FORGED VARIANT PARTIAL REASON"
    (t_vp / "variants/v_part/apply/run/summary.json").write_bytes(encode(vs))
    _reseal(t_vp / "variants/v_part/apply/run")
    (t_vp / "variants/v_part/apply/calculation.json").write_bytes(encode(vs))
    vo = decode((t_vp / "variants/v_part/apply/outcome.json").read_bytes())
    vo["calculation"] = vs
    (t_vp / "variants/v_part/apply/outcome.json").write_bytes(encode(vo))
    _reseal(t_vp)
    with pytest.raises(RevisionError, match="must not carry code or reason"):
        explore.inspect_explore(t_vp)

    # R2-P2-1 (1): Forged decision.json semantic fields (qualification/numerical_work)
    t_dec = tmp_path / "t_dec"
    shutil.copytree(good, t_dec)
    for p in (
        t_dec / "variants/v_ok/apply/decision.json",
        t_dec / "store/proposals" / _sha256(b"var-v_ok") / "decision.json",
    ):
        d = decode(p.read_bytes())
        d["qualification"] = "CERTIFIED_TRUTH"
        p.write_bytes(encode(d))
    o_dec = decode((t_dec / "variants/v_ok/apply/outcome.json").read_bytes())
    o_dec["decision"]["qualification"] = "CERTIFIED_TRUTH"
    (t_dec / "variants/v_ok/apply/outcome.json").write_bytes(encode(o_dec))
    _reseal(t_dec)
    with pytest.raises(RevisionError, match="decision disagrees with derived revision"):
        explore.inspect_explore(t_dec)

    # R2-P2-1 (2): Forged store/proposals/*/pending.json and store/model.json extra key
    t_pend = tmp_path / "t_pend"
    shutil.copytree(good, t_pend)
    (t_pend / "store/proposals" / _sha256(b"var-v_ok") / "pending.json").write_bytes(
        encode({"forged": True, "status": "accepted"})
    )
    _reseal(t_pend)
    with pytest.raises(RevisionError, match="disagrees with store proposal record"):
        explore.inspect_explore(t_pend)

    t_mod = tmp_path / "t_mod"
    shutil.copytree(good, t_mod)
    minfo = decode((t_mod / "store/model.json").read_bytes())
    minfo["injected"] = "payload"
    (t_mod / "store/model.json").write_bytes(encode(minfo))
    _reseal(t_mod)
    with pytest.raises(RevisionError, match="model.json"):
        explore.inspect_explore(t_mod)

    # R2-P2-1 (3): Forged sweeps/sw1/started.json and inputs/template.json
    t_sw_aux = tmp_path / "t_sw_aux"
    shutil.copytree(good, t_sw_aux)
    (t_sw_aux / "sweeps/sw1/started.json").write_bytes(encode({"forged": True}))
    _reseal(t_sw_aux / "sweeps/sw1")
    _reseal(t_sw_aux)
    with pytest.raises(RevisionError, match="started.json disagrees"):
        explore.inspect_explore(t_sw_aux)

    # R2-P2-1 (4): Stray file inside baseline/ run directory
    t_stray = tmp_path / "t_stray"
    shutil.copytree(good, t_stray)
    (t_stray / "baseline/evil.txt").write_text("planted", encoding="utf-8")
    _reseal(t_stray / "baseline")
    _reseal(t_stray)
    with pytest.raises(RevisionError, match="unexpected top-level files"):
        explore.inspect_explore(t_stray)

    # Nit A: Non-string category/property rejected in validate_explore
    bad_prop = {
        **base_spec,
        "variants": [
            {
                "id": "bad_p",
                "scenario_intent": "teacher_hypothesis",
                "changes": [
                    {
                        "operation": "replace_property",
                        "category": "component_property",
                        "target_id": "q1",
                        "expected_role": "source",
                        "property": ["charge_C"],
                        "value": 2e-9,
                    }
                ],
            }
        ],
    }
    with pytest.raises(ValueError, match="change.property"):
        explore.validate_explore(bad_prop)

    # Nit B: Explicit JSON null on optional top-level keys and variant presentation rejected
    for null_key in ("analysis", "presentation", "variants", "sweeps"):
        bad_null = {**base_spec, null_key: None}
        with pytest.raises(ValueError, match="must not be null"):
            explore.validate_explore(bad_null)
    bad_vpres_null = {
        **base_spec,
        "variants": [{**base_spec["variants"][0], "presentation": None}],
    }
    with pytest.raises(ValueError, match="must be an object, not null"):
        explore.validate_explore(bad_vpres_null)


def test_explore_actionable_enum_errors_and_structural_preflight():
    """Actionable enum hints and validate_explore structural-variant preflight."""
    base_mag = {
        "explore_version": 1,
        "id": "mag_preflight",
        "title": "Preflight checks",
        "kind": "static_magnetic_field",
        "provenance": _prov(),
        "interpretation": _interp(),
        "model": {
            "sources": [
                {
                    "id": "w1",
                    "type": "infinite_straight_wire",
                    "origin_m": [0.0, 0.0, 0.0],
                    "axis_direction": [0.0, 0.0, 1.0],
                    "current_A": 1.0,
                }
            ]
        },
        "observations": [{"id": "b1", "type": "magnetic_field", "position_m": [1.0, 0.0, 0.0]}],
    }

    # Unknown provenance origin lists allowed top-level literal origins
    bad_origin = deepcopy(base_mag)
    bad_origin["provenance"]["origin"] = "textbook_label"
    with pytest.raises(ValueError, match=r"allowed values:.*illustrative_choice"):
        explore.validate_explore(bad_origin)

    # Unknown interpretation scenario_intent lists allowed intents
    bad_intent = deepcopy(base_mag)
    bad_intent["interpretation"]["scenario_intent"] = "custom_intent"
    with pytest.raises(ValueError, match=r"allowed values:.*illustrative_exploration"):
        explore.validate_explore(bad_intent)

    # Unsupported kind lists allowed kinds
    bad_kind = {**base_mag, "kind": "dielectric_slab"}
    with pytest.raises(ValueError, match=r"allowed kinds:.*conducting_cavity"):
        explore.validate_explore(bad_kind)

    # Unsupported variant operation lists allowed operations
    bad_op = {
        **base_mag,
        "variants": [
            {
                "id": "v1",
                "scenario_intent": "teacher_hypothesis",
                "changes": [
                    {
                        "operation": "edit_source",
                        "category": "component_property",
                        "target_id": "w1",
                        "expected_role": "source",
                    }
                ],
            }
        ],
    }
    with pytest.raises(ValueError, match=r"allowed operations:.*replace_property.*add_source"):
        explore.validate_explore(bad_op)

    # Invalid replace_property category lists allowed categories
    bad_rep_cat = {
        **base_mag,
        "variants": [
            {
                "id": "v1",
                "scenario_intent": "teacher_hypothesis",
                "changes": [
                    {
                        "operation": "replace_property",
                        "category": "source_structure",
                        "target_id": "w1",
                        "expected_role": "source",
                        "property": "current_A",
                        "value": 2.0,
                    }
                ],
            }
        ],
    }
    with pytest.raises(ValueError, match=r"replace_property category must be one of.*component_property"):
        explore.validate_explore(bad_rep_cat)

    # Structural add_source with wrong category, wrong role, extra 'id', or malformed source fails validate_explore
    for bad_change, pattern in (
        (
            {
                "operation": "add_source",
                "category": "component_property",
                "target_id": "w2",
                "expected_role": "source",
                "source": {
                    "type": "infinite_straight_wire",
                    "origin_m": [2.0, 0.0, 0.0],
                    "axis_direction": [0.0, 0.0, 1.0],
                    "current_A": 1.0,
                },
            },
            r"requires category='structural_change'",
        ),
        (
            {
                "operation": "add_source",
                "category": "structural_change",
                "target_id": "w2",
                "expected_role": "particle",
                "source": {
                    "type": "infinite_straight_wire",
                    "origin_m": [2.0, 0.0, 0.0],
                    "axis_direction": [0.0, 0.0, 1.0],
                    "current_A": 1.0,
                },
            },
            r"requires expected_role='source'",
        ),
        (
            {
                "operation": "add_source",
                "category": "structural_change",
                "target_id": "w2",
                "expected_role": "source",
                "source": {
                    "id": "w2",
                    "type": "infinite_straight_wire",
                    "origin_m": [2.0, 0.0, 0.0],
                    "axis_direction": [0.0, 0.0, 1.0],
                    "current_A": 1.0,
                },
            },
            r"add_source\.source must omit 'id'",
        ),
        (
            {
                "operation": "add_source",
                "category": "structural_change",
                "target_id": "w2",
                "expected_role": "source",
                "source": {"type": "infinite_straight_wire", "origin_m": [2.0, 0.0, 0.0]},
            },
            r"source requires",
        ),
        (
            {
                "operation": "add_particle",
                "category": "structural_change",
                "target_id": "p1",
                "expected_role": "particle",
                "particle": {
                    "id": "p1",
                    "mass_kg": 1.0,
                    "charge_C": 1.0,
                    "position_m": [0.0, 0.0, 0.0],
                    "velocity_m_s": [1.0, 0.0, 0.0],
                },
            },
            r"add_particle\.particle must omit 'id'",
        ),
        (
            {
                "operation": "add_particle",
                "category": "structural_change",
                "target_id": "p1",
                "expected_role": "particle",
                "particle": {
                    "mass_kg": 1.0,
                    "charge_C": 1.0,
                    "position_m": [0.0, 0.0, 0.0],
                    "velocity_m_s": [1.0, 0.0, 0.0],
                },
            },
            r"do not contain test particles",
        ),
    ):
        bad_struct = {
            **base_mag,
            "variants": [
                {"id": "v_struct", "scenario_intent": "teacher_hypothesis", "changes": [bad_change]}
            ],
        }
        with pytest.raises((ValueError, RevisionError), match=pattern):
            explore.validate_explore(bad_struct)


def test_explore_deep_windows_path_and_zero_leak_cleanup(tmp_path, monkeypatch):
    """Deep paths (>260 chars for store/revisions/<sha256>) succeed and mid-run failures leave no partial dir."""
    spec = {
        "explore_version": 1,
        "id": "deep_path_test",
        "title": "Deep path and cleanup test",
        "kind": "electric",
        "provenance": _prov(),
        "interpretation": _interp(),
        "model": {"sources": [{"id": "q1", "type": "point", "center_m": [0, 0, 0], "charge_C": 1e-9}]},
        "observations": [{"id": "e1", "type": "field", "position_m": [2, 0, 0]}],
    }

    # Build a deeply nested output path (>190 chars before store/revisions/<64-char-hash>/revision.json -> >280 chars)
    deep_parent = tmp_path / ("segment_alpha_" * 4) / ("segment_beta_" * 4) / ("segment_gamma_" * 3)
    deep_out = deep_parent / "explore_deep_out"
    assert len(str(deep_out)) >= 190
    rep = explore.run_explore(spec, deep_out)
    assert rep["status"] == "complete"
    verified = explore.inspect_explore(deep_out)
    assert verified == rep

    # Mid-run failure must remove the newly created unsealed output directory completely.
    fail_out = tmp_path / "mid_run_fail"

    def _boom(*_args, **_kwargs):
        raise OSError("simulated disk failure")

    monkeypatch.setattr(explore.model_runs, "execute", _boom)
    with pytest.raises(OSError, match="simulated disk failure"):
        explore.run_explore(spec, fail_out)
    assert not fail_out.exists()

    # Pre-existing directory must never be deleted when run_explore refuses it.
    existing = tmp_path / "existing_keep"
    existing.mkdir()
    marker = existing / "keep.txt"
    marker.write_text("preserve me", encoding="utf-8")
    with pytest.raises(FileExistsError):
        explore.run_explore(spec, existing)
    assert marker.read_text(encoding="utf-8") == "preserve me"


def test_explore_capabilities_enums_and_doc_templates_match_runtime():
    """capabilities['explore_facade'] enums and docs/EXPLORE_FACADE_V1.md templates match live validate_explore."""
    ef = capabilities.get_capabilities()["explore_facade"]
    assert ef["provenance_schema"]["top_level_origins"] == list(explore._TOP_LEVEL_ORIGINS)
    assert ef["provenance_schema"]["sweep_origins"] == list(explore._ALLOWED_SWEEP_ORIGINS)
    assert ef["interpretation_schema"]["scenario_intents"] == list(explore.INTENTS)
    assert ef["variant_schema"]["operations"] == list(explore._VARIANT_OPERATIONS)
    assert ef["variant_schema"]["replace_property_categories"] == list(explore._REPLACE_PROPERTY_CATEGORIES)
    assert ef["sweep_schema"]["scenario_intents"] == list(explore._ALLOWED_SWEEP_INTENTS)
    assert set(ef["model_keys_by_kind"]) == set(explore.SUPPORTED_KINDS)

    doc_path = Path(__file__).resolve().parents[1] / "docs" / "EXPLORE_FACADE_V1.md"
    doc_text = doc_path.read_text(encoding="utf-8")
    blocks = re.findall(r"```json\s*(\{.*?\})\s*```", doc_text, flags=re.DOTALL)
    assert len(blocks) == 4
    checks = [explore.validate_explore(json.loads(b)) for b in blocks]
    assert [c["valid_schema"] for c in checks] == [True, True, True, True]
    assert [c["runnable"] for c in checks] == [True, True, True, False]
    assert len(checks[3]["blocking_reasons"]) == 2

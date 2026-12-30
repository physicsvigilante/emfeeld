"""Named-model workflow tests for static_magnetic_field and lorentz_motion (PR #83)."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
from scipy.constants import mu_0

from emfeeld import lorentz_dynamics, model_cli, model_runs
from emfeeld.capabilities import get_capabilities
from emfeeld.model_revisions import ModelStore, RevisionError, encode, sha256


def _write(path: Path, data) -> Path:
    path.write_bytes(encode(data))
    return path


def _origin(reason: str = "Test literal") -> dict:
    return {"origin": "supplied_fact", "reason": reason, "evidence": "Unit test fixture"}


def _interpretation(statement: str = "Test model") -> dict:
    return {
        "statement": statement,
        "assumptions": ["Fixed prescribed sources"],
        "requirements": ["fixed_prescribed_sources", "independent_nonrelativistic_test_particles"],
        "unresolved": [],
        "scenario_intent": "illustrative_exploration",
    }


def _static_magnetic_source_doc() -> dict:
    return {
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
                "radius_m": 1.0,
                "current_A": 1.0,
            },
        ],
        "probes": [{"id": "p0", "position_m": [1.0, 0.0, 0.0]}],
    }


def _lorentz_source_doc() -> dict:
    return {
        "model_version": 1,
        "kind": "lorentz_motion",
        "magnetic_sources": [
            {"id": "b_uni", "type": "uniform_magnetic_field", "B_T": [0.0, 0.0, 1.0]}
        ],
        "electric_sources": [
            {"id": "e_uni", "type": "uniform", "field_N_C": [0.0, 0.0, 0.0], "origin_m": [0.0, 0.0, 0.0]}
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
        "time": {"duration_s": 0.5, "samples": 11},
    }


def _import_magnetic(tmp_path: Path, doc: dict | None = None):
    doc = _static_magnetic_source_doc() if doc is None else doc
    src = _write(tmp_path / "mag_source.json", doc)
    assign = _write(
        tmp_path / "mag_assign.json",
        {
            "import_version": 1,
            "model_id": "mag-model",
            "revision_id": "root",
            "source_sha256": sha256(src.read_bytes()),
            "source_ids": [s["id"] for s in doc["sources"]],
            "particle_ids": [],
            "default_origin": _origin(),
            "interpretation": _interpretation("Wire and loop magnetostatic model"),
        },
    )
    return ModelStore.import_legacy(src, assign, tmp_path / "mag-store")


def _import_lorentz(tmp_path: Path, doc: dict | None = None, computed_inputs=None):
    doc = _lorentz_source_doc() if doc is None else doc
    src = _write(tmp_path / "lor_source.json", doc)
    spec = {
        "import_version": 1,
        "model_id": "lor-model",
        "revision_id": "root",
        "source_sha256": sha256(src.read_bytes()),
        "source_ids": [s["id"] for s in doc["magnetic_sources"]] + [s["id"] for s in doc["electric_sources"]],
        "particle_ids": [p["id"] for p in doc["particles"]],
        "default_origin": _origin(),
        "interpretation": _interpretation("Crossed-field Lorentz trajectory model"),
    }
    if computed_inputs is not None:
        spec["computed_inputs"] = computed_inputs
    assign = _write(tmp_path / "lor_assign.json", spec)
    return ModelStore.import_legacy(src, assign, tmp_path / "lor-store")


def test_static_magnetic_named_model_full_lifecycle_and_analytic_comparison(tmp_path):
    store, root = _import_magnetic(tmp_path)
    assert store.reference("root") == root

    # V1 property edit: double wire current (2 A -> 4 A) and verify analytic delta B.
    p1 = _write(
        tmp_path / "p1.json",
        {
            "proposal_version": 1,
            "proposal_id": "prop-double-wire",
            "parent": root,
            "revision_id": "wire-4A",
            "category": "component_property",
            "target_id": "wire_z",
            "expected_role": "source",
            "property": "current_A",
            "expected_value": 2.0,
            "value": 4.0,
            "scenario_intent": "teacher_hypothesis",
            "provenance": _origin("Double wire current"),
        },
    )
    d1 = store.revise(p1)
    assert d1["status"] == "accepted"
    rev1 = d1["reference"]

    # V1 wire origin_m edit is allowed on infinite_straight_wire (physical axis point).
    p_orig = _write(
        tmp_path / "p_orig.json",
        {
            "proposal_version": 1,
            "proposal_id": "prop-move-wire",
            "parent": root,
            "revision_id": "wire-moved",
            "category": "component_property",
            "target_id": "wire_z",
            "expected_role": "source",
            "property": "origin_m",
            "expected_value": [0.0, 0.0, 0.0],
            "value": [0.0, 1.0, 0.0],
            "scenario_intent": "teacher_hypothesis",
            "provenance": _origin("Shift wire axis"),
        },
    )
    assert store.revise(p_orig)["status"] == "accepted"

    # V2 structural add_source + remove_source.
    p_add = _write(
        tmp_path / "p_add.json",
        {
            "proposal_version": 2,
            "proposal_id": "prop-add-b0",
            "parent": rev1,
            "revision_id": "with-b0",
            "category": "structural_change",
            "operation": "add_source",
            "target_id": "b_ext",
            "expected_role": "source",
            "scenario_intent": "teacher_hypothesis",
            "provenance": _origin("Add uniform field"),
            "source": {"type": "uniform_magnetic_field", "B_T": [0.0, 0.0, 0.25]},
        },
    )
    d_add = store.revise(p_add)
    assert d_add["status"] == "accepted"

    # V3 atomic revision: edit b_ext B_T + remove loop_xy.
    loop_props = store.read(d_add["reference"])[0]["entities"]["loop_xy"]["properties"]
    p_v3 = _write(
        tmp_path / "p_v3.json",
        {
            "proposal_version": 3,
            "proposal_id": "prop-v3-mag",
            "parent": d_add["reference"],
            "revision_id": "v3-wire-b0",
            "category": "atomic_change",
            "scenario_intent": "teacher_hypothesis",
            "changes": [
                {
                    "operation": "replace_property",
                    "category": "external_input",
                    "target_id": "b_ext",
                    "expected_role": "source",
                    "property": "B_T",
                    "expected_value": [0.0, 0.0, 0.25],
                    "value": [0.0, 0.0, 0.5],
                    "provenance": _origin("Increase B_ext"),
                },
                {
                    "operation": "remove_source",
                    "category": "structural_change",
                    "target_id": "loop_xy",
                    "expected_role": "source",
                    "expected_source": loop_props,
                    "provenance": _origin("Remove loop"),
                },
            ],
        },
    )
    assert store.revise(p_v3)["status"] == "accepted"

    # Execute root and rev1 at probe [0, 2, 0] (wire contributes along -x: -mu_0*I/(2*pi*2)).
    inv = _write(
        tmp_path / "inv.json",
        {
            "investigation_version": 1,
            "id": "mag-probes",
            "model_id": "mag-model",
            "observations": [{"id": "b_y2", "type": "magnetic_field", "position_m": [0.0, 2.0, 0.0]}],
        },
    )
    ana = _write(tmp_path / "ana.json", {"analysis_version": 1, "id": "static-ana", "mode": "static"})
    pres = _write(
        tmp_path / "pres.json",
        {"presentation_version": 1, "id": "view1", "bounds_m": [-3, 3, -3, 3, -3, 3]},
    )
    ref_root = _write(tmp_path / "ref_root.json", root)
    ref_1 = _write(tmp_path / "ref_1.json", rev1)

    run_root = tmp_path / "run-root"
    run_1 = tmp_path / "run-1"
    s0 = model_runs.execute(store.path, ref_root, inv, ana, pres, run_root, run_id="r-root")
    s1 = model_runs.execute(store.path, ref_1, inv, ana, pres, run_1, run_id="r-wire4")
    assert s0["status"] == "complete" and s0["execution_complete"] is True
    assert s1["status"] == "complete" and s1["execution_complete"] is True

    # Signed right-minus-left comparison matches analytic delta B = [-mu_0*(4-2)/(2*pi*2), 0, 0].
    cmp = model_runs.compare_runs(run_root, run_1)
    row = cmp["measurements"][0]
    assert row["id"] == "b_y2"
    assert row["comparison"] == "variant_minus_baseline"
    assert row["unit"] == "T"
    expected_dx = -mu_0 * 2.0 / (2.0 * math.pi * 2.0)
    assert math.isclose(row["difference"][0], expected_dx, rel_tol=1e-12, abs_tol=1e-18)
    assert math.isclose(row["difference"][1], 0.0, abs_tol=1e-18)
    assert math.isclose(row["difference"][2], 0.0, abs_tol=1e-18)

    # Recorded preview is honestly unavailable for static_magnetic_field.
    with pytest.raises(RevisionError, match="no complete checked trajectories"):
        model_runs.present_run(run_root)

    # model_cli.apply_revision works end-to-end reusing --using settings.
    p_apply = _write(
        tmp_path / "p_apply.json",
        {
            "proposal_version": 1,
            "proposal_id": "prop-apply-loop",
            "parent": root,
            "revision_id": "loop-3A",
            "category": "component_property",
            "target_id": "loop_xy",
            "expected_role": "source",
            "property": "current_A",
            "expected_value": 1.0,
            "value": 3.0,
            "scenario_intent": "teacher_hypothesis",
            "provenance": _origin("Triple loop current"),
        },
    )
    apply_out = model_cli.apply_revision(
        p_apply, store_path=store.path, using=run_root, output=tmp_path / "applied"
    )
    assert apply_out["status"] == "complete"
    assert apply_out["calculation"]["status"] == "complete"


def test_static_magnetic_partial_domain_error_and_negative_guards(tmp_path):
    store, root = _import_magnetic(tmp_path)
    # Probe right on wire axis -> domain_error; global status partial, comparison preserves unavailable.
    inv = _write(
        tmp_path / "inv_sing.json",
        {
            "investigation_version": 1,
            "id": "sing-probe",
            "model_id": "mag-model",
            "observations": [
                {"id": "on_wire", "type": "magnetic_field", "position_m": [0.0, 0.0, 0.5]},
                {"id": "off_wire", "type": "magnetic_field", "position_m": [0.0, 2.0, 0.0]},
            ],
        },
    )
    ana = _write(tmp_path / "ana.json", {"analysis_version": 1, "id": "static-ana", "mode": "static"})
    pres = _write(tmp_path / "pres.json", {"presentation_version": 1, "id": "v", "bounds_m": [-3, 3, -3, 3, -3, 3]})
    ref = _write(tmp_path / "ref.json", root)
    run_partial = tmp_path / "run-partial"
    summary = model_runs.execute(store.path, ref, inv, ana, pres, run_partial, run_id="r-part")
    assert summary["status"] == "partial"
    assert summary["execution_complete"] is False
    assert summary["request_statuses"] == {"on_wire": "domain_error", "off_wire": "ok"}

    cmp = model_runs.compare_runs(run_partial, run_partial)
    assert cmp["measurements"][0]["comparison"] == "not_available"
    assert cmp["measurements"][0]["baseline_status"] == "domain_error"
    assert cmp["measurements"][1]["comparison"] == "variant_minus_baseline"

    # Tampering native/result.json breaks inspect_run.
    res_path = run_partial / "native/result.json"
    orig_bytes = res_path.read_bytes()
    res_path.write_bytes(orig_bytes + b" ")
    with pytest.raises(RevisionError):
        model_runs.inspect_run(run_partial)
    res_path.write_bytes(orig_bytes)
    model_runs.inspect_run(run_partial)

    # Negative: trajectory analysis rejected for static_magnetic_field.
    bad_ana = _write(
        tmp_path / "bad_ana.json",
        {
            "analysis_version": 1,
            "id": "traj",
            "mode": "trajectory",
            "duration_s": 1.0,
            "samples": 5,
            "checks": {
                "position_atol_m": 1e-9,
                "velocity_atol_m_s": 1e-9,
                "rtol": 1e-10,
                "max_normalized_energy_drift": 1e-6,
            },
        },
    )
    rej = model_runs.execute(store.path, ref, inv, bad_ana, pres, tmp_path / "run-rej", run_id="r-rej")
    assert rej["status"] == "rejected" and rej["code"] == "unsupported_analysis"

    # Negative: add_particle rejected on static_magnetic_field.
    p_part = _write(
        tmp_path / "p_part.json",
        {
            "proposal_version": 2,
            "proposal_id": "prop-bad-part",
            "parent": root,
            "revision_id": "bad-part",
            "category": "structural_change",
            "operation": "add_particle",
            "target_id": "p1",
            "expected_role": "particle",
            "scenario_intent": "teacher_hypothesis",
            "provenance": _origin(),
            "particle": {"mass_kg": 1.0, "charge_C": 1.0, "position_m": [1, 0, 0], "velocity_m_s": [0, 1, 0]},
        },
    )
    d_part = store.revise(p_part)
    assert d_part["status"] == "rejected" and d_part["code"] == "unsupported_change"

    # Negative: mismatched source_ids at import rejected.
    src = _write(tmp_path / "m2.json", _static_magnetic_source_doc())
    bad_assign = _write(
        tmp_path / "m2_assign.json",
        {
            "import_version": 1,
            "model_id": "mag2",
            "revision_id": "root",
            "source_sha256": sha256(src.read_bytes()),
            "source_ids": ["wrong_id", "loop_xy"],
            "particle_ids": [],
            "default_origin": _origin(),
            "interpretation": _interpretation(),
        },
    )
    with pytest.raises(ValueError, match="exact source IDs"):
        ModelStore.import_legacy(src, bad_assign, tmp_path / "bad-store")


def test_lorentz_named_model_full_lifecycle_comparison_staleness_and_guards(tmp_path):
    store, root = _import_lorentz(tmp_path)

    # Run root: pure B = (0, 0, 1) T, q = 1 C, m = 1 kg, v0 = (1, 0, 0) m/s, r0 = (0, 0, 0).
    # Exact cyclotron solution: omega = qB/m = 1 rad/s; x(t) = sin(t), y(t) = cos(t) - 1, K = 0.5 J.
    inv = _write(
        tmp_path / "lor_inv.json",
        {
            "investigation_version": 1,
            "id": "cyc-obs",
            "model_id": "lor-model",
            "observations": [
                {"id": "ion_pos_end", "type": "trajectory_sample", "particle_id": "ion", "quantity": "position", "sample_index": 10},
                {"id": "ion_speed_end", "type": "trajectory_sample", "particle_id": "ion", "quantity": "speed", "sample_index": 10},
                {"id": "ion_K_end", "type": "trajectory_sample", "particle_id": "ion", "quantity": "kinetic_energy", "sample_index": 10},
            ],
        },
    )
    ana = _write(
        tmp_path / "lor_ana.json",
        {
            "analysis_version": 1,
            "id": "cyc-ana",
            "mode": "trajectory",
            "duration_s": 0.5,
            "samples": 11,
            "checks": {
                "position_atol_m": 1e-10,
                "velocity_atol_m_s": 1e-10,
                "rtol": 1e-11,
                "max_normalized_energy_drift": 1e-8,
            },
        },
    )
    pres = _write(
        tmp_path / "lor_pres.json",
        {"presentation_version": 1, "id": "lor-view", "bounds_m": [-2, 2, -2, 2, -2, 2]},
    )
    ref_root = _write(tmp_path / "lor_ref_root.json", root)
    run_root = tmp_path / "lor-run-root"
    s0 = model_runs.execute(store.path, ref_root, inv, ana, pres, run_root, run_id="lor-root")
    assert s0["status"] == "complete" and s0["render_ready"] is True

    obs0 = json.loads((run_root / "native/observations.json").read_text(encoding="utf-8"))["results"]
    assert math.isclose(obs0[0]["value"][0], math.sin(0.5), rel_tol=1e-9, abs_tol=1e-9)
    assert math.isclose(obs0[0]["value"][1], math.cos(0.5) - 1.0, rel_tol=1e-9, abs_tol=1e-9)
    assert math.isclose(obs0[1]["value"], 1.0, rel_tol=1e-9, abs_tol=1e-9)
    assert math.isclose(obs0[2]["value"], 0.5, rel_tol=1e-9, abs_tol=1e-9)

    # V1 edit: double B_T -> (0, 0, 2) T (omega = 2 rad/s; x(0.5) = 0.5*sin(1), y(0.5) = 0.5*(cos(1)-1)).
    p_b2 = _write(
        tmp_path / "p_b2.json",
        {
            "proposal_version": 1,
            "proposal_id": "prop-b2",
            "parent": root,
            "revision_id": "b-2T",
            "category": "external_input",
            "target_id": "b_uni",
            "expected_role": "source",
            "property": "B_T",
            "expected_value": [0.0, 0.0, 1.0],
            "value": [0.0, 0.0, 2.0],
            "scenario_intent": "teacher_hypothesis",
            "provenance": _origin("Double B"),
        },
    )
    d_b2 = store.revise(p_b2)
    assert d_b2["status"] == "accepted"
    ref_b2 = _write(tmp_path / "lor_ref_b2.json", d_b2["reference"])
    run_b2 = tmp_path / "lor-run-b2"
    s1 = model_runs.execute(store.path, ref_b2, inv, ana, pres, run_b2, run_id="lor-b2")
    assert s1["status"] == "complete"

    cmp = model_runs.compare_runs(run_root, run_b2)
    pos_cmp = cmp["measurements"][0]
    assert pos_cmp["comparison"] == "variant_minus_baseline"
    assert pos_cmp["unit"] == "m"
    assert math.isclose(pos_cmp["difference"][0], 0.5 * math.sin(1.0) - math.sin(0.5), rel_tol=1e-8, abs_tol=1e-8)
    assert math.isclose(pos_cmp["difference"][1], 0.5 * (math.cos(1.0) - 1.0) - (math.cos(0.5) - 1.0), rel_tol=1e-8, abs_tol=1e-8)

    # Different sample times are NOT subtracted.
    ana_long = _write(
        tmp_path / "lor_ana_long.json",
        {**json.loads(ana.read_text(encoding="utf-8")), "id": "cyc-long", "duration_s": 1.0},
    )
    run_long = tmp_path / "lor-run-long"
    assert model_runs.execute(store.path, ref_root, inv, ana_long, pres, run_long, run_id="lor-long")["status"] == "complete"
    cmp_diff_t = model_runs.compare_runs(run_root, run_long)
    assert cmp_diff_t["measurements"][0]["comparison"] == "different_sample_times"

    # Negative: editing origin_m on electric uniform source is refused (no potential gauge shift).
    p_gauge = _write(
        tmp_path / "p_gauge.json",
        {
            "proposal_version": 1,
            "proposal_id": "prop-gauge",
            "parent": root,
            "revision_id": "bad-gauge",
            "category": "component_property",
            "target_id": "e_uni",
            "expected_role": "source",
            "property": "origin_m",
            "expected_value": [0.0, 0.0, 0.0],
            "value": [1.0, 0.0, 0.0],
            "scenario_intent": "teacher_hypothesis",
            "provenance": _origin("Attempt gauge shift"),
        },
    )
    d_gauge = store.revise(p_gauge)
    assert d_gauge["status"] == "rejected" and d_gauge["code"] == "unsupported_change"

    # Negative: adding discontinuous electric shell source is refused.
    p_shell = _write(
        tmp_path / "p_shell.json",
        {
            "proposal_version": 2,
            "proposal_id": "prop-shell",
            "parent": root,
            "revision_id": "bad-shell",
            "category": "structural_change",
            "operation": "add_source",
            "target_id": "e_shell",
            "expected_role": "source",
            "scenario_intent": "teacher_hypothesis",
            "provenance": _origin(),
            "source": {"type": "shell", "charge_C": 1e-9, "radius_m": 1.0},
        },
    )
    assert store.revise(p_shell)["status"] == "rejected"

    # V2 add_particle + V3 atomic edit (field_N_C + add_source circular_current_loop).
    p_add_p = _write(
        tmp_path / "p_add_p.json",
        {
            "proposal_version": 2,
            "proposal_id": "prop-add-p2",
            "parent": root,
            "revision_id": "two-ions",
            "category": "structural_change",
            "operation": "add_particle",
            "target_id": "ion2",
            "expected_role": "particle",
            "scenario_intent": "teacher_hypothesis",
            "provenance": _origin("Add second test charge"),
            "particle": {
                "mass_kg": 1.0,
                "charge_C": -1.0,
                "position_m": [0.0, 0.0, 0.0],
                "velocity_m_s": [1.0, 0.0, 0.0],
            },
        },
    )
    d_p2 = store.revise(p_add_p)
    assert d_p2["status"] == "accepted"

    # model_cli.apply_revision end-to-end on lorentz_motion.
    p_apply = _write(
        tmp_path / "p_lor_apply.json",
        {
            "proposal_version": 1,
            "proposal_id": "prop-apply-q2",
            "parent": root,
            "revision_id": "q-2C",
            "category": "component_property",
            "target_id": "ion",
            "expected_role": "particle",
            "property": "charge_C",
            "expected_value": 1.0,
            "value": 2.0,
            "scenario_intent": "teacher_hypothesis",
            "provenance": _origin("Double particle charge"),
        },
    )
    applied = model_cli.apply_revision(
        p_apply, store_path=store.path, using=run_root, output=tmp_path / "lor-applied"
    )
    assert applied["status"] == "complete"

    # Tampering native/observations.json is detected by inspect_run without re-solving.
    obs_path = run_root / "native/observations.json"
    orig_obs = obs_path.read_bytes()
    obs_path.write_bytes(orig_obs.replace(b"0.5", b"0.6", 1))
    with pytest.raises(RevisionError):
        model_runs.inspect_run(run_root)
    obs_path.write_bytes(orig_obs)
    model_runs.inspect_run(run_root)

    # V3 atomic revision on lorentz_motion: edit e_uni field_N_C + add magnetic circular_current_loop.
    p_v3_lor = _write(
        tmp_path / "p_v3_lor.json",
        {
            "proposal_version": 3,
            "proposal_id": "prop-v3-lor",
            "parent": root,
            "revision_id": "v3-crossed-loop",
            "category": "atomic_change",
            "scenario_intent": "teacher_hypothesis",
            "changes": [
                {
                    "operation": "replace_property",
                    "category": "external_input",
                    "target_id": "e_uni",
                    "expected_role": "source",
                    "property": "field_N_C",
                    "expected_value": [0.0, 0.0, 0.0],
                    "value": [0.0, 0.5, 0.0],
                    "provenance": _origin("Turn on E_y"),
                },
                {
                    "operation": "add_source",
                    "category": "structural_change",
                    "target_id": "coil1",
                    "expected_role": "source",
                    "source": {
                        "type": "circular_current_loop",
                        "center_m": [0.0, 0.0, 2.0],
                        "normal": [0.0, 0.0, 1.0],
                        "radius_m": 1.0,
                        "current_A": 10.0,
                    },
                    "provenance": _origin("Add distant coil"),
                },
            ],
        },
    )
    assert store.revise(p_v3_lor)["status"] == "accepted"

    # Negative: removing the last magnetic source in lorentz_motion is rejected.
    b_props = store.read(root)[0]["entities"]["b_uni"]["properties"]
    p_rm_b = _write(
        tmp_path / "p_rm_b.json",
        {
            "proposal_version": 2,
            "proposal_id": "prop-rm-last-b",
            "parent": root,
            "revision_id": "no-b",
            "category": "structural_change",
            "operation": "remove_source",
            "target_id": "b_uni",
            "expected_role": "source",
            "scenario_intent": "teacher_hypothesis",
            "provenance": _origin(),
            "expected_source": b_props,
        },
    )
    assert store.revise(p_rm_b)["status"] == "rejected"


def test_lorentz_computed_input_staleness_blocks_trajectory_run(tmp_path):
    computed = [
        {
            "target_id": "ion",
            "property": "velocity_m_s",
            "provenance": {
                "origin": "computed_result",
                "reason": "Matched velocity to B_T",
                "evidence": "Analytic cyclotron condition",
            },
            "receipt": {
                "computation_id": "c-v0",
                "method": "v = q*B*R/m",
                "unit": "m/s",
                "inputs": [{"target_id": "b_uni", "property": "B_T", "value": [0.0, 0.0, 1.0]}],
                "output": {"target_id": "ion", "property": "velocity_m_s", "value": [1.0, 0.0, 0.0]},
                "check": {"passed": True, "method": "direct substitution", "evidence": "1*1*1/1 = 1"},
            },
        }
    ]
    store, root = _import_lorentz(tmp_path, computed_inputs=computed)
    p_b2 = _write(
        tmp_path / "p_b2.json",
        {
            "proposal_version": 1,
            "proposal_id": "prop-b2-stale",
            "parent": root,
            "revision_id": "b-2T-stale",
            "category": "external_input",
            "target_id": "b_uni",
            "expected_role": "source",
            "property": "B_T",
            "expected_value": [0.0, 0.0, 1.0],
            "value": [0.0, 0.0, 2.0],
            "scenario_intent": "teacher_hypothesis",
            "provenance": _origin("Change B without updating v0"),
        },
    )
    d = store.revise(p_b2)
    assert d["status"] == "accepted"
    inv = _write(
        tmp_path / "inv.json",
        {
            "investigation_version": 1,
            "id": "obs",
            "model_id": "lor-model",
            "observations": [
                {"id": "pos_end", "type": "trajectory_sample", "particle_id": "ion", "quantity": "position", "sample_index": 5}
            ],
        },
    )
    ana = _write(
        tmp_path / "ana.json",
        {
            "analysis_version": 1,
            "id": "ana",
            "mode": "trajectory",
            "duration_s": 0.5,
            "samples": 6,
            "checks": {
                "position_atol_m": 1e-10,
                "velocity_atol_m_s": 1e-10,
                "rtol": 1e-11,
                "max_normalized_energy_drift": 1e-8,
            },
        },
    )
    pres = _write(tmp_path / "pres.json", {"presentation_version": 1, "id": "v", "bounds_m": [-2, 2, -2, 2, -2, 2]})
    ref_stale = _write(tmp_path / "ref_stale.json", d["reference"])
    summary = model_runs.execute(store.path, ref_stale, inv, ana, pres, tmp_path / "run-stale", run_id="r-stale")
    assert summary["status"] == "rejected" and summary["code"] == "stale_computation"


def test_lorentz_named_model_recorded_present_run_never_resolves(tmp_path, monkeypatch):
    pytest.importorskip("pyvista")
    store, root = _import_lorentz(tmp_path)
    inv = _write(
        tmp_path / "inv.json",
        {
            "investigation_version": 1,
            "id": "obs",
            "model_id": "lor-model",
            "observations": [
                {"id": "pos_mid", "type": "trajectory_sample", "particle_id": "ion", "quantity": "position", "sample_index": 5}
            ],
        },
    )
    ana = _write(
        tmp_path / "ana.json",
        {
            "analysis_version": 1,
            "id": "ana",
            "mode": "trajectory",
            "duration_s": 0.5,
            "samples": 11,
            "checks": {
                "position_atol_m": 1e-10,
                "velocity_atol_m_s": 1e-10,
                "rtol": 1e-11,
                "max_normalized_energy_drift": 1e-8,
            },
        },
    )
    pres = _write(
        tmp_path / "pres.json",
        {"presentation_version": 1, "id": "view", "bounds_m": [-2, 2, -2, 2, -2, 2]},
    )
    ref_root = _write(tmp_path / "ref.json", root)
    run_dir = tmp_path / "run-view"
    assert model_runs.execute(store.path, ref_root, inv, ana, pres, run_dir, run_id="r-view")["status"] == "complete"

    # Prohibit any ODE re-solve during recorded presentation.
    def _forbid(*args, **kwargs):
        raise AssertionError("present_run must never re-solve trajectories")

    monkeypatch.setattr(lorentz_dynamics, "evaluate", _forbid)
    monkeypatch.setattr(lorentz_dynamics, "integrate_lorentz", _forbid)

    shot_dir = tmp_path / "shot"
    model_runs.present_run(run_dir, sample_index=5, screenshot_directory=shot_dir)
    frame = shot_dir / "frame.png"
    meta = json.loads((shot_dir / "presentation.json").read_text(encoding="utf-8"))
    assert frame.is_file() and frame.stat().st_size > 0
    assert meta["sample_index"] == 5
    assert math.isclose(meta["time_s"], 0.25, rel_tol=0, abs_tol=1e-15)
    assert meta["frame_sha256"] == sha256(frame.read_bytes())
    assert meta["run_integrity_sha256"] == sha256((run_dir / "integrity.json").read_bytes())


def test_lorentz_structural_gauge_shift_marks_energy_comparisons_incompatible(tmp_path):
    # Exact R2 P2-1 witness: E=(1,0,0) N/C, q=1 C, uniform origin (0,0,0) vs (1,0,0)
    # via atomic remove_source + add_source. Dynamics/position/kinetic energy are identical;
    # gauge-dependent potential_energy and total_energy must NOT report a spurious +1 J delta.
    doc = _lorentz_source_doc()
    doc["electric_sources"][0]["field_N_C"] = [1.0, 0.0, 0.0]
    store, root = _import_lorentz(tmp_path, doc=doc)
    e_props = store.read(root)[0]["entities"]["e_uni"]["properties"]

    p_shift = _write(
        tmp_path / "p_shift.json",
        {
            "proposal_version": 3,
            "proposal_id": "prop-gauge-replace",
            "parent": root,
            "revision_id": "e-origin-shifted",
            "category": "atomic_change",
            "scenario_intent": "teacher_hypothesis",
            "changes": [
                {
                    "operation": "remove_source",
                    "category": "structural_change",
                    "target_id": "e_uni",
                    "expected_role": "source",
                    "expected_source": e_props,
                    "provenance": _origin("Remove original uniform E"),
                },
                {
                    "operation": "add_source",
                    "category": "structural_change",
                    "target_id": "e_shift",
                    "expected_role": "source",
                    "source": {"type": "uniform", "field_N_C": [1.0, 0.0, 0.0], "origin_m": [1.0, 0.0, 0.0]},
                    "provenance": _origin("Add origin-shifted uniform E"),
                },
            ],
        },
    )
    d_shift = store.revise(p_shift)
    assert d_shift["status"] == "accepted"

    inv = _write(
        tmp_path / "inv_gauge.json",
        {
            "investigation_version": 1,
            "id": "gauge-obs",
            "model_id": "lor-model",
            "observations": [
                {"id": "pos", "type": "trajectory_sample", "particle_id": "ion", "quantity": "position", "sample_index": 5},
                {"id": "vel", "type": "trajectory_sample", "particle_id": "ion", "quantity": "velocity", "sample_index": 5},
                {"id": "kin", "type": "trajectory_sample", "particle_id": "ion", "quantity": "kinetic_energy", "sample_index": 5},
                {"id": "pot", "type": "trajectory_sample", "particle_id": "ion", "quantity": "potential_energy", "sample_index": 5},
                {"id": "tot", "type": "trajectory_sample", "particle_id": "ion", "quantity": "total_energy", "sample_index": 5},
            ],
        },
    )
    ana = _write(
        tmp_path / "ana_gauge.json",
        {
            "analysis_version": 1,
            "id": "ana-g",
            "mode": "trajectory",
            "duration_s": 0.5,
            "samples": 11,
            "checks": {
                "position_atol_m": 1e-10,
                "velocity_atol_m_s": 1e-10,
                "rtol": 1e-11,
                "max_normalized_energy_drift": 1e-8,
            },
        },
    )
    pres = _write(tmp_path / "pres_g.json", {"presentation_version": 1, "id": "v", "bounds_m": [-2, 2, -2, 2, -2, 2]})
    ref_0 = _write(tmp_path / "ref0.json", root)
    ref_1 = _write(tmp_path / "ref1.json", d_shift["reference"])
    run_0 = tmp_path / "run-g0"
    run_1 = tmp_path / "run-g1"
    assert model_runs.execute(store.path, ref_0, inv, ana, pres, run_0, run_id="r-g0")["status"] == "complete"
    assert model_runs.execute(store.path, ref_1, inv, ana, pres, run_1, run_id="r-g1")["status"] == "complete"

    # Unsupported proposal versions (>3 or non-int) remain rejected by model apply.
    bad_ver = _write(tmp_path / "p_v4.json", {**json.loads(p_shift.read_text(encoding="utf-8")), "proposal_version": 4})
    with pytest.raises(ValueError, match="proposal_version 1, 2, or 3"):
        model_cli.apply_revision(bad_ver, store_path=store.path, using=run_0, output=tmp_path / "v4-apply-rej")

    cmp = model_runs.compare_runs(run_0, run_1)
    by_id = {row["id"]: row for row in cmp["measurements"]}
    assert by_id["pos"]["comparison"] == "variant_minus_baseline"
    assert all(abs(x) < 1e-12 for x in by_id["pos"]["difference"])
    assert by_id["vel"]["comparison"] == "variant_minus_baseline"
    assert all(abs(x) < 1e-12 for x in by_id["vel"]["difference"])
    assert by_id["kin"]["comparison"] == "variant_minus_baseline"
    assert abs(by_id["kin"]["difference"]) < 1e-12
    for energy_id in ("pot", "tot"):
        assert by_id[energy_id]["comparison"] == "incompatible_potential_gauge"
        assert by_id[energy_id]["potential_gauge_compatible"] is False
        assert "difference" not in by_id[energy_id]

    # P3 combination 1: gauge mismatch + different_sample_times preserves different_sample_times.
    ana_diff_t = _write(
        tmp_path / "ana_gauge_long.json",
        {**json.loads(ana.read_text(encoding="utf-8")), "id": "ana-g-long", "duration_s": 1.0},
    )
    run_1_long = tmp_path / "run-g1-long"
    assert model_runs.execute(store.path, ref_1, inv, ana_diff_t, pres, run_1_long, run_id="r-g1-long")["status"] == "complete"
    cmp_dt = {row["id"]: row for row in model_runs.compare_runs(run_0, run_1_long)["measurements"]}
    assert cmp_dt["pot"]["comparison"] == "different_sample_times"
    assert cmp_dt["pot"]["potential_gauge_compatible"] is False
    assert cmp_dt["tot"]["comparison"] == "different_sample_times"
    assert cmp_dt["tot"]["potential_gauge_compatible"] is False

    # P3 combination 2: gauge mismatch + failed trajectory preserves not_available.
    p_fail = _write(
        tmp_path / "p_fail_wire.json",
        {
            "proposal_version": 2,
            "proposal_id": "prop-add-sing-wire",
            "parent": d_shift["reference"],
            "revision_id": "e-shift-sing-wire",
            "category": "structural_change",
            "operation": "add_source",
            "target_id": "w_sing",
            "expected_role": "source",
            "scenario_intent": "teacher_hypothesis",
            "provenance": _origin("Wire through initial particle position"),
            "source": {
                "type": "infinite_straight_wire",
                "origin_m": [0.0, 0.0, 0.0],
                "axis_direction": [0.0, 0.0, 1.0],
                "current_A": 1.0,
            },
        },
    )
    d_fail = store.revise(p_fail)
    assert d_fail["status"] == "accepted"
    ref_fail = _write(tmp_path / "ref_fail.json", d_fail["reference"])
    run_fail = tmp_path / "run-g1-fail"
    assert model_runs.execute(store.path, ref_fail, inv, ana, pres, run_fail, run_id="r-g1-fail")["status"] == "partial"
    cmp_fail = {row["id"]: row for row in model_runs.compare_runs(run_0, run_fail)["measurements"]}
    assert cmp_fail["pot"]["comparison"] == "not_available"
    assert cmp_fail["pot"]["variant_status"] == "domain_error"
    assert cmp_fail["pot"]["potential_gauge_compatible"] is False


def test_lorentz_two_source_origin_swap_blocks_spurious_energy_delta(tmp_path):
    # Exact R2 Round 2 P2 witness: two electric uniform sources e1 (E=[1,0,0], origin=[0,0,0])
    # and e2 (E=[2,0,0], origin=[1,0,0]); 4-member atomic swap keeps total E=[3,0,0] and the
    # set of origins {(0,0,0), (1,0,0)} unchanged while shifting V by -1 J.
    doc = {
        "model_version": 1,
        "kind": "lorentz_motion",
        "magnetic_sources": [
            {"id": "b_uni", "type": "uniform_magnetic_field", "B_T": [0.0, 0.0, 1.0]}
        ],
        "electric_sources": [
            {"id": "e1", "type": "uniform", "field_N_C": [1.0, 0.0, 0.0], "origin_m": [0.0, 0.0, 0.0]},
            {"id": "e2", "type": "uniform", "field_N_C": [2.0, 0.0, 0.0], "origin_m": [1.0, 0.0, 0.0]},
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
    store, root = _import_lorentz(tmp_path, doc=doc)
    ent = store.read(root)[0]["entities"]
    p_swap = _write(
        tmp_path / "p_swap.json",
        {
            "proposal_version": 3,
            "proposal_id": "prop-swap-origins",
            "parent": root,
            "revision_id": "origins-swapped",
            "category": "atomic_change",
            "scenario_intent": "teacher_hypothesis",
            "changes": [
                {
                    "operation": "remove_source",
                    "category": "structural_change",
                    "target_id": "e1",
                    "expected_role": "source",
                    "expected_source": ent["e1"]["properties"],
                    "provenance": _origin("Remove e1"),
                },
                {
                    "operation": "remove_source",
                    "category": "structural_change",
                    "target_id": "e2",
                    "expected_role": "source",
                    "expected_source": ent["e2"]["properties"],
                    "provenance": _origin("Remove e2"),
                },
                {
                    "operation": "add_source",
                    "category": "structural_change",
                    "target_id": "e1_new",
                    "expected_role": "source",
                    "source": {"type": "uniform", "field_N_C": [1.0, 0.0, 0.0], "origin_m": [1.0, 0.0, 0.0]},
                    "provenance": _origin("Add e1_new at origin [1,0,0]"),
                },
                {
                    "operation": "add_source",
                    "category": "structural_change",
                    "target_id": "e2_new",
                    "expected_role": "source",
                    "source": {"type": "uniform", "field_N_C": [2.0, 0.0, 0.0], "origin_m": [0.0, 0.0, 0.0]},
                    "provenance": _origin("Add e2_new at origin [0,0,0]"),
                },
            ],
        },
    )
    d_swap = store.revise(p_swap)
    assert d_swap["status"] == "accepted"

    inv = _write(
        tmp_path / "inv_swap.json",
        {
            "investigation_version": 1,
            "id": "swap-obs",
            "model_id": "lor-model",
            "observations": [
                {"id": "pos", "type": "trajectory_sample", "particle_id": "ion", "quantity": "position", "sample_index": 4},
                {"id": "vel", "type": "trajectory_sample", "particle_id": "ion", "quantity": "velocity", "sample_index": 4},
                {"id": "spd", "type": "trajectory_sample", "particle_id": "ion", "quantity": "speed", "sample_index": 4},
                {"id": "kin", "type": "trajectory_sample", "particle_id": "ion", "quantity": "kinetic_energy", "sample_index": 4},
                {"id": "pot", "type": "trajectory_sample", "particle_id": "ion", "quantity": "potential_energy", "sample_index": 4},
                {"id": "tot", "type": "trajectory_sample", "particle_id": "ion", "quantity": "total_energy", "sample_index": 4},
            ],
        },
    )
    ana = _write(
        tmp_path / "ana_swap.json",
        {
            "analysis_version": 1,
            "id": "ana-swap",
            "mode": "trajectory",
            "duration_s": 0.2,
            "samples": 5,
            "checks": {
                "position_atol_m": 1e-10,
                "velocity_atol_m_s": 1e-10,
                "rtol": 1e-11,
                "max_normalized_energy_drift": 1e-8,
            },
        },
    )
    pres = _write(tmp_path / "pres_swap.json", {"presentation_version": 1, "id": "v", "bounds_m": [-2, 2, -2, 2, -2, 2]})
    ref_0 = _write(tmp_path / "ref_s0.json", root)
    ref_1 = _write(tmp_path / "ref_s1.json", d_swap["reference"])
    run_0 = tmp_path / "run-s0"
    run_1 = tmp_path / "run-s1"
    assert model_runs.execute(store.path, ref_0, inv, ana, pres, run_0, run_id="r-s0")["status"] == "complete"
    assert model_runs.execute(store.path, ref_1, inv, ana, pres, run_1, run_id="r-s1")["status"] == "complete"

    by_id = {row["id"]: row for row in model_runs.compare_runs(run_0, run_1)["measurements"]}
    for invar in ("pos", "vel"):
        assert by_id[invar]["comparison"] == "variant_minus_baseline"
        assert all(abs(x) < 1e-12 for x in by_id[invar]["difference"])
    for scalar_invar in ("spd", "kin"):
        assert by_id[scalar_invar]["comparison"] == "variant_minus_baseline"
        assert abs(by_id[scalar_invar]["difference"]) < 1e-12
    for energy_id in ("pot", "tot"):
        assert by_id[energy_id]["comparison"] == "incompatible_potential_gauge"
        assert by_id[energy_id]["potential_gauge_compatible"] is False
        assert "difference" not in by_id[energy_id]


def test_lorentz_mapping_receipt_is_group_qualified_after_magnetic_insertion(tmp_path):
    # Exact R2 P2-3 witness: start with ['b_uni', 'e_uni'], V2 add_source('coil1') ->
    # snapshot order ['b_uni', 'e_uni', 'coil1'] while native packet groups
    # magnetic_sources=['b_uni', 'coil1'] and electric_sources=['e_uni'].
    store, root = _import_lorentz(tmp_path)
    p_coil = _write(
        tmp_path / "p_coil.json",
        {
            "proposal_version": 2,
            "proposal_id": "prop-add-coil1",
            "parent": root,
            "revision_id": "with-coil1",
            "category": "structural_change",
            "operation": "add_source",
            "target_id": "coil1",
            "expected_role": "source",
            "scenario_intent": "teacher_hypothesis",
            "provenance": _origin("Add coil"),
            "source": {
                "type": "circular_current_loop",
                "center_m": [0.0, 0.0, 2.0],
                "normal": [0.0, 0.0, 1.0],
                "radius_m": 1.0,
                "current_A": 5.0,
            },
        },
    )
    d = store.revise(p_coil)
    assert d["status"] == "accepted"

    inv = _write(
        tmp_path / "inv_m.json",
        {
            "investigation_version": 1,
            "id": "obs-m",
            "model_id": "lor-model",
            "observations": [
                {"id": "pos_end", "type": "trajectory_sample", "particle_id": "ion", "quantity": "position", "sample_index": 5}
            ],
        },
    )
    ana = _write(
        tmp_path / "ana_m.json",
        {
            "analysis_version": 1,
            "id": "ana-m",
            "mode": "trajectory",
            "duration_s": 0.2,
            "samples": 6,
            "checks": {
                "position_atol_m": 1e-10,
                "velocity_atol_m_s": 1e-10,
                "rtol": 1e-11,
                "max_normalized_energy_drift": 1e-8,
            },
        },
    )
    pres = _write(tmp_path / "pres_m.json", {"presentation_version": 1, "id": "v", "bounds_m": [-3, 3, -3, 3, -3, 3]})
    ref = _write(tmp_path / "ref_coil.json", d["reference"])
    run_dir = tmp_path / "run-coil"
    assert model_runs.execute(store.path, ref, inv, ana, pres, run_dir, run_id="r-coil")["status"] == "complete"
    mapping = json.loads((run_dir / "mapping.json").read_text(encoding="utf-8"))
    packet = json.loads((run_dir / "native/packet.json").read_text(encoding="utf-8"))
    assert [s["id"] for s in packet["magnetic_sources"]] == ["b_uni", "coil1"]
    assert [s["id"] for s in packet["electric_sources"]] == ["e_uni"]
    assert mapping["sources"] == {
        "magnetic_sources": {"b_uni": 0, "coil1": 1},
        "electric_sources": {"e_uni": 0},
    }
    assert mapping["revision_source_order"] == {"b_uni": 0, "e_uni": 1, "coil1": 2}
    model_runs.inspect_run(run_dir)


def test_lorentz_present_run_honors_bounds_and_entity_order_overrides(tmp_path, monkeypatch):
    pytest.importorskip("pyvista")
    doc = _lorentz_source_doc()
    doc["particles"].append({
        "id": "ion2",
        "mass_kg": 1.0,
        "charge_C": -1.0,
        "position_m": [0.0, 0.5, 0.0],
        "velocity_m_s": [0.5, 0.0, 0.0],
    })
    store, root = _import_lorentz(tmp_path, doc=doc)
    inv = _write(
        tmp_path / "inv.json",
        {
            "investigation_version": 1,
            "id": "obs",
            "model_id": "lor-model",
            "observations": [
                {"id": "p1", "type": "trajectory_sample", "particle_id": "ion", "quantity": "position", "sample_index": 2}
            ],
        },
    )
    ana = _write(
        tmp_path / "ana.json",
        {
            "analysis_version": 1,
            "id": "ana",
            "mode": "trajectory",
            "duration_s": 0.2,
            "samples": 5,
            "checks": {
                "position_atol_m": 1e-10,
                "velocity_atol_m_s": 1e-10,
                "rtol": 1e-11,
                "max_normalized_energy_drift": 1e-8,
            },
        },
    )
    pres = _write(tmp_path / "pres.json", {"presentation_version": 1, "id": "v", "bounds_m": [-2, 2, -2, 2, -2, 2]})
    ref = _write(tmp_path / "ref.json", root)
    run_dir = tmp_path / "run-pres"
    assert model_runs.execute(store.path, ref, inv, ana, pres, run_dir, run_id="r-pres")["status"] == "complete"

    # Override bounds_m and reverse particle/source entity_order.
    override_pres = _write(
        tmp_path / "pres_override.json",
        {
            "presentation_version": 1,
            "id": "v-override",
            "bounds_m": [-5.0, 5.0, -4.0, 4.0, -3.0, 3.0],
            "entity_order": ["ion2", "e_uni", "ion", "b_uni"],
        },
    )
    import emfeeld.lorentz_view as lv
    captured = {}
    orig_render = lv.render_lorentz_pyvista

    def _spy(pres_data, *args, **kwargs):
        captured["bounds_m"] = pres_data.bounds_m
        captured["traj_ids"] = [t.id for t in pres_data.trajectories]
        captured["source_ids"] = [s.id for s in pres_data.sources]
        return orig_render(pres_data, *args, **kwargs)

    monkeypatch.setattr(lv, "render_lorentz_pyvista", _spy)
    shot_dir = tmp_path / "shot-override"
    model_runs.present_run(run_dir, presentation_path=override_pres, sample_index=2, screenshot_directory=shot_dir)
    assert captured["bounds_m"] == (-5.0, 5.0, -4.0, 4.0, -3.0, 3.0)
    assert captured["traj_ids"] == ["ion2", "ion"]
    assert captured["source_ids"] == ["e_uni", "b_uni"]
    assert (shot_dir / "frame.png").is_file() and (shot_dir / "frame.png").stat().st_size > 0


def test_capabilities_lists_magnetic_and_lorentz_named_model_workflow():
    caps = get_capabilities()
    nm = caps["named_model_workflow"]
    assert nm["supported_kinds"] == ["electric", "gravity", "static_magnetic_field", "static_electromagnetic_field", "lorentz_motion"]
    assert "proposal_version 1, 2, and 3" in nm["model_apply_proposals"]
    assert nm["static_magnetic_field"]["recorded_preview"] is False
    assert nm["lorentz_motion"]["recorded_preview"] is True

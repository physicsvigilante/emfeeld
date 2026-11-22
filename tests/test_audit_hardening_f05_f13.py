"""Regression tests for Issue #85 audit findings F05–F13 (PR #84)."""
from __future__ import annotations

from copy import deepcopy
import importlib.util
import json
import math
from pathlib import Path
import subprocess
import sys

import pytest

from emfeeld import model_runs, sweeps
from emfeeld.model_revisions import ModelStore, RevisionError, decode, encode, sha256

ROOT = Path(__file__).resolve().parents[1]
ORIGIN = {"origin": "supplied_fact", "reason": "Audit witness", "evidence": "Issue #85 regression"}
INTERPRETATION = {
    "statement": "Audit witness model",
    "assumptions": ["Fixed prescribed sources"],
    "requirements": ["fixed_prescribed_sources", "independent_nonrelativistic_test_particles"],
    "unresolved": [],
    "scenario_intent": "illustrative_exploration",
}
STATIC = {"analysis_version": 1, "id": "static", "mode": "static"}
MOTION = {
    "analysis_version": 1,
    "id": "motion",
    "mode": "trajectory",
    "duration_s": 1.0,
    "samples": 2,
    "checks": {
        "position_atol_m": 1e-9,
        "velocity_atol_m_s": 1e-9,
        "rtol": 1e-10,
        "max_normalized_energy_drift": 1e-8,
    },
}


def _w(path: Path, value) -> Path:
    path.write_bytes(encode(value))
    return path


def _import_model(d: Path, doc: dict, source_ids, particle_ids, computed_inputs=None):
    src = _w(d / "source.json", doc)
    assign = dict(
        import_version=1,
        model_id="m",
        revision_id="root",
        source_sha256=sha256(src.read_bytes()),
        source_ids=source_ids,
        particle_ids=particle_ids,
        default_origin=ORIGIN,
        interpretation=INTERPRETATION,
    )
    if computed_inputs is not None:
        assign["computed_inputs"] = computed_inputs
    return ModelStore.import_legacy(src, _w(d / "assignment.json", assign), d / "store")


def _run(d: Path, store: ModelStore, ref: dict, observations, analysis: dict, label: str):
    inv = {"investigation_version": 1, "id": "ask", "model_id": ref["model_id"], "observations": observations}
    pres = {"presentation_version": 1, "id": "view", "bounds_m": [-2, 2, -2, 2, -2, 2]}
    paths = [
        _w(d / f"{label}-{name}.json", data)
        for name, data in (("ref", ref), ("inv", inv), ("analysis", analysis), ("view", pres))
    ]
    out = d / label
    return model_runs.execute(store.path, *paths, out, run_id=label), out


def _lorentz_doc(mass=1.0, speed=1.0, electric=None, b_vec=(0.0, 0.0, 0.0)):
    return {
        "model_version": 1,
        "kind": "lorentz_motion",
        "magnetic_sources": [{"id": "b", "type": "uniform_magnetic_field", "B_T": list(b_vec)}],
        "electric_sources": electric or [],
        "particles": [
            {"id": "p", "mass_kg": mass, "charge_C": 1.0, "position_m": [0.0, 0.0, 0.0], "velocity_m_s": [speed, 0.0, 0.0]}
        ],
        "time": {"duration_s": 1.0, "samples": 2},
    }


def test_f05_lorentz_energy_gate_rejects_unresolved_precision_and_moving_zero_scale(tmp_path):
    # Witness A: cancelling uniform E fields with 1e20 V constant potential offset -> resolution_ratio >> 1e-8.
    doc_a = _lorentz_doc(
        electric=[
            {"id": "e1", "type": "uniform", "field_N_C": [1.0, 0.0, 0.0], "origin_m": [0.0, 0.0, 0.0]},
            {"id": "e2", "type": "uniform", "field_N_C": [-1.0, 0.0, 0.0], "origin_m": [-1e20, 0.0, 0.0]},
        ]
    )
    dir_a = tmp_path / "f05a"
    dir_a.mkdir()
    store_a, ref_a = _import_model(dir_a, doc_a, ["b", "e1", "e2"], ["p"])
    obs = [{"id": "K", "type": "trajectory_sample", "particle_id": "p", "quantity": "kinetic_energy", "sample_index": 1}]
    sum_a, _ = _run(dir_a, store_a, ref_a, obs, MOTION, "run-a")
    assert sum_a["status"] == "partial"
    assert sum_a["numerical_checks_passed"] is False
    assert sum_a["render_ready"] is False
    assert sum_a["energy_checks"]["p"]["status"] == "unresolved_precision"

    # Witness B: moving particle with mass = ulp(0.0), v = [2,0,0] -> K = [0,0], unresolved_zero_scale.
    doc_b = _lorentz_doc(mass=math.ulp(0.0), speed=2.0)
    dir_b = tmp_path / "f05b"
    dir_b.mkdir()
    store_b, ref_b = _import_model(dir_b, doc_b, ["b"], ["p"])
    sum_b, _ = _run(dir_b, store_b, ref_b, obs, MOTION, "run-b")
    assert sum_b["status"] == "partial"
    assert sum_b["numerical_checks_passed"] is False
    assert sum_b["render_ready"] is False
    assert sum_b["energy_checks"]["p"]["status"] == "unresolved_zero_scale"


def test_f06_electric_and_gravity_named_comparisons_guard_potential_gauge(tmp_path):
    scene = {
        "schema_version": 1,
        "title": "Gauge witness",
        "kind": "electric",
        "sources": [{"type": "uniform", "field_N_C": [1.0, 0.0, 0.0], "origin_m": [0.0, 0.0, 0.0]}],
        "particles": [],
        "bounds_m": [-2, 2, -2, 2, -2, 2],
    }
    store, ref = _import_model(tmp_path, scene, ["old"], [])
    old = store.read(ref)[0]["entities"]["old"]["properties"]
    prop = {
        "proposal_version": 3,
        "proposal_id": "replace-origin",
        "parent": ref,
        "revision_id": "shifted",
        "category": "atomic_change",
        "scenario_intent": "teacher_hypothesis",
        "changes": [
            {
                "operation": "remove_source",
                "category": "structural_change",
                "target_id": "old",
                "expected_role": "source",
                "expected_source": old,
                "provenance": ORIGIN,
            },
            {
                "operation": "add_source",
                "category": "structural_change",
                "target_id": "new",
                "expected_role": "source",
                "source": {"type": "uniform", "field_N_C": [1.0, 0.0, 0.0], "origin_m": [1.0, 0.0, 0.0]},
                "provenance": ORIGIN,
            },
        ],
    }
    dec = store.revise(_w(tmp_path / "prop.json", prop))
    assert dec["status"] == "accepted"
    obs = [
        {"id": "V", "type": "potential", "position_m": [0.0, 0.0, 0.0]},
        {"id": "E", "type": "field", "position_m": [0.0, 0.0, 0.0]},
        {"id": "dV", "type": "potential_difference", "from_m": [0.0, 0.0, 0.0], "to_m": [1.0, 0.0, 0.0]},
    ]
    _, left = _run(tmp_path, store, ref, obs, STATIC, "baseline")
    _, right = _run(tmp_path, store, dec["reference"], obs, STATIC, "variant")
    cmp = model_runs.compare_runs(left, right)
    by_id = {row["id"]: row for row in cmp["measurements"]}
    assert by_id["V"]["comparison"] == "incompatible_potential_gauge"
    assert by_id["V"]["potential_gauge_compatible"] is False
    assert "difference" not in by_id["V"]
    assert by_id["E"]["comparison"] == "variant_minus_baseline"
    assert by_id["E"]["difference"] == [0.0, 0.0, 0.0]
    assert by_id["dV"]["comparison"] == "variant_minus_baseline"
    assert by_id["dV"]["difference"] == 0.0


def test_f07_new_computed_receipt_cannot_depend_on_stale_property(tmp_path):
    scene = {
        "schema_version": 1,
        "title": "Transitive stale witness",
        "kind": "gravity",
        "sources": [
            {"type": "point", "mass_kg": 1.0, "center_m": [0.0, 0.0, 0.0]},
            {"type": "point", "mass_kg": 1.0, "center_m": [0.0, 2.0, 0.0]},
        ],
        "particles": [{"mass_kg": 2.0, "position_m": [1.0, 0.0, 0.0], "velocity_m_s": [0.0, 0.0, 0.0]}],
        "duration_s": 1.0,
        "bounds_m": [-3, 3, -3, 3, -3, 3],
    }
    computed_b = [
        {
            "target_id": "B",
            "property": "mass_kg",
            "provenance": {"origin": "computed_result", "reason": "2*A.mass", "evidence": "receipt"},
            "receipt": {
                "computation_id": "c0",
                "method": "2 * A.mass_kg",
                "unit": "kg",
                "inputs": [{"target_id": "A", "property": "mass_kg", "value": 1.0}],
                "output": {"target_id": "B", "property": "mass_kg", "value": 2.0},
                "check": {"passed": True, "method": "direct", "evidence": "2*1=2"},
            },
        }
    ]
    store, root = _import_model(tmp_path, scene, ["A", "C"], ["B"], computed_inputs=computed_b)
    p_a = _w(
        tmp_path / "p_a.json",
        {
            "proposal_version": 1,
            "proposal_id": "edit-A",
            "parent": root,
            "revision_id": "A-3",
            "category": "component_property",
            "target_id": "A",
            "expected_role": "source",
            "property": "mass_kg",
            "expected_value": 1.0,
            "value": 3.0,
            "scenario_intent": "teacher_hypothesis",
            "provenance": ORIGIN,
        },
    )
    d_a = store.revise(p_a)
    assert d_a["status"] == "accepted"

    # Attempting to compute C.mass_kg from stale B.mass_kg must be rejected.
    p_c = _w(
        tmp_path / "p_c.json",
        {
            "proposal_version": 1,
            "proposal_id": "edit-C-from-stale-B",
            "parent": d_a["reference"],
            "revision_id": "C-4",
            "category": "component_property",
            "target_id": "C",
            "expected_role": "source",
            "property": "mass_kg",
            "expected_value": 1.0,
            "value": 4.0,
            "scenario_intent": "teacher_hypothesis",
            "provenance": {"origin": "computed_result", "reason": "2*B.mass", "evidence": "receipt"},
            "computation": {
                "computation_id": "c1",
                "method": "2 * B.mass_kg",
                "unit": "kg",
                "inputs": [{"target_id": "B", "property": "mass_kg", "value": 2.0}],
                "output": {"target_id": "C", "property": "mass_kg", "value": 4.0},
                "check": {"passed": True, "method": "direct", "evidence": "2*2=4"},
            },
        },
    )
    d_c = store.revise(p_c)
    assert d_c["status"] == "rejected" and d_c["code"] == "stale_computation"


def test_f08_compare_runs_preserves_rejected_and_partial_run_status(tmp_path):
    # Witness A: rejected operand retains declared observation row + rejected status + CLI exit 1.
    dir_a = tmp_path / "f08a"
    dir_a.mkdir()
    store, ref = _import_model(dir_a, _lorentz_doc(), ["b"], ["p"])
    obs = [{"id": "x", "type": "trajectory_sample", "particle_id": "p", "quantity": "position", "sample_index": 1}]
    _, left = _run(dir_a, store, ref, obs, MOTION, "left")
    bad = deepcopy(MOTION)
    bad["samples"] = 1
    s_bad, right = _run(dir_a, store, ref, obs, bad, "right")
    assert s_bad["status"] == "rejected"
    cmp_a = model_runs.compare_runs(left, right)
    assert cmp_a["status"] == "rejected"
    assert cmp_a["right_status"] == "rejected"
    assert len(cmp_a["measurements"]) == 1
    assert cmp_a["measurements"][0]["id"] == "x"
    assert cmp_a["measurements"][0]["comparison"] == "not_available"
    assert cmp_a["measurements"][0]["variant_status"] == "rejected"
    assert model_runs.main(["compare", str(left), str(right)]) == 1

    # Witness B: partial energy-check failure propagates to comparison status + CLI exit 1.
    dir_b = tmp_path / "f08b"
    dir_b.mkdir()
    store_b, ref_b = _import_model(dir_b, _lorentz_doc(b_vec=(0.0, 0.0, 1.0)), ["b"], ["p"])
    obs_b = [{"id": "x", "type": "trajectory_sample", "particle_id": "p", "quantity": "position", "sample_index": 10}]
    ana_ok = {
        "analysis_version": 1,
        "id": "ok",
        "mode": "trajectory",
        "duration_s": 0.5,
        "samples": 11,
        "checks": {"position_atol_m": 1e-9, "velocity_atol_m_s": 1e-9, "rtol": 1e-10, "max_normalized_energy_drift": 1e-8},
    }
    ana_tight = deepcopy(ana_ok)
    ana_tight["id"] = "tight"
    ana_tight["checks"]["max_normalized_energy_drift"] = 1e-25
    _, run_ok = _run(dir_b, store_b, ref_b, obs_b, ana_ok, "ok")
    s_tight, run_tight = _run(dir_b, store_b, ref_b, obs_b, ana_tight, "tight")
    assert s_tight["status"] == "partial" and s_tight["numerical_checks_passed"] is False
    cmp_b = model_runs.compare_runs(run_ok, run_tight)
    assert cmp_b["status"] == "partial"
    assert cmp_b["right_numerical_checks_passed"] is False
    assert model_runs.main(["compare", str(run_ok), str(run_tight)]) == 1


def test_f09_compare_runs_overflow_returns_typed_unavailable_and_valid_json(tmp_path):
    doc = {
        "model_version": 1,
        "kind": "static_magnetic_field",
        "sources": [{"id": "B", "type": "uniform_magnetic_field", "B_T": [-1e308, 0.0, 0.0]}],
        "probes": [{"id": "p", "position_m": [0.0, 0.0, 0.0]}],
    }
    store, ref = _import_model(tmp_path, doc, ["B"], [])
    p = _w(
        tmp_path / "flip.json",
        {
            "proposal_version": 1,
            "proposal_id": "flip-B",
            "parent": ref,
            "revision_id": "B-pos",
            "category": "external_input",
            "target_id": "B",
            "expected_role": "source",
            "property": "B_T",
            "expected_value": [-1e308, 0.0, 0.0],
            "value": [1e308, 0.0, 0.0],
            "scenario_intent": "illustrative_exploration",
            "provenance": ORIGIN,
        },
    )
    dec = store.revise(p)
    assert dec["status"] == "accepted"
    obs = [{"id": "p", "type": "magnetic_field", "position_m": [0.0, 0.0, 0.0]}]
    _, left = _run(tmp_path, store, ref, obs, STATIC, "left")
    _, right = _run(tmp_path, store, dec["reference"], obs, STATIC, "right")
    cmp = model_runs.compare_runs(left, right)
    assert cmp["status"] == "partial"
    row = cmp["measurements"][0]
    assert row["comparison"] == "numerical_range_error"
    assert row["difference"] is None
    # Strict JSON serialization succeeds with allow_nan=False.
    assert json.loads(encode(cmp).decode("utf-8"))["measurements"][0]["difference"] is None


def test_f10_and_f11_semantic_inspection_rejects_misbound_results_and_tampered_sweeps(tmp_path):
    sys.path.insert(0, str(ROOT / "tests"))
    from test_sweeps import go, setup_case

    # F10: misbound result row id/position after manifest regeneration must fail inspect_run.
    d10 = tmp_path / "f10"
    d10.mkdir()
    store10, _, spec10 = setup_case(d10)
    rep10 = go(d10, store10, spec10)
    member10 = d10 / "sweep-output" / rep10["members"][0]["run_path"]
    res_p = member10 / "native/result.json"
    native = decode(res_p.read_bytes())
    native["results"][0]["id"] = "other-probe"
    native["results"][0]["position_m"] = [9, 9, 9]
    res_p.write_bytes(encode(native))
    (member10 / "integrity.json").write_bytes(encode({"files": model_runs._inventory(member10)}))
    with pytest.raises(RevisionError, match="disagrees with generated packet"):
        model_runs.inspect_run(member10)

    # F11: tampered member value and saved comparison after manifest regeneration must fail inspect_sweep.
    d11 = tmp_path / "f11"
    d11.mkdir()
    store11, _, spec11 = setup_case(d11)
    rep11 = go(d11, store11, spec11)
    sweep11 = d11 / "sweep-output"
    summary_p = sweep11 / "summary.json"
    summary_data = decode(summary_p.read_bytes())
    summary_data["members"][0]["value"] = 12345
    summary_p.write_bytes(encode(summary_data))
    (sweep11 / "integrity.json").write_bytes(encode({"files": sweeps._inventory(sweep11)}))
    with pytest.raises(RevisionError, match="disagrees with sweep spec"):
        sweeps.inspect_sweep(sweep11)

    # Also test tampered comparison.json with untouched summary.json.
    d11b = tmp_path / "f11b"
    d11b.mkdir()
    store11b, _, spec11b = setup_case(d11b)
    rep11b = go(d11b, store11b, spec11b)
    sweep11b = d11b / "sweep-output"
    cmp_p = sweep11b / rep11b["members"][0]["comparison_path"]
    cmp_data = decode(cmp_p.read_bytes())
    cmp_data["measurements"][0]["difference"] = [12345, 12345, 12345]
    cmp_p.write_bytes(encode(cmp_data))
    (sweep11b / "integrity.json").write_bytes(encode({"files": sweeps._inventory(sweep11b)}))
    with pytest.raises(RevisionError, match="saved comparison disagrees"):
        sweeps.inspect_sweep(sweep11b)


def test_f12_and_f13_verification_strict_json_and_output_safety(tmp_path):
    spec = importlib.util.spec_from_file_location("strict_io_test", ROOT / "verification/_strict_io.py")
    strict_io = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(strict_io)

    # F12: underflow, duplicate key, and bool-vs-number coercion all refused.
    p_under = tmp_path / "under.json"
    p_under.write_text('{"x": 1e-400}', encoding="utf-8")
    with pytest.raises(ValueError, match="not representable as finite float64"):
        strict_io.read_strict_json(p_under)

    p_dup = tmp_path / "dup.json"
    p_dup.write_text('{"kind": "gravity", "kind": "electric"}', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate JSON key"):
        strict_io.read_strict_json(p_dup)

    assert strict_io.exact_json_equal([False, 0.0, 0.0], [0.0, 0.0, 0.0]) is False
    assert strict_io.exact_json_equal([0, 0.0, 0.0], [0.0, 0.0, 0.0]) is True

    # F13: writing a verification report inside a sealed run directory is refused before writing.
    store, ref = _import_model(tmp_path, _lorentz_doc(), ["b"], ["p"])
    obs = [{"id": "x", "type": "trajectory_sample", "particle_id": "p", "quantity": "position", "sample_index": 1}]
    _, run_dir = _run(tmp_path, store, ref, obs, MOTION, "sealed-run")
    sealed_child = run_dir / "verification.json"
    with pytest.raises(ValueError):
        strict_io.write_report_json(sealed_child, {"passed": True})
    assert not sealed_child.exists()
    model_runs.inspect_run(run_dir)

    # End-to-end CLI check on check_zero_energy_run.py refusing a sealed-run destination.
    proc = subprocess.run(
        [sys.executable, str(ROOT / "verification/check_zero_energy_run.py"), str(tmp_path), "--output", str(sealed_child)],
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0
    assert not sealed_child.exists()
    model_runs.inspect_run(run_dir)

"""Regression tests for Issue #85 audit findings F05–F13 (PR #84)."""
from __future__ import annotations

from copy import deepcopy
import importlib.util
import json
import math
from pathlib import Path
import shutil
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

    # Witness B: moving particle with mass = ulp(0.0), v = [2,0,0] -> K = 2*ulp(0.0) = 1e-323 J (F04),
    # which still has resolution_ratio = 2.0 > 1e-4 -> unresolved_precision (partial, render_ready=False).
    doc_b = _lorentz_doc(mass=math.ulp(0.0), speed=2.0)
    dir_b = tmp_path / "f05b"
    dir_b.mkdir()
    store_b, ref_b = _import_model(dir_b, doc_b, ["b"], ["p"])
    sum_b, _ = _run(dir_b, store_b, ref_b, obs, MOTION, "run-b")
    assert sum_b["status"] == "partial"
    assert sum_b["numerical_checks_passed"] is False
    assert sum_b["render_ready"] is False
    assert sum_b["energy_checks"]["p"]["status"] == "unresolved_precision"

    # Witness C: moving zero-energy-scale trajectory (v != 0, K = U = 0) rejected as unresolved_zero_scale.
    fake_pkt = _lorentz_doc(mass=1.0, speed=1.0)
    fake_report = {
        "trajectories": [{
            "id": "p",
            "status": "ok",
            "time_s": [0.0, 1.0],
            "position_m": [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
            "velocity_m_s": [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
            "kinetic_J": [0.0, 0.0],
            "potential_J": [0.0, 0.0],
            "evaluations": 1,
        }]
    }
    checks_c, ok_c = model_runs._evaluate_lorentz_energy_checks(fake_pkt, fake_report, 1e-4)
    assert ok_c is False
    assert checks_c["p"]["status"] == "unresolved_zero_scale"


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

    # P2-4a: oversized integer outside finite float64 range is rejected by read_strict_json.
    p_bigint = tmp_path / "bigint.json"
    p_bigint.write_text('{"x": ' + ('9' * 341) + '}', encoding="utf-8")
    with pytest.raises(ValueError, match="outside finite float64 range"):
        strict_io.read_strict_json(p_bigint)

    # P3: protect_report_output never initializes the emfeeld physics package.
    probe_code = (
        "import sys; sys.path.insert(0, r'" + str(ROOT / "verification") + "'); "
        "import _strict_io; _strict_io.protect_report_output(r'" + str(tmp_path / "fresh.json") + "'); "
        "assert 'emfeeld' not in sys.modules and 'emfeeld.fields' not in sys.modules"
    )
    proc_iso = subprocess.run([sys.executable, "-c", probe_code], capture_output=True, text=True)
    assert proc_iso.returncode == 0, proc_iso.stderr


def test_r2_p2_1_forged_complete_summary_on_failed_lorentz_energy_gate_rejected(tmp_path):
    doc_a = _lorentz_doc(
        electric=[
            {"id": "e1", "type": "uniform", "field_N_C": [1.0, 0.0, 0.0], "origin_m": [0.0, 0.0, 0.0]},
            {"id": "e2", "type": "uniform", "field_N_C": [-1.0, 0.0, 0.0], "origin_m": [-1e20, 0.0, 0.0]},
        ]
    )
    store, ref = _import_model(tmp_path, doc_a, ["b", "e1", "e2"], ["p"])
    obs = [{"id": "K", "type": "trajectory_sample", "particle_id": "p", "quantity": "kinetic_energy", "sample_index": 1}]
    sum_a, run_dir = _run(tmp_path, store, ref, obs, MOTION, "run-forged")
    assert sum_a["status"] == "partial" and sum_a["energy_checks"]["p"]["passed"] is False

    forged = dict(sum_a)
    forged.update(
        status="complete",
        execution_complete=True,
        numerical_checks_passed=True,
        energy_drift_within_tolerance=True,
        render_ready=True,
    )
    (run_dir / "summary.json").write_bytes(encode(forged))
    (run_dir / "integrity.json").write_bytes(encode({"files": model_runs._inventory(run_dir)}))
    with pytest.raises(RevisionError, match="summary acceptance flags disagree"):
        model_runs.inspect_run(run_dir)


def test_r2_p2_2_sweep_proposal_target_mutation_rejected(tmp_path):
    sys.path.insert(0, str(ROOT / "tests"))
    from test_sweeps import go, setup_case

    store, _, spec = setup_case(tmp_path)
    rep = go(tmp_path, store, spec)
    sweep_dir = tmp_path / "sweep-output"
    prop_path = sweep_dir / "member-01/proposal.json"
    prop = decode(prop_path.read_bytes())
    prop["target_id"] = "background"
    new_raw = encode(prop)
    prop_path.write_bytes(new_raw)
    summary_path = sweep_dir / "summary.json"
    summary = decode(summary_path.read_bytes())
    summary["members"][0]["proposal_sha256"] = sha256(new_raw)
    summary_path.write_bytes(encode(summary))
    (sweep_dir / "integrity.json").write_bytes(encode({"files": sweeps._inventory(sweep_dir)}))
    with pytest.raises(RevisionError, match="proposal/decision disagrees"):
        sweeps.inspect_sweep(sweep_dir)


def test_r2_p2_3_result_metadata_coupling_and_unit_mutations_rejected(tmp_path):
    # (a) Static electric force run: mutating test_charge_C or unit fails inspect_run.
    scene = {
        "schema_version": 1,
        "title": "Force metadata",
        "kind": "electric",
        "sources": [{"type": "uniform", "field_N_C": [1.0, 0.0, 0.0], "origin_m": [0.0, 0.0, 0.0]}],
        "particles": [],
        "bounds_m": [-2, 2, -2, 2, -2, 2],
    }
    d_e = tmp_path / "elec"
    d_e.mkdir()
    store_e, ref_e = _import_model(d_e, scene, ["e0"], [])
    obs_e = [{"id": "F", "type": "force", "position_m": [0.0, 0.0, 0.0], "test_charge_C": 1.0}]
    _, run_e = _run(d_e, store_e, ref_e, obs_e, STATIC, "force-run")
    res_p = run_e / "native/result.json"
    orig = res_p.read_bytes()
    mut = decode(orig)
    mut["results"][0]["test_charge_C"] = 2.0
    res_p.write_bytes(encode(mut))
    _reseal_nested_and_outer(run_e)
    with pytest.raises(RevisionError, match="test_charge_C disagrees"):
        model_runs.inspect_run(run_e)

    mut_unit = decode(orig)
    mut_unit["results"][0]["unit"] = "V"
    res_p.write_bytes(encode(mut_unit))
    _reseal_nested_and_outer(run_e)
    with pytest.raises(RevisionError, match="unit disagrees"):
        model_runs.inspect_run(run_e)

    # (b) Lorentz run: mutating saved trajectory charge_C fails inspect_run.
    d_l = tmp_path / "lor"
    d_l.mkdir()
    store_l, ref_l = _import_model(d_l, _lorentz_doc(b_vec=(0.0, 0.0, 1.0)), ["b"], ["p"])
    obs_l = [{"id": "pos", "type": "trajectory_sample", "particle_id": "p", "quantity": "position", "sample_index": 1}]
    _, run_l = _run(d_l, store_l, ref_l, obs_l, MOTION, "lor-run")
    res_l = run_l / "native/result.json"
    mut_l = decode(res_l.read_bytes())
    mut_l["trajectories"][0]["charge_C"] = 2.0
    res_l.write_bytes(encode(mut_l))
    (run_l / "integrity.json").write_bytes(encode({"files": model_runs._inventory(run_l)}))
    with pytest.raises(RevisionError, match="particle metadata disagrees"):
        model_runs.inspect_run(run_l)


def test_r2_p2_4_check_sweep_runs_rejects_boolean_coordinate_in_scene(tmp_path):
    sys.path.insert(0, str(ROOT / "tests"))
    from test_sweeps import go, setup_case

    store, _, spec = setup_case(tmp_path)
    go(tmp_path, store, spec)
    sweep_dir = tmp_path / "sweep-output"
    # Replace a 0.0 coordinate in baseline packet and echoed result input with JSON false.
    for rel in ("baseline/native/packet.json", "baseline/native/result.json"):
        p = sweep_dir / rel
        data = decode(p.read_bytes())
        target_scene = data["scene"] if "scene" in data else data["input"]["scene"]
        target_scene["sources"][0]["center_m"][0] = False
        p.write_bytes(encode(data))

    spec_mod = importlib.util.spec_from_file_location("check_sweep_runs_t1", ROOT / "verification/check_sweep_runs.py")
    checker = importlib.util.module_from_spec(spec_mod)
    spec_mod.loader.exec_module(checker)
    with pytest.raises(ValueError, match="finite non-boolean JSON number"):
        checker.verify(sweep_dir, "T1")


def test_r3_p2_1_electric_partial_relabelled_complete_rejected(tmp_path):
    scene = {
        "schema_version": 1,
        "title": "Point singularity",
        "kind": "electric",
        "sources": [{"type": "point", "charge_C": 1e-9, "center_m": [0.0, 0.0, 0.0]}],
        "particles": [],
        "bounds_m": [-2, 2, -2, 2, -2, 2],
    }
    store, ref = _import_model(tmp_path, scene, ["q0"], [])
    obs = [{"id": "probe", "type": "field", "position_m": [0.0, 0.0, 0.0]}]
    summary, run_dir = _run(tmp_path, store, ref, obs, STATIC, "partial-elec")
    assert summary["status"] == "partial" and summary["request_statuses"] == {"probe": "domain_error"}
    forged = dict(summary)
    forged.update(status="complete", execution_complete=True, render_ready=True)
    (run_dir / "summary.json").write_bytes(encode(forged))
    (run_dir / "integrity.json").write_bytes(encode({"files": model_runs._inventory(run_dir)}))
    with pytest.raises(RevisionError, match="summary acceptance flags disagree"):
        model_runs.inspect_run(run_dir)


def test_r3_p2_2_lorentz_interior_timestamp_mutation_rejected(tmp_path):
    store, ref = _import_model(tmp_path, _lorentz_doc(b_vec=(0.0, 0.0, 1.0)), ["b"], ["p"])
    ana = {
        "analysis_version": 1,
        "id": "grid",
        "mode": "trajectory",
        "duration_s": 1.0,
        "samples": 11,
        "checks": {"position_atol_m": 1e-9, "velocity_atol_m_s": 1e-9, "rtol": 1e-10, "max_normalized_energy_drift": 1e-8},
    }
    obs = [{"id": "end", "type": "trajectory_sample", "particle_id": "p", "quantity": "position", "sample_index": 10}]
    _, run_dir = _run(tmp_path, store, ref, obs, ana, "lor-grid")
    res_p = run_dir / "native/result.json"
    mut = decode(res_p.read_bytes())
    mut["trajectories"][0]["time_s"][5] = 0.55
    res_p.write_bytes(encode(mut))
    (run_dir / "integrity.json").write_bytes(encode({"files": model_runs._inventory(run_dir)}))
    with pytest.raises(RevisionError, match="time grid or initial state disagrees"):
        model_runs.inspect_run(run_dir)


def test_r3_p2_3_check_sweep_runs_rejects_boolean_observation_coord_and_result_value(tmp_path):
    sys.path.insert(0, str(ROOT / "tests"))
    from test_sweeps import go, setup_case

    spec_mod = importlib.util.spec_from_file_location("check_sweep_runs_r3", ROOT / "verification/check_sweep_runs.py")
    checker = importlib.util.module_from_spec(spec_mod)
    spec_mod.loader.exec_module(checker)

    # Case 1: Boolean in observation position_m (packet + echoed result + result row).
    d1 = tmp_path / "obs-bool"
    d1.mkdir()
    store1, _, spec1 = setup_case(d1)
    go(d1, store1, spec1)
    sw1 = d1 / "sweep-output"
    for rel in ("baseline/native/packet.json", "baseline/native/result.json"):
        p = sw1 / rel
        data = decode(p.read_bytes())
        obs_list = data["observations"] if "observations" in data else data["input"]["observations"]
        obs_list[0]["position_m"][1] = False
        if "results" in data:
            data["results"][0]["position_m"][1] = False
        p.write_bytes(encode(data))
    with pytest.raises(ValueError, match="finite non-boolean JSON number"):
        checker.verify(sw1, "T1")

    # Case 2: Boolean in result value.
    d2 = tmp_path / "val-bool"
    d2.mkdir()
    store2, _, spec2 = setup_case(d2)
    go(d2, store2, spec2)
    sw2 = d2 / "sweep-output"
    rp = sw2 / "baseline/native/result.json"
    rdata = decode(rp.read_bytes())
    rdata["results"][0]["value"][1] = False
    rp.write_bytes(encode(rdata))
    with pytest.raises(ValueError, match="finite non-boolean JSON number"):
        checker.verify(sw2, "T1")


def test_r3_p2_4_missing_required_unit_rejected_and_comparisons_fail_closed(tmp_path):
    from emfeeld import study

    scene = {
        "schema_version": 1,
        "title": "Missing unit",
        "kind": "electric",
        "sources": [{"type": "uniform", "field_N_C": [1.0, 0.0, 0.0], "origin_m": [0.0, 0.0, 0.0]}],
        "particles": [],
        "bounds_m": [-2, 2, -2, 2, -2, 2],
    }
    store, ref = _import_model(tmp_path, scene, ["e0"], [])
    obs = [{"id": "E", "type": "field", "position_m": [0.0, 0.0, 0.0]}]
    _, run_dir = _run(tmp_path, store, ref, obs, STATIC, "no-unit")
    res_p = run_dir / "native/result.json"
    mut = decode(res_p.read_bytes())
    del mut["results"][0]["unit"]
    res_p.write_bytes(encode(mut))
    _reseal_nested_and_outer(run_dir)
    with pytest.raises(RevisionError, match="unit disagrees"):
        model_runs.inspect_run(run_dir)

    # study._comparisons also fails closed if unitless rows ever reach it directly.
    malformed = {"results": [{"id": "E", "status": "ok", "value": [1.0, 0.0, 0.0]}]}
    rows = study._comparisons(malformed, malformed)
    assert rows[0]["comparison"] == "not_available"


def test_r3_p2_5_sweep_boolean_zero_member_value_rejected(tmp_path):
    sys.path.insert(0, str(ROOT / "tests"))
    from test_sweeps import go, setup_case

    store, _, spec = setup_case(tmp_path)
    spec["values"] = [0.0]
    go(tmp_path, store, spec)
    sweep_dir = tmp_path / "sweep-output"
    summary_p = sweep_dir / "summary.json"
    summary = decode(summary_p.read_bytes())
    summary["members"][0]["value"] = False
    summary_p.write_bytes(encode(summary))
    (sweep_dir / "integrity.json").write_bytes(encode({"files": sweeps._inventory(sweep_dir)}))
    with pytest.raises(RevisionError, match="identity or value disagrees"):
        sweeps.inspect_sweep(sweep_dir)


def _reseal_nested_and_outer(run_dir):
    native = run_dir / "native"
    nested = native / "integrity.json"
    if nested.is_file():
        old = decode(nested.read_bytes())
        files = {p.name: sha256(p.read_bytes()) for p in sorted(native.iterdir())
                 if p.is_file() and p.name != "integrity.json"}
        nested.write_bytes(encode({"files": files, "scene_sha256": old["scene_sha256"]}))
    (run_dir / "integrity.json").write_bytes(encode({"files": model_runs._inventory(run_dir)}))


def test_r4_p2_1_short_duration_lorentz_duplicate_time_rejected(tmp_path):
    doc = _lorentz_doc(
        electric=[{"id": "e0", "type": "uniform", "field_N_C": [1.0, 0.0, 0.0], "origin_m": [0.0, 0.0, 0.0]}],
        b_vec=(0.0, 0.0, 1.0),
    )
    doc["time"] = {"duration_s": 1e-11, "samples": 11}
    store, ref = _import_model(tmp_path, doc, ["b", "e0"], ["p"])
    obs = [{"id": "final_pos", "type": "trajectory_sample", "particle_id": "p", "quantity": "position", "sample_index": 10}]
    analysis = {
        "analysis_version": 1,
        "id": "short-lorentz",
        "mode": "trajectory",
        "duration_s": 1e-11,
        "samples": 11,
        "checks": {
            "position_atol_m": 1e-6,
            "velocity_atol_m_s": 1e-6,
            "rtol": 1e-6,
            "max_normalized_energy_drift": 1e-4,
        },
    }
    summary, run_dir = _run(tmp_path, store, ref, obs, analysis, "short-lorentz")
    assert summary["status"] == "complete"

    res_p = run_dir / "native/result.json"
    res = decode(res_p.read_bytes())
    res["trajectories"][0]["time_s"][5] = res["trajectories"][0]["time_s"][4]
    res_p.write_bytes(encode(res))
    (run_dir / "integrity.json").write_bytes(encode({"files": model_runs._inventory(run_dir)}))
    with pytest.raises(RevisionError, match="time grid"):
        model_runs.inspect_run(run_dir)


def test_r4_p2_2_deleted_trajectory_checks_and_magnetic_render_ready_rejected(tmp_path):
    # Witness A: deleted trajectory_checks on a 1-particle electric trajectory run.
    scene = {
        "schema_version": 1,
        "title": "Traj checks binding",
        "kind": "electric",
        "sources": [{"type": "uniform", "field_N_C": [1.0, 0.0, 0.0], "origin_m": [0.0, 0.0, 0.0]}],
        "particles": [{
            "mass_kg": 1.0,
            "charge_C": 1.0,
            "position_m": [0.0, 0.0, 0.0],
            "velocity_m_s": [0.0, 0.0, 0.0],
        }],
        "duration_s": 1.0,
        "bounds_m": [-5, 5, -5, 5, -5, 5],
    }
    store, ref = _import_model(tmp_path, scene, ["e0"], ["p0"])
    obs = [{"id": "E", "type": "field", "position_m": [0.0, 0.0, 0.0]}]
    analysis = {
        "analysis_version": 1,
        "id": "traj",
        "mode": "trajectory",
        "duration_s": 1.0,
        "samples": 11,
        "checks": {
            "position_atol_m": 1e-6,
            "velocity_atol_m_s": 1e-6,
            "rtol": 1e-6,
            "max_normalized_energy_drift": 1e-4,
        },
    }
    summary, run_dir = _run(tmp_path, store, ref, obs, analysis, "traj-run")
    assert summary["status"] == "complete"
    checks_p = run_dir / "native/checks.json"
    checks = decode(checks_p.read_bytes())
    checks["trajectory_checks"] = []
    checks_p.write_bytes(encode(checks))
    # Outer-only reseal fails on nested native inventory.
    (run_dir / "integrity.json").write_bytes(encode({"files": model_runs._inventory(run_dir)}))
    with pytest.raises(RevisionError, match="nested native inventory"):
        model_runs.inspect_run(run_dir)
    # Even if nested inventory is also resealed, missing trajectory_checks fails.
    _reseal_nested_and_outer(run_dir)
    with pytest.raises(RevisionError, match="trajectory_checks count disagrees"):
        model_runs.inspect_run(run_dir)

    # Legitimate zero-particle static run still passes inspect_run.
    empty_scene = {
        "schema_version": 1,
        "title": "Zero particle static",
        "kind": "electric",
        "sources": [{"type": "uniform", "field_N_C": [1.0, 0.0, 0.0], "origin_m": [0.0, 0.0, 0.0]}],
        "particles": [],
        "bounds_m": [-2, 2, -2, 2, -2, 2],
    }
    d_zero = tmp_path / "zero"
    d_zero.mkdir()
    store0, ref0 = _import_model(d_zero, empty_scene, ["e0"], [])
    s0, r0 = _run(d_zero, store0, ref0, obs, STATIC, "zero-run")
    assert s0["status"] == "complete"
    model_runs.inspect_run(r0)

    # Witness B: static_magnetic_field run with summary.render_ready forged to True.
    mag_doc = {
        "model_version": 1,
        "kind": "static_magnetic_field",
        "sources": [{"id": "b0", "type": "uniform_magnetic_field", "B_T": [0.0, 0.0, 1.0]}],
        "probes": [{"id": "B0", "position_m": [0.0, 0.0, 0.0]}],
    }
    d_mag = tmp_path / "mag"
    d_mag.mkdir()
    mstore, mref = _import_model(d_mag, mag_doc, ["b0"], [])
    mobs = [{"id": "B0", "type": "magnetic_field", "position_m": [0.0, 0.0, 0.0]}]
    msum, mrun = _run(d_mag, mstore, mref, mobs, STATIC, "mag-run")
    assert msum["status"] == "complete"
    assert msum["render_ready"] is False
    msum_p = mrun / "summary.json"
    mdata = decode(msum_p.read_bytes())
    mdata["render_ready"] = True
    msum_p.write_bytes(encode(mdata))
    (mrun / "integrity.json").write_bytes(encode({"files": model_runs._inventory(mrun)}))
    with pytest.raises(RevisionError, match="summary acceptance flags disagree"):
        model_runs.inspect_run(mrun)


def test_r4_p2_3_legacy_run_boolean_zero_packet_and_result_rejected(tmp_path):
    scene = {
        "schema_version": 1,
        "title": "Boolean zero guard",
        "kind": "electric",
        "sources": [{"type": "uniform", "field_N_C": [0.0, 0.0, 1.0], "origin_m": [0.0, 0.0, 0.0]}],
        "particles": [{
            "mass_kg": 1.0,
            "charge_C": 1.0,
            "position_m": [0.0, 0.0, 0.0],
            "velocity_m_s": [0.0, 0.0, 0.0],
        }],
        "duration_s": 1.0,
        "bounds_m": [-5, 5, -5, 5, -5, 5],
    }
    store, ref = _import_model(tmp_path, scene, ["e0"], ["p0"])
    obs = [{"id": "E0", "type": "field", "position_m": [1.0, 0.0, 0.0]}]
    _, run_dir = _run(tmp_path, store, ref, obs, STATIC, "bool-zero-base")

    # Case A: packet.json + result.json.input replaces 0.0 with False.
    run_a = tmp_path / "bool-packet"
    shutil.copytree(run_dir, run_a)
    pkt = decode((run_a / "native/packet.json").read_bytes())
    pkt["scene"]["sources"][0]["field_N_C"][0] = False
    (run_a / "native/packet.json").write_bytes(encode(pkt))
    res = decode((run_a / "native/result.json").read_bytes())
    res["input"]["scene"]["sources"][0]["field_N_C"][0] = False
    (run_a / "native/result.json").write_bytes(encode(res))
    (run_a / "integrity.json").write_bytes(encode({"files": model_runs._inventory(run_a)}))
    with pytest.raises(RevisionError, match="native input"):
        model_runs.inspect_run(run_a)

    # Case B: result.json.results[0].position_m[1] replaces 0.0 with False.
    run_b = tmp_path / "bool-pos"
    shutil.copytree(run_dir, run_b)
    res_b = decode((run_b / "native/result.json").read_bytes())
    res_b["results"][0]["position_m"][1] = False
    (run_b / "native/result.json").write_bytes(encode(res_b))
    (run_b / "integrity.json").write_bytes(encode({"files": model_runs._inventory(run_b)}))
    with pytest.raises(RevisionError, match="location disagrees"):
        model_runs.inspect_run(run_b)


def test_r5_p2_1_deleted_or_corrupted_trajectories_npz_rejected_even_if_resealed(tmp_path):
    import numpy as np

    scene = {
        "schema_version": 1,
        "title": "Traj NPZ completeness",
        "kind": "electric",
        "sources": [{"type": "uniform", "field_N_C": [1.0, 0.0, 0.0], "origin_m": [0.0, 0.0, 0.0]}],
        "particles": [{
            "mass_kg": 1.0,
            "charge_C": 1.0,
            "position_m": [0.0, 0.0, 0.0],
            "velocity_m_s": [0.0, 0.0, 0.0],
        }],
        "duration_s": 1.0,
        "bounds_m": [-5, 5, -5, 5, -5, 5],
    }
    store, ref = _import_model(tmp_path, scene, ["e0"], ["p0"])
    obs = [{"id": "E", "type": "field", "position_m": [0.0, 0.0, 0.0]}]
    analysis = {
        "analysis_version": 1,
        "id": "traj",
        "mode": "trajectory",
        "duration_s": 1.0,
        "samples": 11,
        "checks": {
            "position_atol_m": 1e-6,
            "velocity_atol_m_s": 1e-6,
            "rtol": 1e-6,
            "max_normalized_energy_drift": 1e-4,
        },
    }
    summary, run_dir = _run(tmp_path, store, ref, obs, analysis, "traj-npz-base")
    assert summary["status"] == "complete"
    assert summary["render_ready"] is True

    # Witness A: delete native/trajectories.npz and reseal BOTH nested and outer integrity.
    run_del = tmp_path / "traj-npz-deleted"
    shutil.copytree(run_dir, run_del)
    (run_del / "native/trajectories.npz").unlink()
    _reseal_nested_and_outer(run_del)
    with pytest.raises(RevisionError, match="archive inventory is incomplete"):
        model_runs.inspect_run(run_del)

    # Witness B: replace trajectories.npz with an empty archive and reseal BOTH nested and outer integrity.
    run_empty = tmp_path / "traj-npz-empty"
    shutil.copytree(run_dir, run_empty)
    np.savez_compressed(run_empty / "native/trajectories.npz")
    _reseal_nested_and_outer(run_empty)
    with pytest.raises(RevisionError, match="archive inventory disagrees"):
        model_runs.inspect_run(run_empty)


def test_r6_p2_npz_to_observation_mismatch_and_bad_zip_rejected(tmp_path):
    import numpy as np

    scene = {
        "schema_version": 1,
        "title": "Traj NPZ-observation binding",
        "kind": "electric",
        "sources": [{"type": "uniform", "field_N_C": [1.0, 0.0, 0.0], "origin_m": [0.0, 0.0, 0.0]}],
        "particles": [{
            "mass_kg": 1.0,
            "charge_C": 1.0,
            "position_m": [0.0, 0.0, 0.0],
            "velocity_m_s": [0.0, 0.0, 0.0],
        }],
        "duration_s": 1.0,
        "bounds_m": [-5, 5, -5, 5, -5, 5],
    }
    store, ref = _import_model(tmp_path, scene, ["e0"], ["p0"])
    obs = [{
        "id": "final_pos",
        "type": "trajectory_sample",
        "particle_id": "p0",
        "quantity": "position",
        "sample_index": 10,
    }]
    analysis = {
        "analysis_version": 1,
        "id": "traj-obs",
        "mode": "trajectory",
        "duration_s": 1.0,
        "samples": 11,
        "checks": {
            "position_atol_m": 1e-6,
            "velocity_atol_m_s": 1e-6,
            "rtol": 1e-6,
            "max_normalized_energy_drift": 1e-4,
        },
    }
    summary, run_dir = _run(tmp_path, store, ref, obs, analysis, "traj-obs-base")
    assert summary["status"] == "complete"
    assert summary["render_ready"] is True
    model_runs.inspect_run(run_dir)

    # Witness A (P2): mutate noninitial NPZ position while keeping time/initial state/shapes/JSON unchanged,
    # then reseal BOTH nested and outer inventories.
    run_mut = tmp_path / "traj-npz-mutated"
    shutil.copytree(run_dir, run_mut)
    npz_path = run_mut / "native/trajectories.npz"
    with np.load(npz_path, allow_pickle=False) as data:
        arrays = {k: data[k].copy() for k in data.files}
    arrays["p0_position_m"][-1, 0] += 1.0
    np.savez_compressed(npz_path, **arrays)
    _reseal_nested_and_outer(run_mut)
    with pytest.raises(RevisionError, match="trajectory_sample value disagrees") as exc_info:
        model_runs.inspect_run(run_mut)
    assert exc_info.value.code == "invalid_native_run"

    # Witness B (P3): truncated/corrupted ZIP bytes in trajectories.npz raise typed RevisionError.
    run_badzip = tmp_path / "traj-npz-badzip"
    shutil.copytree(run_dir, run_badzip)
    (run_badzip / "native/trajectories.npz").write_bytes(b"PK\x03\x04truncated")
    _reseal_nested_and_outer(run_badzip)
    with pytest.raises(RevisionError, match="recorded trajectory archive invalid") as exc_zip:
        model_runs.inspect_run(run_badzip)
    assert exc_zip.value.code == "invalid_native_run"

    # Witness C (R6 P3): tampered echoed selection metadata on an ok trajectory_sample row is rejected.
    run_sel = tmp_path / "traj-selection-tampered"
    shutil.copytree(run_dir, run_sel)
    res_p = run_sel / "native/result.json"
    res_data = decode(res_p.read_bytes())
    res_data["results"][0]["selection"]["sample_index"] = 0
    res_p.write_bytes(encode(res_data))
    _reseal_nested_and_outer(run_sel)
    with pytest.raises(RevisionError, match="selection disagrees") as exc_sel:
        model_runs.inspect_run(run_sel)
    assert exc_sel.value.code == "invalid_native_run"


def test_r7_p2_partial_run_npz_to_ok_observation_mismatch_rejected(tmp_path):
    import numpy as np

    scene = {
        "schema_version": 1,
        "title": "Partial run NPZ binding",
        "kind": "electric",
        "sources": [{"type": "uniform", "field_N_C": [0.0, 0.0, 0.0], "origin_m": [0.0, 0.0, 0.0]}],
        "particles": [{
            "mass_kg": 1.0,
            "charge_C": 1.0,
            "position_m": [0.0, 0.0, 0.0],
            "velocity_m_s": [1.0, 0.0, 0.0],
        }],
        "duration_s": 1.0,
        "bounds_m": [-5, 5, -5, 5, -5, 5],
    }
    store, ref = _import_model(tmp_path, scene, ["e0"], ["p0"])
    obs = [{
        "id": "final_pos",
        "type": "trajectory_sample",
        "particle_id": "p0",
        "quantity": "position",
        "sample_index": 10,
    }]
    analysis = {
        "analysis_version": 1,
        "id": "partial-tight-energy",
        "mode": "trajectory",
        "duration_s": 1.0,
        "samples": 11,
        "checks": {
            "position_atol_m": 1e-6,
            "velocity_atol_m_s": 1e-6,
            "rtol": 1e-6,
            "max_normalized_energy_drift": 1e-20,
        },
    }
    summary, run_dir = _run(tmp_path, store, ref, obs, analysis, "partial-run")
    assert summary["status"] == "partial"
    assert summary["render_ready"] is False
    assert summary["request_statuses"]["final_pos"] == "ok"
    model_runs.inspect_run(run_dir)

    run_mut = tmp_path / "partial-run-mutated"
    shutil.copytree(run_dir, run_mut)
    npz_path = run_mut / "native/trajectories.npz"
    with np.load(npz_path, allow_pickle=False) as data:
        arrays = {k: data[k].copy() for k in data.files}
    arrays["p0_position_m"][-1, 0] += 1.0
    np.savez_compressed(npz_path, **arrays)
    _reseal_nested_and_outer(run_mut)
    with pytest.raises(RevisionError, match="trajectory_sample value disagrees") as exc_info:
        model_runs.inspect_run(run_mut)
    assert exc_info.value.code == "invalid_native_run"

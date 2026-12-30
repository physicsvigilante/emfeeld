"""Tests for V3 atomic proposals in `emfeeld model apply` and modular `model_runs` plumbing."""
from __future__ import annotations

import ast
import math
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from emfeeld import cli, model_cli, model_runs
from emfeeld.model_revisions import ModelStore, RevisionError, decode, encode, sha256

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "emfeeld"


def _write(path: Path, data: dict) -> Path:
    path.write_bytes(encode(data))
    return path


def _prov(origin: str = "illustrative_choice", reason: str = "V3 apply test") -> dict:
    return {"origin": origin, "reason": reason, "evidence": "test_model_cli_v3_and_modular_runs"}


def _import_model(
    src_path: Path,
    tmp_path: Path,
    *,
    model_id: str,
    source_ids: list[str],
    particle_ids: list[str],
    prefix: str = "",
):
    assign = _write(
        tmp_path / f"{prefix}ids.json",
        {
            "import_version": 1,
            "model_id": model_id,
            "revision_id": "root",
            "source_sha256": sha256(src_path.read_bytes()),
            "source_ids": source_ids,
            "particle_ids": particle_ids,
            "default_origin": _prov("supplied_fact", "Test import"),
            "interpretation": {
                "statement": f"Test model {model_id}",
                "assumptions": ["Fixed prescribed sources"],
                "requirements": ["fixed_prescribed_sources", "independent_nonrelativistic_test_particles"],
                "unresolved": [],
                "scenario_intent": "illustrative_exploration",
            },
        },
    )
    return ModelStore.import_legacy(src_path, assign, tmp_path / f"{prefix}store")


def test_modular_model_runs_submodules_have_no_cycles_or_pyvista_leak():
    for mod in ("_model_lowering", "_model_verify", "_model_present"):
        tree = ast.parse((SRC / f"{mod}.py").read_text(encoding="utf-8"))
        deps = {
            n.module
            for n in ast.walk(tree)
            if isinstance(n, ast.ImportFrom) and n.level == 1 and n.module
        }
        assert "model_runs" not in deps, f"{mod} must not import model_runs"

    code = (
        "import sys; "
        "import emfeeld._model_lowering, emfeeld._model_verify, emfeeld._model_present, emfeeld.model_runs; "
        "assert not any(m.startswith(('pyvista', 'vtk')) for m in sys.modules)"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_present_run_honors_monkeypatched_inspect_run(tmp_path, monkeypatch):
    called = []

    def fake_inspect(output):
        called.append(Path(output))
        raise RevisionError("preview_unavailable", "intercepted by monkeypatch")

    monkeypatch.setattr(model_runs, "inspect_run", fake_inspect)
    with pytest.raises(RevisionError, match="intercepted by monkeypatch"):
        model_runs.present_run(tmp_path / "dummy-run")
    assert called == [tmp_path / "dummy-run"]


@pytest.mark.parametrize("bad_version", [0, 4, 3.0, True, "3"])
def test_model_apply_rejects_unsupported_proposal_versions(tmp_path, bad_version):
    store, root = _import_model(
        ROOT / "examples/structural_revisions/T1.json",
        tmp_path,
        model_id="t1",
        source_ids=["shell", "central_point"],
        particle_ids=[],
    )
    inv = _write(tmp_path / "inv.json", {
        "investigation_version": 1, "id": "q", "model_id": "t1",
        "observations": [{"id": "e1", "type": "field", "position_m": [2.8, 0.25, 0.4]}],
    })
    ana = _write(tmp_path / "ana.json", {"analysis_version": 1, "id": "a", "mode": "static"})
    pres = _write(tmp_path / "pres.json", {"presentation_version": 1, "id": "p", "bounds_m": [-4, 4, -4, 4, -4, 4]})
    ref = _write(tmp_path / "ref.json", root)
    base = tmp_path / "base-run"
    assert model_runs.execute(store.path, ref, inv, ana, pres, base, run_id="r0")["status"] == "complete"

    bad = _write(tmp_path / "bad.json", {
        "proposal_version": bad_version, "proposal_id": "p-bad", "revision_id": "r-bad",
        "parent": root, "category": "atomic_change", "scenario_intent": "teacher_hypothesis", "changes": [],
    })
    out = tmp_path / "bad-out"
    with pytest.raises(ValueError, match="proposal_version 1, 2, or 3"):
        model_cli.apply_revision(bad, store_path=store.path, using=base, output=out)
    assert not out.exists()


def test_model_apply_v3_electric_and_cli_exit_zero(tmp_path):
    store, root = _import_model(
        ROOT / "examples/structural_revisions/T1.json",
        tmp_path,
        model_id="t1-v3",
        source_ids=["shell", "central_point"],
        particle_ids=[],
    )
    inv = _write(tmp_path / "inv.json", {
        "investigation_version": 1, "id": "q", "model_id": "t1-v3",
        "observations": [{"id": "e_out", "type": "field", "position_m": [3.0, 0.0, 0.0]}],
    })
    ana = _write(tmp_path / "ana.json", {"analysis_version": 1, "id": "a", "mode": "static"})
    pres = _write(tmp_path / "pres.json", {"presentation_version": 1, "id": "p", "bounds_m": [-4, 4, -4, 4, -4, 4]})
    ref = _write(tmp_path / "ref.json", root)
    base = tmp_path / "base-run"
    assert model_runs.execute(store.path, ref, inv, ana, pres, base, run_id="r0")["status"] == "complete"

    prop = _write(tmp_path / "v3-t1.json", {
        "proposal_version": 3, "proposal_id": "p-t1-v3", "revision_id": "r-t1-v3",
        "parent": root, "category": "atomic_change", "scenario_intent": "teacher_hypothesis",
        "changes": [
            {
                "operation": "replace_property", "category": "component_property",
                "target_id": "shell", "expected_role": "source",
                "property": "charge_C", "expected_value": 2e-9, "value": 3e-9,
                "provenance": _prov(),
            },
            {
                "operation": "replace_property", "category": "component_property",
                "target_id": "central_point", "expected_role": "source",
                "property": "charge_C", "expected_value": -5e-10, "value": -8e-10,
                "provenance": _prov(),
            },
        ],
    })
    out = tmp_path / "apply-t1"
    rc = cli.main(["model", "apply", str(prop), "--store", str(store.path), "--using", str(base), "--output", str(out)])
    assert rc == 0
    outcome = decode((out / "outcome.json").read_bytes())
    assert outcome["status"] == "complete"
    assert outcome["decision"]["status"] == "accepted"
    cmp = model_runs.compare_runs(base, out / "run")
    assert cmp["status"] == "complete"
    # Net charge changes from +1.5e-9 C to +2.2e-9 C (+0.7e-9 C) at r = 3 m.
    from scipy.constants import epsilon_0
    expected_dEx = (0.7e-9) / (4.0 * math.pi * epsilon_0 * 9.0)
    assert math.isclose(cmp["measurements"][0]["difference"][0], expected_dEx, rel_tol=1e-12)


def test_model_apply_v3_rejected_creates_no_descendant(tmp_path):
    store, root = _import_model(
        ROOT / "examples/structural_revisions/T1.json",
        tmp_path,
        model_id="t1-rej",
        source_ids=["shell", "central_point"],
        particle_ids=[],
    )
    inv = _write(tmp_path / "inv.json", {
        "investigation_version": 1, "id": "q", "model_id": "t1-rej",
        "observations": [{"id": "e1", "type": "field", "position_m": [3.0, 0.0, 0.0]}],
    })
    ana = _write(tmp_path / "ana.json", {"analysis_version": 1, "id": "a", "mode": "static"})
    pres = _write(tmp_path / "pres.json", {"presentation_version": 1, "id": "p", "bounds_m": [-4, 4, -4, 4, -4, 4]})
    ref = _write(tmp_path / "ref.json", root)
    base = tmp_path / "base-run"
    assert model_runs.execute(store.path, ref, inv, ana, pres, base, run_id="r0")["status"] == "complete"
    before_revs = sorted(p.name for p in (store.path / "revisions").iterdir())

    # Second change has mismatched expected_value -> entire V3 transaction must reject atomically.
    prop = _write(tmp_path / "v3-bad.json", {
        "proposal_version": 3, "proposal_id": "p-rej", "revision_id": "r-rej",
        "parent": root, "category": "atomic_change", "scenario_intent": "teacher_hypothesis",
        "changes": [
            {
                "operation": "replace_property", "category": "component_property",
                "target_id": "shell", "expected_role": "source",
                "property": "charge_C", "expected_value": 2e-9, "value": 3e-9,
                "provenance": _prov(),
            },
            {
                "operation": "replace_property", "category": "component_property",
                "target_id": "central_point", "expected_role": "source",
                "property": "charge_C", "expected_value": 999.0, "value": -8e-10,
                "provenance": _prov(),
            },
        ],
    })
    out = tmp_path / "apply-rej"
    res = model_cli.apply_revision(prop, store_path=store.path, using=base, output=out)
    assert res["status"] == "rejected"
    assert res["decision"]["status"] == "rejected"
    assert not (out / "run").exists()
    assert sorted(p.name for p in (store.path / "revisions").iterdir()) == before_revs


def test_model_apply_v3_structural_entity_order_requires_explicit_presentation_override(tmp_path):
    store, root = _import_model(
        ROOT / "examples/marker_regression/G1.json",
        tmp_path,
        model_id="g1-v3",
        source_ids=["source_A", "source_B"],
        particle_ids=["body_1", "body_2"],
    )
    inv = _write(tmp_path / "inv.json", {
        "investigation_version": 1, "id": "q", "model_id": "g1-v3",
        "observations": [{"id": "g_probe", "type": "field", "position_m": [0.0, 2.0, 0.0]}],
    })
    ana = _write(tmp_path / "ana.json", {"analysis_version": 1, "id": "a", "mode": "static"})
    pres = _write(tmp_path / "pres.json", {
        "presentation_version": 1, "id": "p", "bounds_m": [-4, 4, -4, 4, -4, 4],
        "entity_order": ["source_A", "source_B", "body_1", "body_2"],
    })
    ref = _write(tmp_path / "ref.json", root)
    base = tmp_path / "base-run"
    assert model_runs.execute(store.path, ref, inv, ana, pres, base, run_id="r0")["status"] == "complete"

    def _v3_prop(pid: str, rid: str, body_id: str) -> Path:
        return _write(tmp_path / f"{pid}.json", {
            "proposal_version": 3, "proposal_id": pid, "revision_id": rid,
            "parent": root, "category": "atomic_change", "scenario_intent": "teacher_hypothesis",
            "changes": [
                {
                    "operation": "replace_property", "category": "component_property",
                    "target_id": "source_A", "expected_role": "source",
                    "property": "mass_kg", "expected_value": 2e9, "value": 2.5e9,
                    "provenance": _prov(),
                },
                {
                    "operation": "add_particle", "category": "structural_change",
                    "target_id": body_id, "expected_role": "particle",
                    "particle": {"mass_kg": 0.7, "position_m": [0.3, 0.9, -0.4], "velocity_m_s": [0.03, -0.07, 0.02]},
                    "provenance": _prov(),
                },
            ],
        })

    # Without explicit --presentation, inherited entity_order misses body_3 -> rejected calculation, revision retained.
    inc = model_cli.apply_revision(_v3_prop("p-inc", "r-inc", "body_3"), store_path=store.path, using=base, output=tmp_path / "inc")
    assert inc["status"] == "incomplete"
    assert inc["decision"]["status"] == "accepted"
    assert inc["calculation"]["status"] == "rejected"

    # With explicit --presentation naming all 5 entities (fresh particle id body_4), V3 apply completes cleanly.
    pres_new = _write(tmp_path / "pres-new.json", {
        "presentation_version": 1, "id": "p-new", "bounds_m": [-4, 4, -4, 4, -4, 4],
        "entity_order": ["source_A", "source_B", "body_1", "body_2", "body_4"],
    })
    ok = model_cli.apply_revision(
        _v3_prop("p-ok", "r-ok", "body_4"), store_path=store.path, using=base,
        output=tmp_path / "ok", presentation_path=pres_new,
    )
    assert ok["status"] == "complete"
    model_runs.inspect_run(tmp_path / "ok" / "run")


def test_model_apply_v3_static_magnetic_static_em_and_lorentz(tmp_path):
    # 1. static_magnetic_field V3 atomic edit (replace_property + add_source)
    mag_src = _write(tmp_path / "mag.json", {
        "model_version": 1, "kind": "static_magnetic_field",
        "sources": [{"id": "w1", "type": "infinite_straight_wire", "origin_m": [0, 0, 0], "axis_direction": [0, 0, 1], "current_A": 2.0}],
        "probes": [{"id": "p0", "position_m": [1.0, 0.0, 0.0]}],
    })
    m_store, m_root = _import_model(
        mag_src, tmp_path, model_id="m-v3", source_ids=["w1"], particle_ids=[], prefix="m_",
    )
    m_inv = _write(tmp_path / "m_inv.json", {
        "investigation_version": 1, "id": "mi", "model_id": "m-v3",
        "observations": [{"id": "p0", "type": "magnetic_field", "position_m": [1.0, 0.0, 0.0]}],
    })
    m_ana = _write(tmp_path / "m_ana.json", {"analysis_version": 1, "id": "ma", "mode": "static"})
    m_pres = _write(tmp_path / "m_pres.json", {"presentation_version": 1, "id": "mp", "bounds_m": [-2, 2, -2, 2, -2, 2]})
    m_base = tmp_path / "m_base"
    assert model_runs.execute(m_store.path, _write(tmp_path / "m_ref.json", m_root), m_inv, m_ana, m_pres, m_base, run_id="m0")["status"] == "complete"
    m_v3 = _write(tmp_path / "m_v3.json", {
        "proposal_version": 3, "proposal_id": "mp-v3", "revision_id": "mr-v3",
        "parent": m_root, "category": "atomic_change", "scenario_intent": "teacher_hypothesis",
        "changes": [
            {"operation": "replace_property", "category": "component_property", "target_id": "w1",
             "expected_role": "source", "property": "current_A", "expected_value": 2.0, "value": 4.0, "provenance": _prov()},
            {"operation": "add_source", "category": "structural_change", "target_id": "b_bias",
             "expected_role": "source", "source": {"type": "uniform_magnetic_field", "B_T": [0.0, 0.5, 0.0]}, "provenance": _prov()},
        ],
    })
    m_out = tmp_path / "m_apply"
    assert model_cli.apply_revision(m_v3, store_path=m_store.path, using=m_base, output=m_out)["status"] == "complete"
    model_runs.inspect_run(m_out / "run")

    # 2. static_electromagnetic_field V3 atomic edit (replace magnetic + electric property)
    em_src = _write(tmp_path / "em.json", {
        "model_version": 3, "kind": "static_electromagnetic_field",
        "sources": [{"id": "b0", "type": "uniform_magnetic_field", "B_T": [0.0, 0.0, 1.0]}],
        "electric_sources": [{"id": "e0", "type": "uniform", "field_N_C": [0.0, 2.0, 0.0], "origin_m": [0.0, 0.0, 0.0]}],
        "probes": [{"id": "p0", "position_m": [0.0, 0.0, 0.0]}],
        "force_observations": [{"id": "f0", "probe_id": "p0", "charge_C": 1.0, "velocity_m_s": [2.0, 0.0, 0.0]}],
    })
    e_store, e_root = _import_model(
        em_src, tmp_path, model_id="em-v3", source_ids=["b0", "e0"], particle_ids=[], prefix="e_",
    )
    e_inv = _write(tmp_path / "e_inv.json", {
        "investigation_version": 1, "id": "ei", "model_id": "em-v3",
        "observations": [{"id": "f0", "type": "electromagnetic_force", "position_m": [0.0, 0.0, 0.0], "charge_C": 1.0, "velocity_m_s": [2.0, 0.0, 0.0]}],
    })
    e_base = tmp_path / "e_base"
    assert model_runs.execute(e_store.path, _write(tmp_path / "e_ref.json", e_root), e_inv, m_ana, m_pres, e_base, run_id="e0")["status"] == "complete"
    e_v3 = _write(tmp_path / "e_v3.json", {
        "proposal_version": 3, "proposal_id": "ep-v3", "revision_id": "er-v3",
        "parent": e_root, "category": "atomic_change", "scenario_intent": "teacher_hypothesis",
        "changes": [
            {"operation": "replace_property", "category": "external_input", "target_id": "b0",
             "expected_role": "source", "property": "B_T", "expected_value": [0.0, 0.0, 1.0], "value": [0.0, 0.0, 2.0], "provenance": _prov()},
            {"operation": "replace_property", "category": "external_input", "target_id": "e0",
             "expected_role": "source", "property": "field_N_C", "expected_value": [0.0, 2.0, 0.0], "value": [0.0, 4.0, 0.0], "provenance": _prov()},
        ],
    })
    e_out = tmp_path / "e_apply"
    assert model_cli.apply_revision(e_v3, store_path=e_store.path, using=e_base, output=e_out)["status"] == "complete"
    model_runs.inspect_run(e_out / "run")

    # 3. lorentz_motion V3 atomic edit (replace B_T + particle velocity_m_s)
    lor_src = _write(tmp_path / "lor.json", {
        "model_version": 1, "kind": "lorentz_motion",
        "magnetic_sources": [{"id": "b0", "type": "uniform_magnetic_field", "B_T": [0.0, 0.0, 1.0]}],
        "electric_sources": [],
        "particles": [{"id": "ion", "mass_kg": 1.0, "charge_C": 1.0, "position_m": [0.0, 0.0, 0.0], "velocity_m_s": [1.0, 0.0, 0.0]}],
        "time": {"duration_s": 0.5, "samples": 11},
    })
    l_store, l_root = _import_model(
        lor_src, tmp_path, model_id="l-v3", source_ids=["b0"], particle_ids=["ion"], prefix="l_",
    )
    l_inv = _write(tmp_path / "l_inv.json", {
        "investigation_version": 1, "id": "li", "model_id": "l-v3",
        "observations": [{"id": "pos_end", "type": "trajectory_sample", "particle_id": "ion", "quantity": "position", "sample_index": 10}],
    })
    l_ana = _write(tmp_path / "l_ana.json", {
        "analysis_version": 1, "id": "la", "mode": "trajectory", "duration_s": 0.5, "samples": 11,
        "checks": {"position_atol_m": 1e-10, "velocity_atol_m_s": 1e-10, "rtol": 1e-11, "max_normalized_energy_drift": 1e-8},
    })
    l_base = tmp_path / "l_base"
    assert model_runs.execute(l_store.path, _write(tmp_path / "l_ref.json", l_root), l_inv, l_ana, m_pres, l_base, run_id="l0")["status"] == "complete"
    l_v3 = _write(tmp_path / "l_v3.json", {
        "proposal_version": 3, "proposal_id": "lp-v3", "revision_id": "lr-v3",
        "parent": l_root, "category": "atomic_change", "scenario_intent": "teacher_hypothesis",
        "changes": [
            {"operation": "replace_property", "category": "external_input", "target_id": "b0",
             "expected_role": "source", "property": "B_T", "expected_value": [0.0, 0.0, 1.0], "value": [0.0, 0.0, 2.0], "provenance": _prov()},
            {"operation": "replace_property", "category": "initial_condition", "target_id": "ion",
             "expected_role": "particle", "property": "velocity_m_s", "expected_value": [1.0, 0.0, 0.0], "value": [2.0, 0.0, 0.0], "provenance": _prov()},
        ],
    })
    l_out = tmp_path / "l_apply"
    assert model_cli.apply_revision(l_v3, store_path=l_store.path, using=l_base, output=l_out)["status"] == "complete"
    model_runs.inspect_run(l_out / "run")


def test_inspect_run_rejects_bool_report_version_aliasing(tmp_path):
    # Regression guard for PR #89 R3 Nit: True == 1 must not pass report_version or observation_result_version checks.
    ana = _write(tmp_path / "ana.json", {"analysis_version": 1, "id": "a", "mode": "static"})
    pres = _write(tmp_path / "pres.json", {"presentation_version": 1, "id": "p", "bounds_m": [-2, 2, -2, 2, -2, 2]})

    # 1. Magnetic report_version: True aliasing 1
    mag_src = _write(tmp_path / "mag.json", {
        "model_version": 1, "kind": "static_magnetic_field",
        "sources": [{"id": "b0", "type": "uniform_magnetic_field", "B_T": [0.0, 0.0, 1.0]}],
        "probes": [{"id": "p0", "position_m": [0.0, 0.0, 0.0]}],
    })
    m_store, m_root = _import_model(
        mag_src, tmp_path, model_id="m-bool", source_ids=["b0"], particle_ids=[], prefix="mb_",
    )
    m_inv = _write(tmp_path / "m_inv.json", {
        "investigation_version": 1, "id": "i", "model_id": "m-bool",
        "observations": [{"id": "p0", "type": "magnetic_field", "position_m": [0.0, 0.0, 0.0]}],
    })
    m_run = tmp_path / "m_run"
    assert model_runs.execute(m_store.path, _write(tmp_path / "m_ref.json", m_root), m_inv, ana, pres, m_run, run_id="r0")["status"] == "complete"

    m_tampered = tmp_path / "m_run_bool"
    shutil.copytree(m_run, m_tampered)
    rep = decode((m_tampered / "native/result.json").read_bytes())
    rep["report_version"] = True
    (m_tampered / "native/result.json").write_bytes(encode(rep))
    (m_tampered / "integrity.json").write_bytes(encode({"files": model_runs._inventory(m_tampered)}))
    with pytest.raises(RevisionError, match="disagrees with generated packet"):
        model_runs.inspect_run(m_tampered)

    # 2. Static EM electric field observation_result_version: True aliasing 1
    em_src = _write(tmp_path / "em.json", {
        "model_version": 3, "kind": "static_electromagnetic_field",
        "sources": [{"id": "b0", "type": "uniform_magnetic_field", "B_T": [0.0, 0.0, 1.0]}],
        "electric_sources": [{"id": "e0", "type": "uniform", "field_N_C": [1.0, 0.0, 0.0], "origin_m": [0.0, 0.0, 0.0]}],
        "probes": [{"id": "p0", "position_m": [0.0, 0.0, 0.0]}],
        "force_observations": [{"id": "f0", "probe_id": "p0", "charge_C": 1.0, "velocity_m_s": [1.0, 0.0, 0.0]}],
    })
    e_store, e_root = _import_model(
        em_src, tmp_path, model_id="e-bool", source_ids=["b0", "e0"], particle_ids=[], prefix="eb_",
    )
    e_inv = _write(tmp_path / "e_inv.json", {
        "investigation_version": 1, "id": "i", "model_id": "e-bool",
        "observations": [{"id": "e_probe", "type": "electric_field", "position_m": [0.0, 0.0, 0.0]}],
    })
    e_run = tmp_path / "e_run"
    assert model_runs.execute(e_store.path, _write(tmp_path / "e_ref.json", e_root), e_inv, ana, pres, e_run, run_id="r1")["status"] == "complete"

    e_tampered = tmp_path / "e_run_bool"
    shutil.copytree(e_run, e_tampered)
    mapping = decode((e_tampered / "mapping.json").read_bytes())
    elec_entry = next(entry for entry in mapping["native_packets"] if entry["evaluator"] == "observations")
    e_res_path = e_tampered / "native" / elec_entry["result_file"]
    e_rep = decode(e_res_path.read_bytes())
    e_rep["observation_result_version"] = True
    e_res_path.write_bytes(encode(e_rep))
    (e_tampered / "integrity.json").write_bytes(encode({"files": model_runs._inventory(e_tampered)}))
    with pytest.raises(RevisionError, match="electric field report disagrees with generated packet"):
        model_runs.inspect_run(e_tampered)

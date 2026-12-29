"""Named magnetic and crossed-field force observations (Issue #84 Milestone 1B).

Covers V2 magnetic_force, V4 wire_force_per_length, V3 static_electromagnetic_field
(electromagnetic_force, electric_field, magnetic_field, mixed multi-packet lowering),
revisions, model_cli.apply_revision, bounded sweeps, semantic inspect_run tamper
checks, F08/F09 comparison safeguards, and bidirectional capabilities alignment.
"""
from __future__ import annotations

from copy import deepcopy
import math
from pathlib import Path
import shutil

import numpy as np
import pytest
from scipy.constants import mu_0

from emfeeld import model_cli, model_runs, sweeps
from emfeeld.capabilities import get_capabilities
from emfeeld.model_revisions import ModelStore, RevisionError, decode, encode, put, sha256

ROOT = Path(__file__).resolve().parents[1]


def _write(path: Path, data) -> Path:
    put(path, encode(data))
    return path


def _origin(reason: str = "Named magnetic force observation test") -> dict:
    return {
        "origin": "illustrative_choice",
        "reason": reason,
        "evidence": "Explicit test fixture",
    }


def _interpretation(statement: str = "Named magnetic/EM force test") -> dict:
    return {
        "statement": statement,
        "assumptions": ["Fixed prescribed static sources; independent test charges/wires"],
        "requirements": [
            "fixed_prescribed_sources",
            "independent_nonrelativistic_test_particles",
        ],
        "unresolved": [],
        "scenario_intent": "illustrative_exploration",
    }


def _import_example(tmp_path: Path, example_rel: str, model_id: str):
    raw = (ROOT / example_rel).read_bytes()
    doc = decode(raw)
    src = tmp_path / "source.json"
    put(src, raw)
    source_ids = [s["id"] for s in doc["sources"]]
    if doc["kind"] == "static_electromagnetic_field":
        source_ids += [s["id"] for s in doc["electric_sources"]]
    assign = _write(
        tmp_path / "assign.json",
        {
            "import_version": 1,
            "model_id": model_id,
            "revision_id": "root",
            "source_sha256": sha256(raw),
            "source_ids": source_ids,
            "particle_ids": [],
            "default_origin": _origin(),
            "interpretation": _interpretation(f"Imported {example_rel}"),
        },
    )
    return ModelStore.import_legacy(src, assign, tmp_path / "store"), source_ids


def _run_static(tmp_path: Path, store: ModelStore, ref: dict, source_ids: list[str],
                observations: list[dict], run_id: str, out_name: str):
    inv = _write(
        tmp_path / f"{out_name}.inv.json",
        {
            "investigation_version": 1,
            "id": f"inv-{run_id}",
            "model_id": ref["model_id"],
            "observations": observations,
        },
    )
    ana = _write(
        tmp_path / f"{out_name}.ana.json",
        {"analysis_version": 1, "id": f"ana-{run_id}", "mode": "static"},
    )
    pres = _write(
        tmp_path / f"{out_name}.view.json",
        {
            "presentation_version": 1,
            "id": f"view-{run_id}",
            "bounds_m": [-5.0, 5.0, -5.0, 5.0, -5.0, 5.0],
            "entity_order": list(source_ids),
        },
    )
    ref_path = _write(tmp_path / f"{out_name}.ref.json", ref)
    out = tmp_path / out_name
    summary = model_runs.execute(store.path, ref_path, inv, ana, pres, out, run_id=run_id)
    return summary, out


def test_v2_magnetic_force_import_revisions_apply_and_sweep(tmp_path):
    """Import V2 example, run magnetic_field + magnetic_force (with ID collision check), revise, apply, sweep."""
    (store, root), source_ids = _import_example(
        tmp_path, "examples/magnetic/test_charge_force.json", "mag-v2"
    )
    # Include an observation deliberately named "mf_probe_0" to test collision-free internal probe allocation.
    observations = [
        {"id": "mf_probe_0", "type": "magnetic_field", "position_m": [1.0, 0.0, 0.0]},
        {
            "id": "f_pos",
            "type": "magnetic_force",
            "position_m": [1.0, 0.0, 0.0],
            "charge_C": 1e-6,
            "velocity_m_s": [1.0, 0.0, 0.0],
        },
        {
            "id": "f_neg",
            "type": "magnetic_force",
            "position_m": [1.0, 0.0, 0.0],
            "charge_C": -1e-6,
            "velocity_m_s": [1.0, 0.0, 0.0],
        },
        {
            "id": "f_zero",
            "type": "magnetic_force",
            "position_m": [1.0, 0.0, 0.0],
            "charge_C": 0.0,
            "velocity_m_s": [1.0, 2.0, 3.0],
        },
    ]
    summary, base_dir = _run_static(tmp_path, store, root, source_ids, observations, "v2-base", "run-base")
    assert summary["execution_complete"] is True
    assert summary["status"] == "complete"
    assert summary["request_statuses"] == {
        "mf_probe_0": "ok",
        "f_pos": "ok",
        "f_neg": "ok",
        "f_zero": "ok",
    }
    _, _, _, obs_doc = model_runs.inspect_run(base_dir, expected_reference=root)
    by_id = {r["id"]: r for r in obs_doc["results"]}
    # Wire I=5 A along +z at origin -> B_wire(1,0,0) = (0, mu_0*5/(2*pi), 0); uniform bias = (0, 0, 2e-6).
    b_wire_y = mu_0 * 5.0 / (2.0 * math.pi)
    b_total = np.array([0.0, b_wire_y, 2e-6])
    np.testing.assert_allclose(by_id["mf_probe_0"]["value"], b_total, rtol=1e-13, atol=1e-22)
    # F = q (v x B) for v=(1,0,0): v x B = (0, -Bz, By).
    f_expected = 1e-6 * np.array([0.0, -2e-6, b_wire_y])
    np.testing.assert_allclose(by_id["f_pos"]["value"], f_expected, rtol=1e-13, atol=1e-25)
    np.testing.assert_allclose(by_id["f_neg"]["value"], -f_expected, rtol=1e-13, atol=1e-25)
    np.testing.assert_allclose(by_id["f_zero"]["value"], [0.0, 0.0, 0.0], atol=0.0)
    assert by_id["f_pos"]["unit"] == "N"

    # Apply a V1 revision doubling wire current via model_cli.apply_revision (reuses settings).
    prop = _write(
        tmp_path / "double-wire.json",
        {
            "proposal_version": 1,
            "proposal_id": "prop-i10",
            "revision_id": "wire-10a",
            "parent": root,
            "category": "component_property",
            "target_id": "wire",
            "expected_role": "source",
            "property": "current_A",
            "expected_value": 5.0,
            "value": 10.0,
            "scenario_intent": "teacher_hypothesis",
            "provenance": _origin("Double wire current to 10 A"),
        },
    )
    applied = model_cli.apply_revision(
        prop, store_path=store.path, using=base_dir, output=tmp_path / "apply-i10", run_id="run-i10"
    )
    assert applied["status"] == "complete"
    cmp_doc = model_runs.compare_runs(base_dir, tmp_path / "apply-i10/run")
    assert cmp_doc["status"] == "complete"
    cmp_by_id = {m["id"]: m for m in cmp_doc["measurements"]}
    # Doubling wire current changes only By -> only Fz changes by q * vx * delta_By!
    delta_by = mu_0 * 5.0 / (2.0 * math.pi)
    np.testing.assert_allclose(cmp_by_id["f_pos"]["difference"], [0.0, 0.0, 1e-6 * delta_by], rtol=1e-13, atol=1e-25)
    np.testing.assert_allclose(cmp_by_id["f_neg"]["difference"], [0.0, 0.0, -1e-6 * delta_by], rtol=1e-13, atol=1e-25)
    assert cmp_by_id["f_pos"]["unit"] == "N"

    # Bounded sweep of wire current across [0.0, -5.0] with V2 magnetic_force observations.
    sweep_spec = _write(
        tmp_path / "sweep-v2.json",
        {
            "sweep_version": 1,
            "id": "v2-curr",
            "parent": root,
            "target_id": "wire",
            "expected_role": "source",
            "category": "component_property",
            "property": "current_A",
            "expected_value": 5.0,
            "values": [0.0, -5.0],
            "scenario_intent": "teacher_hypothesis",
            "provenance": _origin("Sweep wire current for magnetic force"),
        },
    )
    sw = sweeps.run_sweep(sweep_spec, store_path=store.path, using=base_dir, output=tmp_path / "sweep-v2-out")
    assert sw["status"] == "complete"
    assert sweeps.inspect_sweep(tmp_path / "sweep-v2-out") == sw
    for member in sw["members"]:
        mcmp = decode((tmp_path / "sweep-v2-out" / member["comparison_path"]).read_bytes())
        m_by_id = {m["id"]: m for m in mcmp["measurements"]}
        d_i = member["value"] - 5.0
        d_by = mu_0 * d_i / (2.0 * math.pi)
        np.testing.assert_allclose(m_by_id["f_pos"]["difference"], [0.0, 0.0, 1e-6 * d_by], rtol=1e-13, atol=1e-25)


def test_v4_wire_force_per_length_pure_mixed_and_separation_sweep(tmp_path):
    """Import V4 parallel-wires example, run pure V4 and mixed V1+V2+V4, and sweep wire separation."""
    (store, root), source_ids = _import_example(
        tmp_path, "examples/magnetic/parallel_wires_force.json", "wire-v4"
    )
    # 1. Pure V4 investigation.
    pure_obs = [
        {"id": "f_on_right", "type": "wire_force_per_length", "wire_id": "wire_right", "axis_distance_m": 0.0},
        {"id": "f_on_left", "type": "wire_force_per_length", "wire_id": "wire_left", "axis_distance_m": 0.0},
    ]
    summary, base_v4 = _run_static(tmp_path, store, root, source_ids, pure_obs, "v4-pure", "run-v4-pure")
    assert summary["execution_complete"] is True
    _, _, _, obs_doc = model_runs.inspect_run(base_v4, expected_reference=root)
    by_id = {r["id"]: r for r in obs_doc["results"]}
    # parallel_wires_force.json: wire_left at (-1,0,0) I=5 A (+z), wire_right at (1,0,0) I=5 A (+z), d=2 m.
    # Parallel currents attract: f on wire_right is along -x, f on wire_left is along +x.
    f_mag = mu_0 * 5.0 * 5.0 / (2.0 * math.pi * 2.0)
    np.testing.assert_allclose(by_id["f_on_right"]["value"], [-f_mag, 0.0, 0.0], rtol=1e-13, atol=1e-20)
    np.testing.assert_allclose(by_id["f_on_left"]["value"], [f_mag, 0.0, 0.0], rtol=1e-13, atol=1e-20)
    assert by_id["f_on_right"]["unit"] == "N/m"

    # 2. Mixed investigation combining V1 magnetic_field + V2 magnetic_force + V4 wire_force_per_length.
    mixed_obs = [
        {"id": "b_mid", "type": "magnetic_field", "position_m": [0.0, 0.0, 0.0]},
        {
            "id": "f_mid",
            "type": "magnetic_force",
            "position_m": [0.5, 0.0, 0.0],
            "charge_C": 2e-6,
            "velocity_m_s": [1.0, 0.0, 0.0],
        },
        {"id": "f_wr", "type": "wire_force_per_length", "wire_id": "wire_right", "axis_distance_m": 0.0},
    ]
    mix_sum, mix_dir = _run_static(tmp_path, store, root, source_ids, mixed_obs, "v4-mixed", "run-v4-mixed")
    assert mix_sum["execution_complete"] is True
    assert (mix_dir / "native/magnetic_packet.json").is_file()
    assert (mix_dir / "native/wire_packet.json").is_file()
    _, _, _, mix_obs = model_runs.inspect_run(mix_dir, expected_reference=root)
    mix_by_id = {r["id"]: r for r in mix_obs["results"]}
    assert [r["id"] for r in mix_obs["results"]] == ["b_mid", "f_mid", "f_wr"]
    assert [mix_by_id[k]["unit"] for k in ("b_mid", "f_mid", "f_wr")] == ["T", "N", "N/m"]
    # Equal parallel currents at x=-1 and x=+1 cancel exactly at x=0.
    np.testing.assert_allclose(mix_by_id["b_mid"]["value"], [0.0, 0.0, 0.0], atol=1e-20)
    # At x=0.5: r_left=1.5 (+y), r_right=0.5 (-y) -> By = mu_0*5/(2*pi)*(1/1.5 - 1/0.5).
    b_05_y = mu_0 * 5.0 / (2.0 * math.pi) * (1.0 / 1.5 - 1.0 / 0.5)
    np.testing.assert_allclose(mix_by_id["f_mid"]["value"], [0.0, 0.0, 2e-6 * b_05_y], rtol=1e-13, atol=1e-25)
    np.testing.assert_allclose(mix_by_id["f_wr"]["value"], [-f_mag, 0.0, 0.0], rtol=1e-13, atol=1e-20)

    # 3. Sweep wire_left origin_m: colliding with wire_right ([1, 0, 0]) yields partial domain_error,
    #    doubling separation ([-3, 0, 0], d=4 m) halves force per length cleanly.
    sweep_sep = _write(
        tmp_path / "sweep-sep.json",
        {
            "sweep_version": 1,
            "id": "wire-sep",
            "parent": root,
            "target_id": "wire_left",
            "expected_role": "source",
            "category": "component_property",
            "property": "origin_m",
            "expected_value": [-1.0, 0.0, 0.0],
            "values": [[1.0, 0.0, 0.0], [-3.0, 0.0, 0.0]],
            "scenario_intent": "teacher_hypothesis",
            "provenance": _origin("Move wire_left onto wire_right (domain error) and to double separation"),
        },
    )
    sw = sweeps.run_sweep(sweep_sep, store_path=store.path, using=base_v4, output=tmp_path / "sweep-sep-out")
    assert sw["status"] == "partial"
    assert [m["status"] for m in sw["members"]] == ["partial", "complete"]
    assert sw["members"][0]["unfulfilled_requests"] == {"f_on_right": "domain_error", "f_on_left": "domain_error"}
    assert sweeps.inspect_sweep(tmp_path / "sweep-sep-out") == sw
    cmp2 = decode((tmp_path / "sweep-sep-out" / sw["members"][1]["comparison_path"]).read_bytes())
    c2 = {m["id"]: m for m in cmp2["measurements"]}
    # d=4 m -> force magnitude is 0.5 * f_mag; delta on wire_right is (-0.5*f_mag) - (-f_mag) = +0.5*f_mag.
    np.testing.assert_allclose(c2["f_on_right"]["variant"], [-0.5 * f_mag, 0.0, 0.0], rtol=1e-13, atol=1e-20)
    np.testing.assert_allclose(c2["f_on_right"]["difference"], [0.5 * f_mag, 0.0, 0.0], rtol=1e-13, atol=1e-20)


def test_v3_static_electromagnetic_field_velocity_selector_revisions_and_sweeps(tmp_path):
    """Import V3 velocity_selector.json, verify crossed-field forces, mixed probes, structural rules, sweeps."""
    (store, root), source_ids = _import_example(
        tmp_path, "examples/magnetic/velocity_selector.json", "vel-sel-v3"
    )
    # 1. Pure V3 electromagnetic_force investigation.
    obs_v3 = [
        {
            "id": "f_balanced",
            "type": "electromagnetic_force",
            "position_m": [0.0, 0.0, 0.0],
            "charge_C": 1e-6,
            "velocity_m_s": [4.0, 0.0, 0.0],
        },
        {
            "id": "f_slow",
            "type": "electromagnetic_force",
            "position_m": [0.0, 0.0, 0.0],
            "charge_C": 1e-6,
            "velocity_m_s": [2.0, 0.0, 0.0],
        },
        {
            "id": "f_fast_neg",
            "type": "electromagnetic_force",
            "position_m": [0.0, 0.0, 0.0],
            "charge_C": -1e-6,
            "velocity_m_s": [6.0, 0.0, 0.0],
        },
    ]
    sum_v3, base_v3 = _run_static(tmp_path, store, root, source_ids, obs_v3, "v3-base", "run-v3-base")
    assert sum_v3["execution_complete"] is True
    assert (base_v3 / "native/packet.json").is_file()
    _, _, _, obs_doc = model_runs.inspect_run(base_v3, expected_reference=root)
    by_id = {r["id"]: r for r in obs_doc["results"]}
    # E=(0, 2, 0) N/C, B=(0, 0, 0.5) T: q*(E + v x B) = q*(0, 2 - 0.5*vx, 0).
    np.testing.assert_allclose(by_id["f_balanced"]["value"], [0.0, 0.0, 0.0], atol=1e-22)
    np.testing.assert_allclose(by_id["f_balanced"]["electric_force_N"], [0.0, 2e-6, 0.0], rtol=1e-14)
    np.testing.assert_allclose(by_id["f_balanced"]["magnetic_force_N"], [0.0, -2e-6, 0.0], rtol=1e-14)
    np.testing.assert_allclose(by_id["f_slow"]["value"], [0.0, 1e-6, 0.0], rtol=1e-14, atol=1e-22)
    np.testing.assert_allclose(by_id["f_fast_neg"]["value"], [0.0, 1e-6, 0.0], rtol=1e-14, atol=1e-22)

    # 2. Sweep E field_N_C and B B_T on static_electromagnetic_field!
    sweep_e = _write(
        tmp_path / "sweep-v3-e.json",
        {
            "sweep_version": 1,
            "id": "v3-efield",
            "parent": root,
            "target_id": "plates",
            "expected_role": "source",
            "category": "external_input",
            "property": "field_N_C",
            "expected_value": [0.0, 2.0, 0.0],
            "values": [[0.0, 3.0, 0.0], [0.0, 1.0, 0.0]],
            "scenario_intent": "teacher_hypothesis",
            "provenance": _origin("Detune electric field above and below balance"),
        },
    )
    sw_e = sweeps.run_sweep(sweep_e, store_path=store.path, using=base_v3, output=tmp_path / "sweep-v3-e-out")
    assert sw_e["status"] == "complete"
    assert sweeps.inspect_sweep(tmp_path / "sweep-v3-e-out") == sw_e
    for member in sw_e["members"]:
        mcmp = decode((tmp_path / "sweep-v3-e-out" / member["comparison_path"]).read_bytes())
        m_by_id = {m["id"]: m for m in mcmp["measurements"]}
        delta_ey = member["value"][1] - 2.0
        np.testing.assert_allclose(m_by_id["f_balanced"]["difference"], [0.0, 1e-6 * delta_ey, 0.0], rtol=1e-14, atol=1e-22)
        np.testing.assert_allclose(m_by_id["f_fast_neg"]["difference"], [0.0, -1e-6 * delta_ey, 0.0], rtol=1e-14, atol=1e-22)

    # 3. Structural V2 rules on static_electromagnetic_field:
    #    - Removing the last magnetic source OR last electric source must be rejected!
    #    - Adding a shell electric source (valid in static V3, unlike Lorentz) and a wire is accepted!
    root_rev, _ = store.read(root)
    for target_id in ("magnet", "plates"):
        rem = _write(
            tmp_path / f"rem-{target_id}.json",
            {
                "proposal_version": 2,
                "proposal_id": f"prop-rem-{target_id}",
                "revision_id": f"rev-rem-{target_id}",
                "parent": root,
                "category": "structural_change",
                "operation": "remove_source",
                "target_id": target_id,
                "expected_role": "source",
                "scenario_intent": "teacher_hypothesis",
                "provenance": _origin("Attempt removing sole domain source"),
                "expected_source": root_rev["entities"][target_id]["properties"],
            },
        )
        assert store.revise(rem)["status"] == "rejected"

    # V3 atomic edit: add an electric shell source + an infinite straight wire simultaneously!
    add_both = _write(
        tmp_path / "v3-add-both.json",
        {
            "proposal_version": 3,
            "proposal_id": "prop-add-shell-wire",
            "revision_id": "with-shell-wire",
            "parent": root,
            "category": "atomic_change",
            "scenario_intent": "teacher_hypothesis",
            "changes": [
                {
                    "operation": "add_source",
                    "category": "structural_change",
                    "target_id": "e_shell",
                    "expected_role": "source",
                    "provenance": _origin("Add static shell"),
                    "source": {"type": "shell", "charge_C": 1e-9, "radius_m": 0.5, "center_m": [2.0, 0.0, 0.0]},
                },
                {
                    "operation": "add_source",
                    "category": "structural_change",
                    "target_id": "wire_extra",
                    "expected_role": "source",
                    "provenance": _origin("Add wire"),
                    "source": {
                        "type": "infinite_straight_wire",
                        "origin_m": [0.0, 3.0, 0.0],
                        "axis_direction": [0.0, 0.0, 1.0],
                        "current_A": 2.0,
                    },
                },
            ],
        },
    )
    dec_both = store.revise(add_both)
    assert dec_both["status"] == "accepted"
    rev_both = dec_both["reference"]
    new_ids = source_ids + ["e_shell", "wire_extra"]

    # 4. Mixed multi-packet investigation across ALL 5 static_electromagnetic_field observation types,
    #    including verifying electric singularity isolation: probe on shell surface (r=R=0.5 -> [2.5,0,0])
    #    fails electric_field & electromagnetic_force, while standalone magnetic_field at [2.5,0,0] stays ok!
    mixed_v3 = [
        {"id": "b_on_shell", "type": "magnetic_field", "position_m": [2.5, 0.0, 0.0]},
        {"id": "e_on_shell", "type": "electric_field", "position_m": [2.5, 0.0, 0.0]},
        {
            "id": "em_on_shell",
            "type": "electromagnetic_force",
            "position_m": [2.5, 0.0, 0.0],
            "charge_C": 1e-6,
            "velocity_m_s": [1.0, 0.0, 0.0],
        },
        {
            "id": "mf_ok",
            "type": "magnetic_force",
            "position_m": [0.0, 0.0, 0.0],
            "charge_C": 1e-6,
            "velocity_m_s": [4.0, 0.0, 0.0],
        },
        {"id": "wf_ok", "type": "wire_force_per_length", "wire_id": "wire_extra", "axis_distance_m": 0.0},
    ]
    msum, mdir = _run_static(tmp_path, store, rev_both, new_ids, mixed_v3, "v3-all5", "run-v3-all5")
    assert msum["status"] == "partial"
    assert msum["execution_complete"] is False
    assert msum["request_statuses"] == {
        "b_on_shell": "ok",
        "e_on_shell": "domain_error",
        "em_on_shell": "domain_error",
        "mf_ok": "ok",
        "wf_ok": "ok",
    }
    _, _, _, m_obs = model_runs.inspect_run(mdir, expected_reference=rev_both)
    m_by = {r["id"]: r for r in m_obs["results"]}
    assert m_by["em_on_shell"]["electric_status"] == "domain_error"
    assert m_by["em_on_shell"]["magnetic_status"] == "ok"
    assert m_by["em_on_shell"]["magnetic_force_N"] is not None
    assert "value" not in m_by["em_on_shell"]
    # Wire force per length on wire_extra (I=2 A, +z) in uniform B=(0,0,0.5) T: t x B = 0 -> [0,0,0].
    np.testing.assert_allclose(m_by["wf_ok"]["value"], [0.0, 0.0, 0.0], atol=1e-20)


def test_negative_guards_tamper_detection_and_comparison_overflow_for_forces(tmp_path):
    """Superluminal speed, bad wire_id, trajectory mode, gauge preflight, tamper checks, F08/F09."""
    (store, root), source_ids = _import_example(
        tmp_path, "examples/magnetic/velocity_selector.json", "neg-v3"
    )
    # 1. Superluminal velocity rejected in execute (status='rejected').
    s_fast, _ = _run_static(
        tmp_path, store, root, source_ids,
        [{"id": "f_c", "type": "electromagnetic_force", "position_m": [0.0, 0.0, 0.0],
          "charge_C": 1e-6, "velocity_m_s": [3e8, 0.0, 0.0]}],
        "fast-v", "run-fast-v",
    )
    assert s_fast["status"] == "rejected"

    # 2. wire_force_per_length referencing a non-wire (magnet) rejected with wrong_role.
    s_badwire, _ = _run_static(
        tmp_path, store, root, source_ids,
        [{"id": "wf_bad", "type": "wire_force_per_length", "wire_id": "magnet", "axis_distance_m": 0.0}],
        "bad-wire", "run-bad-wire",
    )
    assert s_badwire["status"] == "rejected"
    assert s_badwire["code"] == "wrong_role"

    # 3. Particle addition refused on static_electromagnetic_field.
    add_p = _write(
        tmp_path / "add-p.json",
        {
            "proposal_version": 2,
            "proposal_id": "prop-add-p",
            "revision_id": "rev-add-p",
            "parent": root,
            "category": "structural_change",
            "operation": "add_particle",
            "target_id": "ion",
            "expected_role": "particle",
            "scenario_intent": "teacher_hypothesis",
            "provenance": _origin("Particles forbidden in static EM"),
            "particle": {"mass_kg": 1.0, "charge_C": 1.0, "position_m": [0.0, 0.0, 0.0], "velocity_m_s": [0.0, 0.0, 0.0]},
        },
    )
    assert store.revise(add_p)["status"] == "rejected"

    # 4. Preflight refuses uniform_E.origin_m gauge shift sweep without creating output.
    obs_ok = [{"id": "f0", "type": "electromagnetic_force", "position_m": [0.0, 0.0, 0.0],
               "charge_C": 1e-6, "velocity_m_s": [4.0, 0.0, 0.0]}]
    s_ok, base_dir = _run_static(tmp_path, store, root, source_ids, obs_ok, "ok-base", "run-ok-base")
    assert s_ok["execution_complete"] is True
    bad_sweep = _write(
        tmp_path / "bad-gauge.json",
        {
            "sweep_version": 1,
            "id": "bad-g",
            "parent": root,
            "target_id": "plates",
            "expected_role": "source",
            "category": "component_property",
            "property": "origin_m",
            "expected_value": [0.0, 0.0, 0.0],
            "values": [[1.0, 0.0, 0.0]],
            "scenario_intent": "teacher_hypothesis",
            "provenance": _origin("Gauge shift must fail preflight"),
        },
    )
    with pytest.raises(RevisionError) as exc_g:
        sweeps.run_sweep(bad_sweep, store_path=store.path, using=base_dir, output=tmp_path / "bad-g-out")
    assert exc_g.value.code == "unsupported_change"
    assert not (tmp_path / "bad-g-out").exists()

    # 5. Semantic tamper detection in inspect_run (re-sealed integrity.json).
    def _reseal_run(rdir: Path):
        (rdir / "integrity.json").write_bytes(encode({"files": model_runs._inventory(rdir)}))

    # 5a. Tampered observations.json value disagrees with native/result.json.
    t1 = tmp_path / "tamper-obs"
    shutil.copytree(base_dir, t1)
    obs_tampered = decode((t1 / "native/observations.json").read_bytes())
    obs_tampered["results"][0]["value"] = [999.0, 0.0, 0.0]
    (t1 / "native/observations.json").write_bytes(encode(obs_tampered))
    _reseal_run(t1)
    with pytest.raises(RevisionError, match="disagree"):
        model_runs.inspect_run(t1)

    # 5b. Tampered native/result.json marking total force 'ok' while electric contribution failed.
    t2 = tmp_path / "tamper-v3-status"
    shutil.copytree(base_dir, t2)
    res_tampered = decode((t2 / "native/result.json").read_bytes())
    res_tampered["electric_probes"][0]["status"] = "domain_error"
    res_tampered["electric_probes"][0]["total_E_N_C"] = None
    res_tampered["force_observations"][0]["electric"]["status"] = "domain_error"
    res_tampered["force_observations"][0]["electric"]["force_N"] = None
    res_tampered["status"] = "partial"
    (t2 / "native/result.json").write_bytes(encode(res_tampered))
    _reseal_run(t2)
    with pytest.raises(RevisionError, match="cannot be ok"):
        model_runs.inspect_run(t2)

    # 6. F08 comparison against rejected run preserves observation ID and status='rejected'.
    _, rej_dir = _run_static(
        tmp_path, store, root, source_ids, obs_ok, "rej-traj", "run-rej-traj"
    )
    # Force a rejected trajectory analysis on the same investigation.
    bad_ana = _write(tmp_path / "traj-ana.json", {"analysis_version": 1, "id": "bad", "mode": "trajectory"})
    rej_traj_dir = tmp_path / "run-rej-mode"
    s_rej = model_runs.execute(
        store.path,
        tmp_path / "run-ok-base.ref.json",
        tmp_path / "run-ok-base.inv.json",
        bad_ana,
        tmp_path / "run-ok-base.view.json",
        rej_traj_dir,
        run_id="rej-mode",
    )
    assert s_rej["status"] == "rejected"
    cmp_rej = model_runs.compare_runs(base_dir, rej_traj_dir)
    assert cmp_rej["status"] == "rejected"
    assert [m["id"] for m in cmp_rej["measurements"]] == ["f0"]
    assert cmp_rej["measurements"][0]["comparison"] == "not_available"

    # 7. F09 comparison overflow on V2 magnetic_force subtraction stays partial with difference=None.
    ovf_dir = tmp_path / "ovf"
    ovf_dir.mkdir()
    ovf_doc = {
        "model_version": 1,
        "kind": "static_magnetic_field",
        "sources": [{"id": "b_huge", "type": "uniform_magnetic_field", "B_T": [0.0, 0.0, -1e308]}],
        "probes": [{"id": "p0", "position_m": [0.0, 0.0, 0.0]}],
    }
    ovf_src = _write(ovf_dir / "src.json", ovf_doc)
    ovf_assign = _write(
        ovf_dir / "assign.json",
        {
            "import_version": 1,
            "model_id": "ovf-force",
            "revision_id": "root",
            "source_sha256": sha256(ovf_src.read_bytes()),
            "source_ids": ["b_huge"],
            "particle_ids": [],
            "default_origin": _origin(),
            "interpretation": _interpretation("Overflow force comparison"),
        },
    )
    ovf_store, ovf_root = ModelStore.import_legacy(ovf_src, ovf_assign, ovf_dir / "store")
    ovf_obs = [{"id": "f_huge", "type": "magnetic_force", "position_m": [0.0, 0.0, 0.0],
                "charge_C": 1.0, "velocity_m_s": [1.0, 0.0, 0.0]}]
    s_left, left_dir = _run_static(ovf_dir, ovf_store, ovf_root, ["b_huge"], ovf_obs, "left", "run-left")
    assert s_left["execution_complete"] is True
    flip_prop = _write(
        ovf_dir / "flip.json",
        {
            "proposal_version": 1,
            "proposal_id": "prop-flip",
            "revision_id": "rev-flip",
            "parent": ovf_root,
            "category": "external_input",
            "target_id": "b_huge",
            "expected_role": "source",
            "property": "B_T",
            "expected_value": [0.0, 0.0, -1e308],
            "value": [0.0, 0.0, 1e308],
            "scenario_intent": "illustrative_exploration",
            "provenance": _origin("Flip huge B"),
        },
    )
    ovf_right = ovf_store.revise(flip_prop)["reference"]
    s_right, right_dir = _run_static(ovf_dir, ovf_store, ovf_right, ["b_huge"], ovf_obs, "right", "run-right")
    assert s_right["execution_complete"] is True
    cmp_ovf = model_runs.compare_runs(left_dir, right_dir)
    assert cmp_ovf["status"] == "partial"
    assert cmp_ovf["measurements"][0]["comparison"] == "numerical_range_error"
    assert cmp_ovf["measurements"][0]["difference"] is None


def test_capabilities_bidirectional_alignment_for_static_electromagnetic_field(tmp_path):
    """Capabilities accurately advertises V2/V3/V4 observations and bidirectional static_electromagnetic_field sweeps."""
    caps = get_capabilities()
    nm = caps["named_model_workflow"]
    assert "static_electromagnetic_field" in nm["supported_kinds"]
    assert "static_electromagnetic_field" in nm["sweep_kinds"]
    assert nm["static_magnetic_field"]["observations"] == [
        "magnetic_field",
        "magnetic_force",
        "wire_force_per_length",
    ]
    assert nm["static_electromagnetic_field"]["observations"] == [
        "magnetic_field",
        "electric_field",
        "magnetic_force",
        "electromagnetic_force",
        "wire_force_per_length",
    ]
    assert nm["static_electromagnetic_field"]["recorded_preview"] is False

    # Build a static_electromagnetic_field model containing ALL 4 magnetic and ALL 6 electric source types.
    em_doc = {
        "model_version": 3,
        "kind": "static_electromagnetic_field",
        "sources": [
            {"id": "m_uni", "type": "uniform_magnetic_field", "B_T": [0.0, 0.0, 1.0]},
            {"id": "m_wire", "type": "infinite_straight_wire", "origin_m": [0.0, 5.0, 0.0], "axis_direction": [0.0, 0.0, 1.0], "current_A": 1.0},
            {"id": "m_seg", "type": "finite_straight_wire_segment", "start_m": [0.0, 6.0, 0.0], "end_m": [0.0, 6.0, 1.0], "current_A": 1.0},
            {"id": "m_loop", "type": "circular_current_loop", "center_m": [0.0, 7.0, 0.0], "normal": [0.0, 0.0, 1.0], "radius_m": 1.0, "current_A": 1.0},
        ],
        "electric_sources": [
            {"id": "e_uni", "type": "uniform", "field_N_C": [0.0, 1.0, 0.0], "origin_m": [0.0, 0.0, 0.0]},
            {"id": "e_pt", "type": "point", "charge_C": 1e-12, "center_m": [0.0, -5.0, 0.0]},
            {"id": "e_sph", "type": "solid_sphere", "charge_C": 1e-12, "radius_m": 0.5, "center_m": [0.0, -7.0, 0.0]},
            {"id": "e_sh", "type": "shell", "charge_C": 1e-12, "radius_m": 0.5, "center_m": [0.0, -9.0, 0.0]},
            {"id": "e_line", "type": "line", "charge_per_m_C_m": 1e-12, "center_m": [0.0, -11.0, 0.0], "direction": [0.0, 0.0, 1.0], "reference_radius_m": 1.0},
            {"id": "e_plane", "type": "plane", "charge_per_m2_C_m2": 1e-12, "center_m": [0.0, -13.0, 0.0], "normal": [0.0, 1.0, 0.0]},
        ],
        "probes": [{"id": "p0", "position_m": [0.0, 0.0, 0.0]}],
        "force_observations": [{"id": "f0", "probe_id": "p0", "charge_C": 1e-6, "velocity_m_s": [1.0, 0.0, 0.0]}],
    }
    src = _write(tmp_path / "em_all.json", em_doc)
    assign = _write(
        tmp_path / "em_assign.json",
        {
            "import_version": 1,
            "model_id": "em-all",
            "revision_id": "root",
            "source_sha256": sha256(src.read_bytes()),
            "source_ids": [s["id"] for s in em_doc["sources"]] + [s["id"] for s in em_doc["electric_sources"]],
            "particle_ids": [],
            "default_origin": _origin(),
            "interpretation": _interpretation("All static EM source types"),
        },
    )
    store, ref = ModelStore.import_legacy(src, assign, tmp_path / "store")
    parent, _ = store.read(ref)
    em_sweeps = nm["static_electromagnetic_field"]["sweeps"]
    id_by_type = {s["type"]: s["id"] for s in em_doc["sources"] + em_doc["electric_sources"]}
    advertised_by_id = {}
    for grp in ("magnetic_source", "electric_source"):
        for stype, cat_map in em_sweeps[grp].items():
            advertised_by_id[id_by_type[stype]] = {
                (cat, prop) for cat, props in cat_map.items() for prop in props
            }

    all_categories = ("component_property", "external_input", "initial_condition", "structural_change")
    for eid, entity in parent["entities"].items():
        admitted = advertised_by_id[eid]
        for prop, actual in entity["properties"].items():
            new_val = (
                [x + 1.0 for x in actual]
                if isinstance(actual, list)
                else (actual + 1.0 if type(actual) in (int, float) else "other")
            )
            for cat in all_categories:
                spec = {
                    "sweep_version": 1,
                    "id": "cap-em",
                    "parent": ref,
                    "target_id": eid,
                    "expected_role": "source",
                    "category": cat,
                    "property": prop,
                    "expected_value": actual,
                    "values": [new_val],
                    "scenario_intent": "illustrative_exploration",
                    "provenance": _origin(),
                }
                if (cat, prop) in admitted:
                    sweeps.validate_spec(spec, parent)
                else:
                    with pytest.raises((RevisionError, ValueError)):
                        sweeps.validate_spec(spec, parent)

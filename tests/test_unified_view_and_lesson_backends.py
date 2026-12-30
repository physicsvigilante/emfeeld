"""Tests for unified `emfeeld view` dispatch and lesson backend consolidation."""
from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
from scipy.constants import mu_0

from emfeeld import (
    capabilities,
    circular_loop_magnetism,
    cli,
    conducting_cavity,
    conductor_cavity,
    explore,
    lorentz_dynamics,
)
from emfeeld.circular_loop_source import CircularCurrentLoop
from emfeeld.model_revisions import encode


def _prov() -> dict:
    return {
        "origin": "illustrative_choice",
        "reason": "Unified view test",
        "evidence": "tests/test_unified_view_and_lesson_backends.py",
    }


def _interp(statement: str = "Unified view test") -> dict:
    return {
        "statement": statement,
        "assumptions": ["Prescribed static sources"],
        "unresolved": [],
        "scenario_intent": "illustrative_exploration",
    }


def test_circular_loop_axis_field_delegates_to_authoritative_backend():
    # Oblique non-unit normal normalized cleanly by CircularCurrentLoop and CircularLoopState
    normal = (1.0, 2.0, -2.0)
    u = np.asarray(normal, dtype=float) / 3.0
    R = 0.35
    I = -4.25
    z = 0.6

    loop = CircularCurrentLoop(center_m=(0.2, -0.1, 0.5), normal=normal, radius_m=R, current_A=I)
    state = circular_loop_magnetism.CircularLoopState(
        centre_m=(0.2, -0.1, 0.5), normal_direction=normal, current_A=I, radius_m=R, probe_z_m=z
    )

    b_loop = loop.axis_field(z)
    b_lesson = circular_loop_magnetism.axis_field(state)
    expected = (mu_0 * I * R * R / (2.0 * math.hypot(R, z) ** 3)) * u

    np.testing.assert_allclose(b_loop, expected, rtol=1e-14, atol=0.0)
    np.testing.assert_allclose(b_lesson, b_loop, rtol=1e-14, atol=0.0)
    # Must also match full 3D off-axis/on-axis field_at at the exact axial point for axis-aligned normal
    loop_z = CircularCurrentLoop(center_m=(0.0, 0.0, 0.0), normal=(0.0, 0.0, 1.0), radius_m=R, current_A=I)
    np.testing.assert_allclose(loop_z.axis_field(z), loop_z.field_at([0.0, 0.0, z]), rtol=1e-14, atol=0.0)

    # Zero current returns exact zeros; bool or nonfinite z_m rejected
    loop_zero = CircularCurrentLoop(center_m=(0.0, 0.0, 0.0), normal=(0.0, 0.0, 1.0), radius_m=R, current_A=0.0)
    np.testing.assert_array_equal(loop_zero.axis_field(z), np.zeros(3))
    for bad_z in (True, False, float("nan"), float("inf"), 1e6):
        with pytest.raises(ValueError):
            loop.axis_field(bad_z)


@pytest.mark.parametrize(
    "mode,q_cond",
    [
        ("grounded", 0.0),
        ("isolated", 0.0),
        ("isolated", 3.5e-9),
    ],
)
def test_conductor_cavity_lesson_matches_authoritative_conducting_cavity_backend(mode, q_cond):
    model = conductor_cavity.ConductorCavity(
        inner_radius_m=1.0,
        outer_radius_m=1.6,
        charge_C=2.0e-9,
        charge_position_m=(0.45, -0.2, 0.15),
        mode=mode,
        conductor_charge_C=q_cond,
    )
    probe_in = [0.1, 0.5, -0.2]
    probe_wall = [1.3, 0.0, 0.0]
    probe_out = [2.4, -0.8, 0.6]
    dir_in = np.array([1.0, 2.0, -2.0]) / 3.0
    dir_out = np.array([0.0, 1.0, 0.0])

    packet = model.to_conducting_cavity_packet(
        probes=[
            {"id": "p_in", "position_m": probe_in},
            {"id": "p_wall", "position_m": probe_wall},
            {"id": "p_out", "position_m": probe_out},
        ],
        surface_probes=[
            {"id": "s_in", "surface": "inner", "position_m": (dir_in * model.inner_radius_m).tolist()},
            {"id": "s_out", "surface": "outer", "position_m": (dir_out * model.outer_radius_m).tolist()},
        ],
    )
    auth = conducting_cavity.evaluate(encode(packet))
    assert auth["status"] == "ok"

    # Global quantities
    assert math.isclose(model.conductor_potential_V, auth["conductor_potential_V"], rel_tol=1e-13, abs_tol=1e-12)
    assert math.isclose(model.outer_charge_C, auth["outer_surface_charge_C"], rel_tol=1e-13, abs_tol=1e-24)
    assert math.isclose(-model.charge_C, auth["inner_surface_charge_C"], rel_tol=1e-13, abs_tol=1e-24)

    # Interior, metal-wall, and exterior fields & potentials
    probes_by_id = {p["probe_id"]: p for p in auth["probes"]}
    pts = np.array([probe_in, probe_wall, probe_out])
    lesson_E = model.field(pts)
    lesson_V = model.potential(pts)
    for idx, pid in enumerate(("p_in", "p_wall", "p_out")):
        np.testing.assert_allclose(lesson_E[idx], probes_by_id[pid]["E_N_C"], rtol=1e-12, atol=1e-12)
        assert math.isclose(lesson_V[idx], probes_by_id[pid]["V_V"], rel_tol=1e-12, abs_tol=1e-12)

    # Inner and outer surface charge densities
    surf_by_id = {s["probe_id"]: s for s in auth["surface_probes"]}
    sigma_in = float(model.inner_density(dir_in))
    assert math.isclose(sigma_in, surf_by_id["s_in"]["sigma_C_per_m2"], rel_tol=1e-12, abs_tol=1e-20)
    assert math.isclose(model.outer_density_C_m2, surf_by_id["s_out"]["sigma_C_per_m2"], rel_tol=1e-12, abs_tol=1e-20)


def test_unified_view_headless_validation_and_safety(tmp_path, monkeypatch):
    # 1. Capabilities advertises unified view targets
    cat = capabilities.get_capabilities()
    assert len(cat["explore_facade"]["unified_view_targets"]) == 4

    # 2. Invalid observation packet must fail BEFORE viewer import
    bad_packet = tmp_path / "bad_pkt.json"
    bad_packet.write_bytes(
        encode(
            {
                "observation_schema_version": 1,
                "scene": {
                    "schema_version": 1,
                    "title": "Bad obs",
                    "kind": "electric",
                    "sources": [{"type": "point", "charge_C": 1e-9}],
                    "bounds_m": [-2, 2, -2, 2, -2, 2],
                },
                "observations": [{"id": "bad", "type": "nonexistent_obs", "position_m": [1, 0, 0]}],
            }
        )
    )
    assert cli.main(["view", str(bad_packet)]) == 2

    # 3. Static-only explore directory refuses view (never silently simulates motion)
    static_exp = tmp_path / "static-exp"
    explore.run_explore(
        {
            "explore_version": 1,
            "id": "static-no-view",
            "title": "Static magnetic explore",
            "kind": "static_magnetic_field",
            "provenance": _prov(),
            "interpretation": _interp(),
            "model": {"sources": [{"id": "b0", "type": "uniform_magnetic_field", "B_T": [0, 0, 1]}]},
            "observations": [{"id": "p0", "type": "magnetic_field", "position_m": [0, 0, 0]}],
        },
        static_exp,
    )
    assert cli.main(["view", str(static_exp)]) == 2

    # 4. Non-explore / non-run directory refused
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    assert cli.main(["view", str(empty_dir)]) == 2

    # 5. Nonzero --sample-index rejected on non-sealed file
    scene_file = tmp_path / "s.json"
    scene_file.write_bytes(
        encode(
            {
                "schema_version": 1,
                "title": "S",
                "kind": "electric",
                "sources": [{"type": "point", "charge_C": 1e-9}],
                "bounds_m": [-2, 2, -2, 2, -2, 2],
            }
        )
    )
    assert cli.main(["view", str(scene_file), "--sample-index", "1"]) == 2

    # 6. Screenshot inside sealed explore dir refused before calling present_run
    lor_exp = tmp_path / "lor-exp"
    explore.run_explore(
        {
            "explore_version": 1,
            "id": "lor-view-safe",
            "title": "Lorentz explore",
            "kind": "lorentz_motion",
            "provenance": _prov(),
            "interpretation": _interp(),
            "model": {
                "magnetic_sources": [{"id": "b0", "type": "uniform_magnetic_field", "B_T": [0, 0, 1]}],
                "particles": [
                    {
                        "id": "ion",
                        "mass_kg": 1.0,
                        "charge_C": 1.0,
                        "position_m": [0, 0, 0],
                        "velocity_m_s": [1, 0, 0],
                    }
                ],
            },
            "analysis": {"mode": "trajectory", "duration_s": 0.5, "samples": 11},
            "observations": [
                {"id": "p_end", "type": "trajectory_sample", "particle_id": "ion", "quantity": "position", "sample_index": 10}
            ],
        },
        lor_exp,
    )
    assert cli.main(["view", str(lor_exp), "--screenshot", str(lor_exp / "evil.png")]) == 2

    # 7. Saved Lorentz report playback via unified view NEVER calls lorentz_dynamics.evaluate
    report_bytes = encode(
        lorentz_dynamics.evaluate(
            encode(
                {
                    "model_version": 1,
                    "kind": "lorentz_motion",
                    "magnetic_sources": [{"id": "b0", "type": "uniform_magnetic_field", "B_T": [0, 0, 1]}],
                    "electric_sources": [],
                    "particles": [
                        {
                            "id": "ion",
                            "mass_kg": 1.0,
                            "charge_C": 1.0,
                            "position_m": [0, 0, 0],
                            "velocity_m_s": [1, 0, 0],
                        }
                    ],
                    "time": {"duration_s": 0.2, "samples": 5},
                }
            )
        )
    )
    saved_rep = tmp_path / "saved_lorentz_report.json"
    saved_rep.write_bytes(report_bytes)

    def _forbid_solve(*_a, **_kw):
        raise AssertionError("saved report playback must never re-solve")

    monkeypatch.setattr(lorentz_dynamics, "evaluate", _forbid_solve)
    from emfeeld import lorentz_view

    called = []

    class _FakePlot:
        def show(self, screenshot=None):
            called.append(screenshot)
            if screenshot:
                Path(screenshot).write_bytes(b"\x89PNG\r\n\x1a\nfake")

        def close(self):
            pass

    monkeypatch.setattr(lorentz_view, "render_lorentz_pyvista", lambda pres, **kw: _FakePlot())
    out_png = tmp_path / "rep_shot.png"
    assert cli.main(["view", str(saved_rep), "--screenshot", str(out_png)]) == 0
    assert out_png.is_file() and out_png.stat().st_size > 0
    assert len(called) == 1


def test_no_pyvista_import_on_cli_non_view_and_lesson_modules():
    code = (
        "import sys; "
        "import emfeeld.cli, emfeeld.circular_loop_magnetism, emfeeld.circular_loop_source, emfeeld.conductor_cavity; "
        "assert not any(m.startswith(('pyvista', 'vtk')) for m in sys.modules)"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_pr95_r1_fixes_axis_field_precision_capabilities_cli_preflight_and_cavity_iterables(tmp_path):
    # P2-1: CircularCurrentLoop.axis_field must reject subnormal precision loss / flush-to-zero like field_at.
    loop_sub = CircularCurrentLoop(center_m=(0.0, 0.0, 0.0), normal=(1.0, 1e-300, 0.0), radius_m=1e5, current_A=1e-6)
    with pytest.raises(ValueError, match="lost precision"):
        loop_sub.axis_field(0.0)
    loop_flush = CircularCurrentLoop(center_m=(0.0, 0.0, 0.0), normal=(1.0, 1e-305, 0.0), radius_m=1e-8, current_A=1e-6)
    with pytest.raises(ValueError, match="lost precision|underflowed"):
        loop_flush.axis_field(1e5)

    # P2-2: Capability catalogue commands.view_packet_note must not contradict explore_facade.unified_view_targets.
    cat = capabilities.get_capabilities()
    assert "does not accept observation packets" not in cat["commands"]["view_packet_note"]
    assert "observation packet" in cat["commands"]["view_packet_note"]

    # P2-3: --sample-index 0 rejected on capabilities, non-view commands, and non-sealed files.
    with pytest.raises(SystemExit) as exc_cap:
        cli.main(["capabilities", "--sample-index", "0"])
    assert exc_cap.value.code == 2

    scene_file = tmp_path / "s.json"
    scene_file.write_bytes(
        encode(
            {
                "schema_version": 1,
                "title": "S",
                "kind": "electric",
                "sources": [{"type": "point", "charge_C": 1e-9}],
                "bounds_m": [-2, 2, -2, 2, -2, 2],
            }
        )
    )
    with pytest.raises(SystemExit) as exc_val:
        cli.main(["validate", str(scene_file), "--sample-index", "0"])
    assert exc_val.value.code == 2
    assert cli.main(["view", str(scene_file), "--sample-index", "0"]) == 2

    # P2-3: Existing directory --screenshot rejected in preflight (both without and with .png suffix).
    dir_nosuf = tmp_path / "existing_dir"
    dir_nosuf.mkdir()
    assert cli.main(["view", str(scene_file), "--screenshot", str(dir_nosuf)]) == 2
    assert not (tmp_path / "existing_dir.png").exists()

    dir_png = tmp_path / "existing_dir.png"
    dir_png.mkdir()
    assert cli.main(["view", str(scene_file), "--screenshot", str(dir_png)]) == 2

    # P3-4: Non-.png --screenshot extension rejected for sealed directories.
    lor_exp = tmp_path / "lor-exp-ext"
    explore.run_explore(
        {
            "explore_version": 1,
            "id": "lor-ext",
            "title": "Lorentz ext test",
            "kind": "lorentz_motion",
            "provenance": _prov(),
            "interpretation": _interp(),
            "model": {
                "magnetic_sources": [{"id": "b0", "type": "uniform_magnetic_field", "B_T": [0, 0, 1]}],
                "particles": [
                    {
                        "id": "ion",
                        "mass_kg": 1.0,
                        "charge_C": 1.0,
                        "position_m": [0, 0, 0],
                        "velocity_m_s": [1, 0, 0],
                    }
                ],
            },
            "analysis": {"mode": "trajectory", "duration_s": 0.2, "samples": 5},
            "observations": [
                {"id": "p_end", "type": "trajectory_sample", "particle_id": "ion", "quantity": "position", "sample_index": 4}
            ],
        },
        lor_exp,
    )
    bad_jpg = tmp_path / "shot.jpg"
    assert cli.main(["view", str(lor_exp), "--screenshot", str(bad_jpg)]) == 2
    assert not bad_jpg.exists()

    # P3-5: ConductorCavity.to_conducting_cavity_packet handles empty generators & deep-copies nested dicts.
    cav = conductor_cavity.ConductorCavity()
    probe_dict = {"id": "p1", "position_m": [0.1, 0.2, 0.0]}
    pkt = cav.to_conducting_cavity_packet(
        probes=(x for x in ()),
        surface_probes=[probe_dict],
        charge_force_observations=(x for x in ()),
    )
    assert "probes" not in pkt
    assert "charge_force_observations" not in pkt
    probe_dict["position_m"][0] = 999.0
    assert pkt["surface_probes"][0]["position_m"][0] == 0.1

"""Real PyVista offscreen rendering tests for unified `python -m emfeeld view`."""
from __future__ import annotations

from pathlib import Path

import pytest

from emfeeld import cli, explore, lorentz_dynamics
from emfeeld.model_revisions import encode

ROOT = Path(__file__).resolve().parents[1]


def _assert_png(path: Path) -> None:
    assert path.is_file()
    raw = path.read_bytes()
    assert raw.startswith(b"\x89PNG\r\n\x1a\n")
    assert len(raw) > 2000


def test_unified_view_real_pyvista_packet_lorentz_and_sealed_dirs(tmp_path, monkeypatch):
    # 1. Observation packet JSON -> offscreen PNG
    pkt_png = tmp_path / "pkt.png"
    assert cli.main(["view", str(ROOT / "examples/observations/gravity_composition.json"), "--screenshot", str(pkt_png)]) == 0
    _assert_png(pkt_png)

    # 2. Lorentz model JSON -> evaluates once and renders offscreen PNG
    lor_model_png = tmp_path / "lor_model.png"
    assert cli.main(["view", str(ROOT / "examples/magnetic/crossed_field_trajectories.json"), "--screenshot", str(lor_model_png)]) == 0
    _assert_png(lor_model_png)

    # 3. Sealed explore lorentz_motion directory -> renders recorded baseline without re-solving
    exp_dir = tmp_path / "lor-explore"
    explore.run_explore(
        {
            "explore_version": 1,
            "id": "lor-view-rt",
            "title": "Lorentz view runtime",
            "kind": "lorentz_motion",
            "provenance": {
                "origin": "illustrative_choice",
                "reason": "Viewer runtime test",
                "evidence": "viewer_tests/test_unified_view_runtime.py",
            },
            "interpretation": {
                "statement": "Cyclotron trajectory preview",
                "assumptions": ["Fixed uniform magnetic field"],
                "unresolved": [],
                "scenario_intent": "illustrative_exploration",
            },
            "model": {
                "magnetic_sources": [{"id": "b0", "type": "uniform_magnetic_field", "B_T": [0.0, 0.0, 1.0]}],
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
            "analysis": {"mode": "trajectory", "duration_s": 0.5, "samples": 11},
            "observations": [
                {"id": "p_end", "type": "trajectory_sample", "particle_id": "ion", "quantity": "position", "sample_index": 10}
            ],
        },
        exp_dir,
    )

    # 4. Saved Lorentz report JSON -> strictly read-only playback (forbid re-solving!)
    saved_rep = tmp_path / "saved_rep.json"
    saved_rep.write_bytes(
        encode(lorentz_dynamics.evaluate((ROOT / "examples/magnetic/crossed_field_trajectories.json").read_bytes()))
    )

    def _forbid_solve(*_a, **_kw):
        raise AssertionError("recorded view must never re-solve")

    monkeypatch.setattr(lorentz_dynamics, "evaluate", _forbid_solve)

    rep_png = tmp_path / "lor_rep.png"
    assert cli.main(["view", str(saved_rep), "--screenshot", str(rep_png)]) == 0
    _assert_png(rep_png)

    exp_png = tmp_path / "exp_shot.png"
    assert cli.main(["view", str(exp_dir), "--screenshot", str(exp_png), "--sample-index", "5"]) == 0
    _assert_png(exp_png)

    # 5. Direct sealed model_runs directory (`exp_dir/baseline`) -> renders recorded run without re-solving
    run_png = tmp_path / "run_shot.png"
    assert cli.main(["view", str(exp_dir / "baseline"), "--screenshot", str(run_png), "--sample-index", "3"]) == 0
    _assert_png(run_png)

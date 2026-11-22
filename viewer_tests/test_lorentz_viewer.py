"""Real offscreen PyVista runtime tests for emfeeld.lorentz_view."""
import json
from pathlib import Path

import pytest

from emfeeld import lorentz_dynamics
from emfeeld.lorentz_view import load_presentation_for_cli, main, render_lorentz_pyvista


EXAMPLE = Path(__file__).resolve().parents[1] / "examples/magnetic/crossed_field_trajectories.json"


def test_real_pyvista_offscreen_recorded_playback_and_screenshot(tmp_path, monkeypatch):
    report = lorentz_dynamics.evaluate(EXAMPLE.read_bytes())
    report_path = tmp_path / "recorded_lorentz.json"
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    # Guarantee recorded playback and screenshot never re-solve
    def _forbid(*_args, **_kwargs):
        raise AssertionError("recorded viewer must not re-solve")

    monkeypatch.setattr(lorentz_dynamics, "evaluate", _forbid)
    monkeypatch.setattr(lorentz_dynamics, "integrate_lorentz", _forbid)

    pres = load_presentation_for_cli(report_path, model_path=EXAMPLE)
    plot = render_lorentz_pyvista(pres, off_screen=True, replay_seconds=4.0)
    try:
        ctrl = plot._emfeeld_playback
        markers = plot._emfeeld_markers
        assert ctrl.state.playing is False
        assert ctrl.state.index == 0
        assert tuple(markers[0].position) == pytest.approx(pres.frame(0).positions_m[0])

        # Step forward one saved sample
        ctrl.forward()
        assert ctrl.state.index == 1
        assert ctrl.state.playing is False
        assert tuple(markers[0].position) == pytest.approx(pres.frame(1).positions_m[0])

        # Seek halfway
        ctrl.seek(pres.duration_s / 2.0)
        mid_idx = ctrl.state.index
        assert mid_idx > 1
        assert tuple(markers[1].position) == pytest.approx(pres.frame(mid_idx).positions_m[1])

        # Play via synthetic clock + TimerEvent
        now = [10.0]
        ctrl._clock = lambda: now[0]
        ctrl.toggle()
        assert ctrl.state.playing is True
        now[0] = 11.0
        ctrl.on_timer()
        assert ctrl.state.index > mid_idx

        # Restart returns paused to sample 0
        ctrl.restart()
        assert ctrl.state.playing is False
        assert ctrl.state.index == 0
        assert tuple(markers[0].position) == pytest.approx(pres.frame(0).positions_m[0])
    finally:
        plot.close()

    # End-to-end CLI offscreen PNG capture on recorded report
    shot = tmp_path / "lorentz_crossed.png"
    assert main([str(report_path), "--model", str(EXAMPLE), "--screenshot", str(shot)]) == 0
    assert shot.exists() and shot.stat().st_size > 1000


def test_real_pyvista_renders_solid_sphere_and_default_electric_sources(tmp_path):
    model = {
        "model_version": 1,
        "kind": "lorentz_motion",
        "magnetic_sources": [
            {"id": "b_uni", "type": "uniform_magnetic_field", "B_T": [0, 0, 0.5]},
        ],
        "electric_sources": [
            {"id": "pt_default", "type": "point", "charge_C": 1e-12},
            {"id": "line_default", "type": "line", "charge_per_m_C_m": 1e-12, "reference_radius_m": 1.0},
            {"id": "ball_default", "type": "solid_sphere", "charge_C": 1e-12, "radius_m": 0.4},
        ],
        "particles": [
            {"id": "probe_q", "mass_kg": 1e-6, "charge_C": 1e-6, "position_m": [2.0, 0.0, 0.0], "velocity_m_s": [0.0, 1.0, 0.0]},
        ],
        "time": {"duration_s": 0.5, "samples": 11},
    }
    model_path = tmp_path / "electric_defaults.json"
    model_path.write_text(json.dumps(model), encoding="utf-8")
    shot = tmp_path / "electric_defaults.png"
    assert main([str(model_path), "--screenshot", str(shot)]) == 0
    assert shot.exists() and shot.stat().st_size > 1000


def test_real_pyvista_renders_finite_wire_segment_square_loop(tmp_path):
    square = json.loads((Path(__file__).resolve().parents[1] / "examples/magnetic/square_loop_field.json").read_bytes())
    model = {
        "model_version": 1,
        "kind": "lorentz_motion",
        "magnetic_sources": square["sources"],
        "electric_sources": [],
        "particles": [
            {"id": "ion", "mass_kg": 1e-10, "charge_C": 1e-3, "position_m": [0.2, 0.0, -0.5], "velocity_m_s": [0.1, 0.2, 1.0]},
        ],
        "time": {"duration_s": 1.0, "samples": 21},
    }
    model_path = tmp_path / "square_loop_lorentz.json"
    model_path.write_text(json.dumps(model), encoding="utf-8")
    shot = tmp_path / "square_loop_lorentz.png"
    assert main([str(model_path), "--screenshot", str(shot)]) == 0
    assert shot.exists() and shot.stat().st_size > 1000


def test_real_pyvista_frames_distant_finite_segment_with_stationary_particle(tmp_path):
    """PR #77 P2 regression: distant finite segment actor and camera framing include segment + particle."""
    model = {
        "model_version": 1,
        "kind": "lorentz_motion",
        "magnetic_sources": [
            {
                "id": "far_seg",
                "type": "finite_straight_wire_segment",
                "start_m": [50.0, 0.0, 0.0],
                "end_m": [50.0, 1.0, 0.0],
                "current_A": 5.0,
            }
        ],
        "electric_sources": [],
        "particles": [
            {
                "id": "still",
                "mass_kg": 1.0,
                "charge_C": 0.0,
                "position_m": [0.0, 0.0, 0.0],
                "velocity_m_s": [0.0, 0.0, 0.0],
            }
        ],
        "time": {"duration_s": 1.0, "samples": 2},
    }
    model_path = tmp_path / "far_seg_still.json"
    model_path.write_text(json.dumps(model), encoding="utf-8")
    pres = load_presentation_for_cli(model_path)
    plot = render_lorentz_pyvista(pres, off_screen=True)
    try:
        plot.subplot(0, 0)
        seg_actor = plot.renderer.actors.get("lorentz_segment_far_seg")
        assert seg_actor is not None
        sb = seg_actor.bounds
        xmin, xmax, ymin, ymax, zmin, zmax = pres.bounds_m
        assert xmin <= sb[0] and sb[1] <= xmax
        assert ymin <= sb[2] and sb[3] <= ymax
        assert zmin <= sb[4] and sb[5] <= zmax
        # Camera focal point is centered on the source-inclusive bounds (~x=25), not x=0
        focal = plot.camera.focal_point
        assert 20.0 <= focal[0] <= 30.0
    finally:
        plot.close()


def test_real_pyvista_renders_and_frames_circular_current_loop(tmp_path):
    helmholtz = json.loads((Path(__file__).resolve().parents[1] / "examples/magnetic/helmholtz_coils_field.json").read_bytes())
    model = {
        "model_version": 1,
        "kind": "lorentz_motion",
        "magnetic_sources": helmholtz["sources"],
        "electric_sources": [],
        "particles": [
            {"id": "ion", "mass_kg": 1e-10, "charge_C": 1e-3, "position_m": [0.2, 0.0, -0.2], "velocity_m_s": [0.1, 0.2, 0.5]},
        ],
        "time": {"duration_s": 0.5, "samples": 11},
    }
    model_path = tmp_path / "helmholtz_lorentz.json"
    model_path.write_text(json.dumps(model), encoding="utf-8")
    pres = load_presentation_for_cli(model_path)
    plot = render_lorentz_pyvista(pres, off_screen=True)
    try:
        plot.subplot(0, 0)
        for sid in ("helmholtz_bottom", "helmholtz_top"):
            actor = plot.renderer.actors.get(f"lorentz_loop_{sid}")
            assert actor is not None
            ab = actor.bounds
            xmin, xmax, ymin, ymax, zmin, zmax = pres.bounds_m
            assert xmin <= ab[0] and ab[1] <= xmax
            assert ymin <= ab[2] and ab[3] <= ymax
            assert zmin <= ab[4] and ab[5] <= zmax
    finally:
        plot.close()
    shot = tmp_path / "helmholtz_lorentz.png"
    assert main([str(model_path), "--screenshot", str(shot)]) == 0
    assert shot.exists() and shot.stat().st_size > 1000


def test_real_pyvista_frames_tilted_circular_loop(tmp_path):
    """PR #80 P2 regression: tilted loop actor bounds stay strictly inside pres.bounds_m."""
    model = {
        "model_version": 1,
        "kind": "lorentz_motion",
        "magnetic_sources": [
            {
                "id": "tilted",
                "type": "circular_current_loop",
                "center_m": [0.0, 0.0, 0.0],
                "normal": [2.0, 1.0, 1.0],
                "radius_m": 1.0,
                "current_A": 1.0,
            }
        ],
        "electric_sources": [],
        "particles": [
            {"id": "still", "mass_kg": 1.0, "charge_C": 0.0, "position_m": [0.0, 0.0, 0.0], "velocity_m_s": [0.0, 0.0, 0.0]},
        ],
        "time": {"duration_s": 1.0, "samples": 2},
    }
    model_path = tmp_path / "tilted_loop.json"
    model_path.write_text(json.dumps(model), encoding="utf-8")
    pres = load_presentation_for_cli(model_path)
    plot = render_lorentz_pyvista(pres, off_screen=True)
    try:
        plot.subplot(0, 0)
        actor = plot.renderer.actors.get("lorentz_loop_tilted")
        assert actor is not None
        ab = actor.bounds
        xmin, xmax, ymin, ymax, zmin, zmax = pres.bounds_m
        assert xmin <= ab[0] and ab[1] <= xmax
        assert ymin <= ab[2] and ab[3] <= ymax
        assert zmin <= ab[4] and ab[5] <= zmax
    finally:
        plot.close()

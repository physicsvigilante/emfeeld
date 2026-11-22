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

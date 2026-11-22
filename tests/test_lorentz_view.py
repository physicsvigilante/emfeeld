"""Headless presentation, recorded-playback and safety tests for lorentz_view."""
import json
from pathlib import Path

import pytest

from emfeeld import lorentz_dynamics
from emfeeld.capabilities import get_capabilities
from emfeeld.lorentz_presentation import load_recorded_report, prepare_from_report
from emfeeld.lorentz_view import load_presentation_for_cli, main


EXAMPLE = Path(__file__).resolve().parents[1] / "examples/magnetic/crossed_field_trajectories.json"


def _saved_report(tmp_path: Path, model_bytes: bytes | None = None):
    raw = EXAMPLE.read_bytes() if model_bytes is None else model_bytes
    report = lorentz_dynamics.evaluate(raw)
    report_path = tmp_path / "lorentz_report.json"
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report_path, report


def test_recorded_report_playback_never_resolves(tmp_path, monkeypatch):
    report_path, report = _saved_report(tmp_path)

    def _forbid(*_args, **_kwargs):
        raise AssertionError("recorded playback must not invoke physics solver")

    monkeypatch.setattr(lorentz_dynamics, "evaluate", _forbid)
    monkeypatch.setattr(lorentz_dynamics, "integrate_lorentz", _forbid)

    pres = load_presentation_for_cli(report_path, model_path=EXAMPLE)
    assert pres.source_mode == "recorded (no re-solve)"
    assert pres.report_status == "ok"
    assert pres.samples == len(report["trajectories"][0]["time_s"])
    assert len(pres.trajectories) == 3
    assert len(pres.sources) == 2

    f0 = pres.frame(0)
    f_last = pres.frame(pres.samples - 1)
    assert f0.time_s == 0.0
    assert f_last.time_s == pytest.approx(report["trajectories"][0]["time_s"][-1], rel=0, abs=0)
    assert list(f_last.positions_m[0]) == report["trajectories"][0]["final_position_m"]


def test_recorded_report_rejects_mismatched_model_hash(tmp_path):
    report_path, _ = _saved_report(tmp_path)
    altered = json.loads(EXAMPLE.read_bytes())
    altered["magnetic_sources"][0]["B_T"] = [0, 0, 0.9]
    bad_model = tmp_path / "altered_model.json"
    bad_model.write_text(json.dumps(altered), encoding="utf-8")

    with pytest.raises(ValueError, match="SHA-256"):
        load_recorded_report(report_path, model_path=bad_model)


def test_partial_report_preserves_status_and_failed_notes(tmp_path):
    model = {
        "model_version": 1,
        "kind": "lorentz_motion",
        "magnetic_sources": [
            {"id": "wire", "type": "infinite_straight_wire", "origin_m": [0, 0, 0], "axis_direction": [0, 0, 1], "current_A": 5}
        ],
        "electric_sources": [],
        "particles": [
            {"id": "ok_p", "mass_kg": 1.0, "charge_C": 0.0, "position_m": [1, 0, 0], "velocity_m_s": [0, 0, 0]},
            {"id": "axis_p", "mass_kg": 1.0, "charge_C": 1.0, "position_m": [0, 0, 0], "velocity_m_s": [0, 1, 0]},
        ],
        "time": {"duration_s": 1.0, "samples": 11},
    }
    report = lorentz_dynamics.evaluate(json.dumps(model).encode())
    assert report["status"] == "partial"

    pres = prepare_from_report(report, source_model=model)
    assert pres.report_status == "partial"
    assert [t.id for t in pres.trajectories] == ["ok_p"]
    assert len(pres.failed_trajectories) == 1
    assert pres.failed_trajectories[0].id == "axis_p"
    assert pres.failed_trajectories[0].status == "domain_error"
    # Stationary single point must still yield non-degenerate 3D bounds
    b = pres.bounds_m
    assert b[1] > b[0] and b[3] > b[2] and b[5] > b[4]


def test_refuses_all_failed_or_tampered_reports(tmp_path):
    all_failed_model = {
        "model_version": 1,
        "kind": "lorentz_motion",
        "magnetic_sources": [
            {"id": "wire", "type": "infinite_straight_wire", "origin_m": [0, 0, 0], "axis_direction": [0, 0, 1], "current_A": 5}
        ],
        "electric_sources": [],
        "particles": [
            {"id": "axis_p", "mass_kg": 1.0, "charge_C": 1.0, "position_m": [0, 0, 0], "velocity_m_s": [0, 1, 0]},
        ],
        "time": {"duration_s": 1.0, "samples": 11},
    }
    failed_report = lorentz_dynamics.evaluate(json.dumps(all_failed_model).encode())
    with pytest.raises(ValueError, match="no successful trajectories"):
        prepare_from_report(failed_report)

    _, ok_report = _saved_report(tmp_path)
    tampered = json.loads(json.dumps(ok_report))
    tampered["status"] = "partial"
    with pytest.raises(ValueError, match="inconsistent report status"):
        prepare_from_report(tampered)

    bad_t0 = json.loads(json.dumps(ok_report))
    for row in bad_t0["trajectories"]:
        row["time_s"] = [x + 1.0 for x in row["time_s"]]
    with pytest.raises(ValueError, match="start at 0.0"):
        prepare_from_report(bad_t0)


def test_screenshot_safety_refuses_existing_or_input_overwrite(tmp_path):
    report_path, _ = _saved_report(tmp_path)
    original = report_path.read_bytes()
    assert main([str(report_path), "--screenshot", str(report_path)]) == 2
    assert report_path.read_bytes() == original

    existing = tmp_path / "already.png"
    existing.write_bytes(b"keep-me")
    assert main([str(report_path), "--screenshot", str(existing)]) == 2
    assert existing.read_bytes() == b"keep-me"


def test_capabilities_lists_lorentz_view():
    assert "lorentz_view" in get_capabilities()["commands"]

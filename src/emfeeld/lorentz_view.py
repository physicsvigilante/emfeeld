"""Optional PyVista 3D playback viewer for Lorentz-motion trajectories.

Run with either a saved lorentz_motion report (read-only playback; never solves):
    python -m emfeeld.lorentz_view SAVED_REPORT.json [--model MODEL.json] [--screenshot NEW.png]
or a lorentz_motion model JSON (evaluates once, then displays):
    python -m emfeeld.lorentz_view examples/magnetic/crossed_field_trajectories.json [--screenshot NEW.png]

Controls: Space play/pause (starts paused), Home restart, Left/Right step saved
samples, drag time slider to seek, mouse drag/scroll to orbit and zoom.
Markers, trajectories and infinite-wire/uniform-field cues are schematic only.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
import tempfile
import textwrap

import numpy as np

from .lorentz_presentation import LorentzPresentation, parse_strict_json, prepare_from_report
from .output_safety import protect_saved_evidence
from .playback import PlaybackController, PlaybackState

_COLOR_NAMES = {
    "#1f77b4": "blue",
    "#d62728": "red",
    "#2ca02c": "green",
    "#9467bd": "purple",
    "#ff7f0e": "orange",
    "#17becf": "cyan",
    "#8c564b": "brown",
    "#e377c2": "pink",
}


def _nz(val: float) -> float:
    return 0.0 if val == 0.0 else val


def _wrap_text(text: str, width: int, *, subsequent_indent: str = "") -> str:
    """Wrap long single-line labels cleanly without introducing VTK pipe characters."""
    if len(text) <= width:
        return text
    return textwrap.fill(
        text,
        width=width,
        subsequent_indent=subsequent_indent,
        break_long_words=True,
        break_on_hyphens=False,
    )


def _uniform_cue_geometry(
    lower: np.ndarray,
    upper: np.ndarray,
    direction: np.ndarray,
    uniform_idx: int,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Place a schematic uniform-field arrow strictly inside [lower, upper]."""
    dims = np.maximum(upper - lower, 1e-12)
    span = float(np.max(dims))
    norm = float(np.linalg.norm(direction))
    unit_dir = direction / norm if norm > 0.0 else np.array([0.0, 0.0, 1.0])
    # Fit arrow length strictly inside the box along every active axis.
    max_axis_scale = min(
        (0.70 * float(dims[i]) / abs(float(unit_dir[i])) for i in range(3) if abs(float(unit_dir[i])) > 1e-12),
        default=0.16 * span,
    )
    cue_scale = min(0.16 * span, max_axis_scale)
    half_extent = 0.5 * cue_scale * np.abs(unit_dir)
    # Inset margin ensures the centered arrow shaft + arrowhead stay strictly inside bounds_m.
    margin = np.minimum(np.maximum(half_extent + 0.06 * dims, 0.12 * dims), 0.45 * dims)
    anchor = np.array([lower[0] + margin[0], upper[1] - margin[1], upper[2] - margin[2]], dtype=float)
    # Separate multiple uniform cues (e.g. teal B and gold E) along the roomiest horizontal/vertical axis.
    if uniform_idx > 0:
        avail_y = max(0.0, (upper[1] - margin[1]) - (lower[1] + margin[1]))
        step_y = min(0.18 * span, 0.35 * avail_y) if avail_y > 0.0 else 0.0
        anchor[1] = max(lower[1] + margin[1], anchor[1] - step_y * uniform_idx)
        if step_y == 0.0:
            avail_x = max(0.0, (upper[0] - margin[0]) - (lower[0] + margin[0]))
            step_x = min(0.18 * span, 0.35 * avail_x) if avail_x > 0.0 else 0.0
            anchor[0] = min(upper[0] - margin[0], anchor[0] + step_x * uniform_idx)
    start = anchor - 0.5 * cue_scale * unit_dir
    return start, unit_dir, cue_scale


def _format_hud(presentation: LorentzPresentation, frame, status_text: str) -> str:
    # Avoid '|' in VTK text actors, which treat pipes as tabular column separators.
    lines = [
        _wrap_text(f"Source: {presentation.source_mode}", 42, subsequent_indent="  "),
        f"Global status: {presentation.report_status}",
        f"Sample {frame.index + 1}/{presentation.samples},  t = {_nz(frame.time_s):.6g} s  ({status_text})",
        "",
        "Particles (saved samples; markers schematic):",
    ]
    for tr, pos, spd, kin, pot in zip(
        presentation.trajectories,
        frame.positions_m,
        frame.speeds_m_s,
        frame.kinetic_J,
        frame.potential_J,
    ):
        cname = _COLOR_NAMES.get(tr.color, tr.color)
        drift_str = (
            "unavailable" if tr.normalized_energy_drift is None else f"{tr.normalized_energy_drift:.2e}"
        )
        header = _wrap_text(
            f"  [{cname}] {tr.id} (q={_nz(tr.charge_C):.3g} C, m={tr.mass_kg:.3g} kg)",
            46,
            subsequent_indent="    ",
        )
        lines.append(
            f"{header}\n"
            f"    r = ({_nz(pos[0]):.4g}, {_nz(pos[1]):.4g}, {_nz(pos[2]):.4g}) m,  speed = {_nz(spd):.4g} m/s\n"
            f"    K = {_nz(kin):.4g} J,  U_elec = {_nz(pot):.4g} J,  drift = {drift_str}"
        )
    if presentation.failed_trajectories:
        lines.append("")
        lines.append("Unavailable trajectories (not plotted):")
        for fail in presentation.failed_trajectories:
            lines.append(f"  {fail.id}: {fail.status}")
    if presentation.sources:
        cues = []
        if any(s.domain == "magnetic" and s.kind == "uniform_magnetic_field" for s in presentation.sources):
            cues.append("teal arrow = B dir")
        if any(s.domain == "electric" and s.kind == "uniform" for s in presentation.sources):
            cues.append("gold arrow = E dir")
        if any(
            s.domain == "magnetic" and s.kind in ("infinite_straight_wire", "finite_straight_wire_segment")
            for s in presentation.sources
        ):
            cues.append("orange line = wire")
        if any(s.domain == "magnetic" and s.kind == "circular_current_loop" for s in presentation.sources):
            cues.append("orange ring = loop")
        if cues:
            lines.append("")
            lines.append(_wrap_text("Schematic cues: " + "; ".join(cues), 46, subsequent_indent="  "))
    lines.extend(
        [
            "",
            "Controls: Space play/pause, Home restart",
            "Left/Right step; slider seeks (pauses)",
            "Mouse: drag orbit, scroll zoom",
            "Display time != physical time. Static B does zero work.",
        ]
    )
    return "\n".join(lines)


def render_lorentz_pyvista(
    presentation: LorentzPresentation,
    pv=None,
    *,
    off_screen: bool = False,
    replay_seconds: float = 10.0,
    window_size: tuple[int, int] = (1280, 820),
):
    """Render a prepared LorentzPresentation without touching any physics solver."""
    replay = PlaybackState(presentation.duration_s, presentation.samples, replay_seconds=replay_seconds)
    if pv is None:
        try:
            import pyvista as pv
        except ImportError as exc:
            raise RuntimeError('3D viewer requires: python -m pip install -e ".[view]"') from exc

    class PlaybackPlotter(pv.Plotter):
        def close(self):
            controller = getattr(self, "_emfeeld_playback", None)
            if controller is not None:
                controller.close()
            super().close()

    bounds = np.array(presentation.bounds_m, dtype=float)
    lower, upper = bounds[::2], bounds[1::2]
    center = (lower + upper) / 2.0
    span = float(np.max(upper - lower))

    plot = PlaybackPlotter(
        shape=(1, 2),
        col_weights=(0.60, 0.40),
        border=False,
        off_screen=off_screen,
        window_size=window_size,
    )
    plot.subplot(0, 0)
    plot.set_background("#ffffff", all_renderers=False)
    wrapped_title = _wrap_text(presentation.title, 44)
    plot.add_title(wrapped_title, font_size=9 if "\n" in wrapped_title else 10)

    # Schematic source cues (only if hash-verified model was supplied/live-evaluated).
    uniform_idx = 0
    for src in presentation.sources:
        if src.domain == "magnetic" and src.kind == "infinite_straight_wire" and src.direction is not None:
            origin = np.asarray(src.origin_m, dtype=float)
            axis = np.asarray(src.direction, dtype=float)
            proj = float(np.dot(center - origin, axis))
            anchor = origin + proj * axis
            half = 0.7 * span
            line = pv.Line(anchor - half * axis, anchor + half * axis)
            plot.add_mesh(line, line_width=4, color="#d95f02", show_scalar_bar=False)
            if src.signed_strength:
                sign = 1.0 if src.signed_strength > 0 else -1.0
                arrow = pv.Arrow(
                    start=anchor - 0.1 * span * sign * axis,
                    direction=sign * axis,
                    scale=0.18 * span,
                )
                plot.add_mesh(arrow, color="#d95f02", show_scalar_bar=False)
        elif (
            src.domain == "magnetic"
            and src.kind == "finite_straight_wire_segment"
            and src.origin_m is not None
            and src.end_m is not None
            and src.direction is not None
        ):
            start = np.asarray(src.origin_m, dtype=float)
            end = np.asarray(src.end_m, dtype=float)
            axis = np.asarray(src.direction, dtype=float)
            seg_len = float(np.linalg.norm(end - start))
            plot.add_mesh(
                pv.Line(start, end),
                line_width=4,
                color="#d95f02",
                show_scalar_bar=False,
                name=f"lorentz_segment_{src.id}",
            )
            if src.signed_strength and seg_len > 0:
                sign = 1.0 if src.signed_strength > 0 else -1.0
                mid = 0.5 * (start + end)
                arrow_scale = min(0.18 * span, 0.45 * seg_len)
                arrow = pv.Arrow(
                    start=mid - 0.5 * arrow_scale * sign * axis,
                    direction=sign * axis,
                    scale=arrow_scale,
                )
                plot.add_mesh(arrow, color="#d95f02", show_scalar_bar=False)
        elif (
            src.domain == "magnetic"
            and src.kind == "circular_current_loop"
            and src.origin_m is not None
            and src.direction is not None
            and src.radius_m is not None
        ):
            o = np.asarray(src.origin_m, dtype=float)
            n = np.asarray(src.direction, dtype=float)
            r = float(src.radius_m)
            ref = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
            u = np.cross(n, ref)
            u = u / np.linalg.norm(u)
            v = np.cross(n, u)
            angles = np.linspace(0.0, 2.0 * np.pi, 96, endpoint=False)
            ring_pts = o + r * (np.outer(np.cos(angles), u) + np.outer(np.sin(angles), v))
            plot.add_mesh(
                pv.lines_from_points(ring_pts, close=True),
                line_width=4,
                color="#d95f02",
                show_scalar_bar=False,
                name=f"lorentz_loop_{src.id}",
            )
            if src.signed_strength and r > 0:
                sign = 1.0 if src.signed_strength > 0 else -1.0
                arrow_scale = min(0.18 * span, 0.5 * r)
                tip_pt = o + r * u
                arrow = pv.Arrow(
                    start=tip_pt - 0.5 * arrow_scale * sign * v,
                    direction=sign * v,
                    scale=arrow_scale,
                )
                plot.add_mesh(arrow, color="#d95f02", show_scalar_bar=False)
        elif src.kind in ("uniform_magnetic_field", "uniform") and src.direction is not None:
            direction = np.asarray(src.direction, dtype=float)
            start_pt, unit_dir, cue_scale = _uniform_cue_geometry(lower, upper, direction, uniform_idx)
            color = "#008080" if src.domain == "magnetic" else "#c99700"
            arrow = pv.Arrow(start=start_pt, direction=unit_dir, scale=cue_scale)
            plot.add_mesh(
                arrow,
                color=color,
                show_scalar_bar=False,
                name=f"lorentz_uniform_cue_{src.domain}_{src.id}",
            )
            uniform_idx += 1
        elif src.domain == "electric" and src.kind == "point" and src.origin_m is not None:
            plot.add_points(
                np.array([src.origin_m]),
                point_size=14,
                color="dimgray",
                render_points_as_spheres=True,
                show_scalar_bar=False,
            )
        elif src.domain == "electric" and src.kind == "solid_sphere" and src.origin_m is not None and src.radius_m:
            plot.add_mesh(
                pv.Sphere(radius=src.radius_m, center=src.origin_m),
                opacity=0.18,
                color="lightgray",
                show_scalar_bar=False,
            )
        elif src.domain == "electric" and src.kind == "line" and src.origin_m is not None and src.direction is not None:
            c_pt, axis = np.asarray(src.origin_m), np.asarray(src.direction)
            plot.add_mesh(
                pv.Line(c_pt - 0.7 * span * axis, c_pt + 0.7 * span * axis),
                line_width=3,
                color="dimgray",
                show_scalar_bar=False,
            )

    markers = []
    for idx, tr in enumerate(presentation.trajectories):
        plot.add_mesh(
            pv.lines_from_points(tr.positions_m),
            line_width=3,
            color=tr.color,
            show_scalar_bar=False,
            name=f"lorentz_trajectory_{idx}",
        )
        sphere = pv.Sphere(radius=1.0, center=(0.0, 0.0, 0.0), theta_resolution=24, phi_resolution=24)
        actor = plot.add_mesh(
            sphere,
            color=tr.color,
            lighting=False,
            style="surface",
            show_scalar_bar=False,
            pickable=False,
            name=f"lorentz_particle_{idx}",
        )
        actor.scale = (tr.marker_radius_m,) * 3
        actor.position = tuple(float(c) for c in tr.positions_m[0])
        actor.use_bounds = False
        markers.append(actor)

    plot.show_bounds(
        bounds=presentation.bounds_m,
        xtitle="x [m]",
        ytitle="y [m]",
        ztitle="z [m]",
        location="outer",
        fmt="%.2g",
        font_size=10,
        n_xlabels=3,
        n_ylabels=3,
        n_zlabels=3,
        use_2d=False,
        use_3d_text=False,
    )
    plot.add_axes()
    plot.view_isometric()
    plot.camera_position = (tuple(center + 1.55 * span), tuple(center), (0.0, 0.0, 1.0))
    plot.camera.zoom(1.05)

    # Dedicated right-hand info and playback-control pane (no overlap with 3D scene).
    plot.subplot(0, 1)
    plot.set_background("#eef4f8", all_renderers=False)

    initial_frame = presentation.frame(0)
    hud = plot.add_text(
        _format_hud(presentation, initial_frame, "Paused"),
        position=(0.04, 0.28),
        viewport=True,
        name="lorentz_hud",
        font_size=9,
        color="#1a2634",
    )

    def display(state: PlaybackState):
        frame = presentation.frame(state.index)
        for marker, position in zip(markers, frame.positions_m):
            marker.position = position
        status_text = "Playing" if state.playing else ("Finished" if state.progress >= 1.0 else "Paused")
        hud.input = _format_hud(presentation, frame, status_text)

    controller = PlaybackController(plot, replay, display)
    plot._emfeeld_playback = controller
    plot._emfeeld_presentation = presentation
    plot._emfeeld_markers = markers
    controller.slider = plot.add_slider_widget(
        controller.seek,
        (0.0, presentation.duration_s),
        value=0.0,
        title="Sample time [s]",
        pointa=(0.10, 0.14),
        pointb=(0.90, 0.14),
        style="modern",
        slider_width=0.018,
        tube_width=0.005,
        title_height=0.022,
        fmt="%.3g",
    )
    controller.slider.AddObserver("StartInteractionEvent", controller.pause)
    plot.subplot(0, 0)
    return plot


def _protect_screenshot(input_paths: list[Path], screenshot_path: Path | None) -> Path | None:
    if screenshot_path is None:
        return None
    effective = screenshot_path if screenshot_path.suffix else screenshot_path.with_suffix(".png")
    for candidate in (screenshot_path, effective):
        for inp in input_paths:
            if candidate.resolve() == inp.resolve() or (candidate.exists() and inp.samefile(candidate)):
                raise ValueError("screenshot must not overwrite an input file")
        protect_saved_evidence(candidate)
        if candidate.exists() or candidate.is_symlink():
            raise FileExistsError("lorentz-view screenshot requires a fresh output file")
    return effective


def _save_screenshot(plot, output: Path):
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=output.parent, prefix=".emfeeld-", suffix=output.suffix, delete=False
        ) as handle:
            temporary = Path(handle.name)
        plot.show(screenshot=str(temporary))
        if temporary.stat().st_size == 0:
            raise OSError("renderer did not produce a screenshot")
        os.replace(temporary, output)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def load_presentation_for_cli(input_path: Path, *, model_path: Path | None = None) -> LorentzPresentation:
    """Load either a saved lorentz_motion report (no solving) or a model JSON (evaluates once)."""
    raw = input_path.read_bytes()
    doc = parse_strict_json(raw)
    if "report_version" in doc:
        if "model_version" in doc:
            raise ValueError("ambiguous JSON containing both report_version and model_version")
        model_raw = model_path.read_bytes() if model_path is not None else None
        return prepare_from_report(
            doc,
            source_model_raw=model_raw,
            source_mode="recorded (no re-solve)",
            title=f"Lorentz Motion (recorded) — {input_path.name}",
        )
    if "model_version" in doc:
        if model_path is not None:
            raise ValueError("--model is only valid when viewing a saved report JSON")
        from .lorentz_dynamics import evaluate

        report = evaluate(raw)
        return prepare_from_report(
            report,
            source_model=doc,
            source_mode="live evaluated (not sealed)",
            title=f"Lorentz Motion — {input_path.name}",
        )
    raise ValueError("input must be a lorentz_motion report_version 1 or model_version 1 JSON")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Saved lorentz_motion report JSON or lorentz_motion model JSON")
    parser.add_argument("--model", type=Path, help="Optional matching source model JSON when viewing a saved report")
    parser.add_argument("--screenshot", type=Path, help="Offscreen PNG output path (must be a fresh file)")
    parser.add_argument("--replay-seconds", type=float, default=10.0, help="Wall-clock duration for full replay")
    args = parser.parse_args(argv)
    try:
        inputs = [args.input] + ([args.model] if args.model is not None else [])
        screenshot = _protect_screenshot(inputs, args.screenshot)
        presentation = load_presentation_for_cli(args.input, model_path=args.model)
        plot = render_lorentz_pyvista(
            presentation,
            off_screen=screenshot is not None,
            replay_seconds=args.replay_seconds,
        )
        try:
            if screenshot is not None:
                _save_screenshot(plot, screenshot)
            else:
                plot.show()
        finally:
            plot.close()
    except (ValueError, RuntimeError, OSError, TypeError) as exc:
        print(f"emfeeld.lorentz_view: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

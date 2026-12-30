"""Headless scene execution and optional desktop preview."""
import argparse
import json
import os
import tempfile
from pathlib import Path
import platform
import sys
import numpy as np
import scipy
from ._io import windows_long_path
from .output_safety import protect_saved_evidence
from .fields import G, epsilon_0
from .scene import scene_from_json


def run_scene(scene):
    trajectories = scene.trajectories()
    summary = {"title": scene.title, "kind": scene.model.kind,
               "source_count": len(scene.model.sources), "trajectory_count": len(trajectories),
               "assumptions": "static prescribed sources; nonrelativistic test particles; no collisions/backreaction",
               "solver": "SciPy DOP853; rtol=1e-10; position atol=1e-9 m; velocity atol=1e-9 m/s; max_step=duration/200",
               "versions": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__},
               "constants_SI": {"G": G, "epsilon_0": epsilon_0}, "trajectories": []}
    for trajectory in trajectories:
        summary["trajectories"].append({
            "samples": len(trajectory.time_s), "evaluations": trajectory.evaluations,
            "final_position_m": trajectory.position_m[-1].tolist(),
            "final_velocity_m_s": trajectory.velocity_m_s[-1].tolist(),
            "max_energy_drift_J": trajectory.max_energy_drift_J,
            "normalized_energy_drift": trajectory.normalized_energy_drift,
            "energy_balance": trajectory.energy_balance})
    return trajectories, summary


def _protect_input(scene_path, output_path):
    """Reject aliases, existing directories, and protected evidence before any solve or render."""
    if output_path is None:
        return
    out_fs = windows_long_path(output_path)
    scene_fs = windows_long_path(scene_path)
    if out_fs.is_dir():
        raise ValueError("output path must be a file, not an existing directory")
    norm_out = windows_long_path(out_fs, threshold=0).resolve()
    norm_scene = windows_long_path(scene_fs, threshold=0).resolve()
    if (
        norm_out == norm_scene
        or (scene_fs.is_dir() and norm_out.is_relative_to(norm_scene))
        or (out_fs.exists() and scene_fs.exists() and scene_fs.samefile(out_fs))
    ):
        raise ValueError("output must not overwrite the input scene")
    protect_saved_evidence(out_fs)


def _save_npz(output, arrays):
    """Replace the destination only after a complete successful serialization."""
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="wb", dir=output.parent,
                prefix=".emfeeld-", suffix=".npz", delete=False) as handle:
            temporary = Path(handle.name)
            np.savez_compressed(handle, **arrays)
        os.replace(temporary, output)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)



def _save_screenshot(plot, output):
    """Stage a render in the destination directory; retain old output on failure."""
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=output.parent, prefix=".emfeeld-",
                                         suffix=output.suffix, delete=False) as handle:
            temporary = Path(handle.name)
        plot.show(screenshot=str(temporary))
        if temporary.stat().st_size == 0:
            raise OSError("renderer did not produce a screenshot")
        os.replace(temporary, output)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _save_screenshot_bytes(output: Path, raw: bytes) -> None:
    """Atomically write staged screenshot bytes to output."""
    if not raw:
        raise OSError("renderer did not produce a screenshot")
    dest = windows_long_path(output)
    dest.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="wb", dir=dest.parent,
                prefix=".emfeeld-", suffix=dest.suffix, delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(raw)
        os.replace(temporary, dest)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _view_target(target: Path, *, screenshot: Path | None, sample_index: int | None) -> None:
    """Unified viewer dispatch across scenes, observation packets, Lorentz files, and sealed dirs.

    Recorded runs and saved Lorentz reports are strictly read-only playback (never re-solved).
    """
    target_fs = windows_long_path(target)
    if target_fs.is_dir():
        if screenshot is not None and screenshot.suffix.lower() != ".png":
            raise ValueError("sealed recorded view screenshots require a .png file path")
        if (target_fs / "explore_report.json").is_file():
            from .explore import inspect_explore

            rep = inspect_explore(target_fs)
            if rep.get("category") != "named_model" or not rep.get("baseline", {}).get("render_ready", False):
                raise ValueError(
                    "sealed explore baseline has no complete recorded 3D scene; "
                    "static/conductor values remain available and no extra motion was simulated"
                )
            run_dir = target_fs / "baseline"
        elif (target_fs / "run.json").is_file() and (target_fs / "integrity.json").is_file():
            run_dir = target_fs
        else:
            raise ValueError("directory must be a sealed emfeeld run or explore directory")

        from .model_runs import present_run

        idx = 0 if sample_index is None else sample_index
        if screenshot is None:
            present_run(run_dir, sample_index=idx)
            return
        with tempfile.TemporaryDirectory(prefix=".emfeeld-view-") as tmp:
            stage = Path(tmp) / "shot"
            present_run(run_dir, sample_index=idx, screenshot_directory=stage)
            _save_screenshot_bytes(screenshot, (stage / "frame.png").read_bytes())
        return

    if sample_index is not None:
        raise ValueError("--sample-index is only supported when viewing a sealed recorded run directory")

    raw = target_fs.read_bytes()
    from .model_revisions import decode

    doc = decode(raw)
    if isinstance(doc, dict) and "observation_schema_version" in doc:
        from .observations import packet_from_dict

        scene, _ = packet_from_dict(doc)
        from .viewer import make_plotter

        plot = make_plotter(scene, off_screen=bool(screenshot))
        try:
            if screenshot:
                _save_screenshot(plot, screenshot)
            else:
                plot.show()
        finally:
            plot.close()
        return

    if isinstance(doc, dict) and doc.get("kind") == "lorentz_motion":
        from .lorentz_view import load_presentation_for_cli, render_lorentz_pyvista

        presentation = load_presentation_for_cli(target_fs)
        plot = render_lorentz_pyvista(presentation, off_screen=bool(screenshot))
        try:
            if screenshot:
                _save_screenshot(plot, screenshot)
            else:
                plot.show()
        finally:
            plot.close()
        return

    scene = scene_from_json(raw.decode("utf-8"))
    from .viewer import make_plotter

    plot = make_plotter(scene, off_screen=bool(screenshot))
    try:
        if screenshot:
            _save_screenshot(plot, screenshot)
        else:
            plot.show()
    finally:
        plot.close()


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "model":
        from .model_cli import main as model_main
        return model_main(argv[1:])
    if argv and argv[0] == "explore":
        from .explore import main as explore_main
        return explore_main(argv[1:])
    parser = argparse.ArgumentParser(description=__doc__,
        epilog="Named models: python -m emfeeld model --help | Declarative explore: python -m emfeeld explore --help")
    parser.add_argument("command", choices=("validate", "run", "view", "capabilities", "magnetic-field", "lorentz-motion", "grounded-plane", "conducting-sphere", "conducting-cavity"))
    parser.add_argument("scene", type=Path, nargs="?")
    parser.add_argument("--output", type=Path, help="NPZ for run, JSON for capabilities, magnetic-field, lorentz-motion, grounded-plane, conducting-sphere or conducting-cavity")
    parser.add_argument("--screenshot", type=Path, help="view only: offscreen PNG instead of desktop window")
    parser.add_argument("--sample-index", type=int, default=None, help="view only (sealed recorded runs): zero-based saved sample index")
    args = parser.parse_args(argv)
    if args.command == "capabilities":
        if args.scene is not None or args.screenshot is not None or args.sample_index is not None:
            parser.error("capabilities takes no scene, screenshot, or sample-index")
        from .capabilities import main as capabilities_main
        return capabilities_main(["--output", str(args.output)] if args.output is not None else [])
    if args.scene is None:
        parser.error("a scene, packet, model file, or sealed run/explore directory is required")
    if args.output and args.command not in ("run", "magnetic-field", "lorentz-motion", "grounded-plane", "conducting-sphere", "conducting-cavity"):
        parser.error("--output requires run, magnetic-field, lorentz-motion, grounded-plane, conducting-sphere, conducting-cavity or capabilities")
    if args.screenshot and args.command != "view":
        parser.error("--screenshot is only valid with view")
    if args.sample_index is not None and args.command != "view":
        parser.error("--sample-index is only valid with view")
    if args.sample_index is not None and args.sample_index < 0:
        parser.error("--sample-index must be nonnegative")
    try:
        # PyVista appends .png when the requested screenshot has no extension.
        # Protect the effective destination as well as the spelling the user supplied.
        _protect_input(args.scene, args.screenshot)
        if args.screenshot is not None and not args.screenshot.suffix:
            args.screenshot = args.screenshot.with_suffix(".png")
        _protect_input(args.scene, args.output)
        _protect_input(args.scene, args.screenshot)
        if args.command in ("magnetic-field", "lorentz-motion", "grounded-plane", "conducting-sphere", "conducting-cavity"):
            if args.command == "magnetic-field":
                from .magnetic_probes import evaluate
                label = "magnetic report"
            elif args.command == "lorentz-motion":
                from .lorentz_dynamics import evaluate
                label = "lorentz-motion report"
            elif args.command == "grounded-plane":
                from .grounded_plane import evaluate
                label = "grounded-plane report"
            elif args.command == "conducting-sphere":
                from .conducting_sphere import evaluate
                label = "conducting-sphere report"
            else:
                from .conducting_cavity import evaluate
                label = "conducting-cavity report"
            if args.output and (args.output.exists() or args.output.is_symlink()):
                raise FileExistsError(f"{label} requires a fresh output file")
            report = evaluate(args.scene.read_bytes())
            text = json.dumps(report, indent=2, allow_nan=False) + "\n"
            if args.output:
                args.output.parent.mkdir(parents=True, exist_ok=True)
                with args.output.open("x", encoding="utf-8") as out:
                    try:
                        out.write(text)
                        out.flush()
                    except OSError:
                        out.close()
                        args.output.unlink()
                        raise
            print(text, end="")
            return 0 if report["status"] == "ok" else 1
        if args.command == "view":
            _view_target(args.scene, screenshot=args.screenshot, sample_index=args.sample_index)
            return 0
        scene_document = args.scene.read_text(encoding="utf-8")
        scene = scene_from_json(scene_document)
        if args.command == "validate":
            print(json.dumps({"valid_schema": True, "title": scene.title,
                              "trajectory_supported": scene.model.trajectory_safe or not scene.particles}))
        else:
            trajectories, summary = run_scene(scene)
            summary_text = json.dumps(summary, indent=2, allow_nan=False)
            if args.output:
                arrays = {"summary_json": summary_text,
                          "scene_json": scene_document}
                for i, trajectory in enumerate(trajectories):
                    for key in ("time_s", "position_m", "velocity_m_s", "kinetic_J", "potential_J"):
                        arrays[f"particle_{i}_{key}"] = getattr(trajectory, key)
                _save_npz(args.output, arrays)
            print(summary_text)
    except (ValueError, RuntimeError, OSError, TypeError) as exc:
        print(f"emfeeld: {exc}", file=sys.stderr)
        return 2
    return 0

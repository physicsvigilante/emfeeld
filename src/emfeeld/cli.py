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
    """Reject aliases as well as equal names before any solve or rendering."""
    if output_path is not None and (
        output_path.resolve() == scene_path.resolve()
        or (output_path.exists() and scene_path.samefile(output_path))
    ):
        raise ValueError("output must not overwrite the input scene")
    if output_path is not None:
        protect_saved_evidence(output_path)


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
    args = parser.parse_args(argv)
    if args.command == "capabilities":
        if args.scene is not None or args.screenshot is not None:
            parser.error("capabilities takes no scene or screenshot")
        from .capabilities import main as capabilities_main
        return capabilities_main(["--output", str(args.output)] if args.output is not None else [])
    if args.scene is None:
        parser.error("a scene or model file is required")
    if args.output and args.command not in ("run", "magnetic-field", "lorentz-motion", "grounded-plane", "conducting-sphere", "conducting-cavity"):
        parser.error("--output requires run, magnetic-field, lorentz-motion, grounded-plane, conducting-sphere, conducting-cavity or capabilities")
    if args.screenshot and args.command != "view":
        parser.error("--screenshot is only valid with view")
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
        scene_document = args.scene.read_text(encoding="utf-8")
        scene = scene_from_json(scene_document)
        if args.command == "validate":
            print(json.dumps({"valid_schema": True, "title": scene.title,
                              "trajectory_supported": scene.model.trajectory_safe or not scene.particles}))
        elif args.command == "run":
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
        else:
            from .viewer import make_plotter
            plot = make_plotter(scene, off_screen=bool(args.screenshot))
            try:
                if args.screenshot:
                    _save_screenshot(plot, args.screenshot)
                else:
                    plot.show()
            finally:
                plot.close()
    except (ValueError, RuntimeError, OSError, TypeError) as exc:
        print(f"emfeeld: {exc}", file=sys.stderr)
        return 2
    return 0

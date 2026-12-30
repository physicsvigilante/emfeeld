"""Recorded-run PyVista presentation helper for named model runs.

Internal submodule of `emfeeld.model_runs`. Imports PyVista viewers lazily only
when `present_recorded_run` is actually called; never re-solves physics.
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np

from . import study
from ._model_lowering import _presentation
from .model_revisions import RevisionError, decode, encode, put, sha256
from .output_safety import protect_saved_evidence


def present_recorded_run(
    output,
    *,
    inspect_run_fn,
    presentation_path=None,
    sample_index: int = 0,
    screenshot_directory=None,
) -> None:
    """A separate presentation of one sealed run; snapshots never change source state."""
    run, revision, summary, report = inspect_run_fn(output)
    if not summary.get('render_ready'):
        raise RevisionError(
            'preview_unavailable',
            'this run has no complete checked trajectories; static measurements remain available',
        )
    presentation = (
        decode(Path(presentation_path).read_bytes())
        if presentation_path
        else decode((Path(output) / 'presentation.json').read_bytes())
    )
    _presentation(presentation, revision)
    if revision['kind'] == 'lorentz_motion':
        from .lorentz_presentation import prepare_from_report
        from .lorentz_view import render_lorentz_pyvista

        pres_data = prepare_from_report(
            report,
            source_model_raw=(Path(output) / 'native/packet.json').read_bytes(),
            source_mode=f'Model {revision["model_id"]} / {revision["revision_id"]} / {run["run_id"]} (recorded; no re-solve)',
            title=f'Model: {revision["model_id"]} | Revision: {revision["revision_id"]} | Run: {run["run_id"]}',
        )
        # Honor accepted framing bounds and explicit entity_order overrides without re-solving.
        traj_order = pres_data.trajectories
        src_order = pres_data.sources
        if 'entity_order' in presentation:
            rank = {key: i for i, key in enumerate(presentation['entity_order'])}
            traj_order = tuple(sorted(traj_order, key=lambda t: rank.get(t.id, len(rank))))
            src_order = tuple(sorted(src_order, key=lambda s: rank.get(s.id, len(rank))))
        pres_data = replace(
            pres_data,
            bounds_m=tuple(float(x) for x in presentation['bounds_m']),
            trajectories=traj_order,
            sources=src_order,
        )
        if type(sample_index) is not int or not 0 <= sample_index < pres_data.samples:
            raise ValueError('sample index must select a recorded state')
        dest = Path(screenshot_directory) if screenshot_directory is not None else None
        if dest is not None:
            if dest.resolve().is_relative_to(Path(output).resolve()):
                raise ValueError('presentation output must be outside the sealed run')
            protect_saved_evidence(dest)
            dest.mkdir(parents=True, exist_ok=False)
        plot = render_lorentz_pyvista(
            pres_data,
            off_screen=dest is not None,
            replay_seconds=presentation.get('replay_seconds', 12.),
        )
        try:
            if 'camera' in presentation:
                plot.subplot(0, 0)
                plot.camera_position = presentation['camera']
            if dest is None:
                plot.show()
            else:
                plot.show(auto_close=False)
                time_val = float(pres_data.time_s[sample_index])
                plot._emfeeld_playback.seek(time_val)
                plot.screenshot(str(dest / 'frame.png'))
                put(dest / 'presentation.json', encode({
                    'run_id': run['run_id'], 'reference': run['reference'],
                    'run_integrity_sha256': sha256((Path(output) / 'integrity.json').read_bytes()),
                    'settings': presentation, 'sample_index': sample_index, 'time_s': time_val,
                    'frame_sha256': sha256((dest / 'frame.png').read_bytes()),
                    'meaning': 'Recorded sample; no reintegration or interpolation; not teacher acceptance.',
                }))
        finally:
            plot.close()
        return

    from .viewer import make_plotter

    scene, trajectories = study.load_recorded(Path(output) / 'native')
    if summary.get('mode') == 'static' and sample_index != 0:
        raise ValueError('a static field presentation has no physical sample evolution')
    if type(sample_index) is not int or not 0 <= sample_index < scene.samples:
        raise ValueError('sample index must select a recorded state')
    scene = replace(scene, bounds_m=tuple(presentation['bounds_m']))
    dest = Path(screenshot_directory) if screenshot_directory is not None else None
    if dest is not None:
        if dest.resolve().is_relative_to(Path(output).resolve()):
            raise ValueError('presentation output must be outside the sealed run')
        protect_saved_evidence(dest)
        dest.mkdir(parents=True, exist_ok=False)
    # Display-only title: the complete original scene remains in the sealed run.
    # Set the text before axes are created; actor replacement can reset their bounds.
    label = (
        f'Model: {revision["model_id"]}\nRevision: {revision["revision_id"]}'
        f'\nRun: {run["run_id"]} | '
        + ('static field; no dynamics' if summary.get('mode') == 'static' else 'captured trajectory')
    )
    plot = make_plotter(
        replace(scene, title=label),
        recorded=trajectories,
        off_screen=dest is not None,
        replay_seconds=presentation.get('replay_seconds', 12.),
    )
    try:
        title_actor = plot.actors['title']
        title_actor.SetMaximumFontSize(16)
        title_actor.SetMinimumFontSize(16)
        if 'camera' in presentation:
            plot.camera_position = presentation['camera']
        if dest is None:
            plot.show()
        else:
            plot.show(auto_close=False)
            time = float(np.linspace(0, scene.duration_s, scene.samples)[sample_index])
            if trajectories:
                plot._emfeeld_playback.seek(time)
            plot.screenshot(str(dest / 'frame.png'))
            put(dest / 'presentation.json', encode({
                'run_id': run['run_id'], 'reference': run['reference'],
                'run_integrity_sha256': sha256((Path(output) / 'integrity.json').read_bytes()),
                'settings': presentation, 'sample_index': sample_index,
                'time_s': time if trajectories else None,
                'frame_sha256': sha256((dest / 'frame.png').read_bytes()),
                'meaning': 'Recorded sample; no reintegration or interpolation; not teacher acceptance.',
            }))
    finally:
        plot.close()

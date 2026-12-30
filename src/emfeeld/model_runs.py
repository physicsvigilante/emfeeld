"""Named investigations of immutable model revisions; legacy physics stays authoritative.

python -m emfeeld.model_runs --help
Runtime dependency: Teaching Study V1 capture/presentation adapter, not a new solver.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import zipfile

import numpy as np

from . import study
from ._io import file_inventory as _inventory
from ._model_lowering import (
    LORENTZ_QUANTITIES,
    _alloc_probe_id,
    _expected_observation_unit,
    _extract_lorentz_observations,
    _extract_static_em_observations,
    _is_finite_vec3,
    _lower_static_em,
    _magnetic_observation_rows,
    _potential_gauge_signature,
    _presentation,
    lower,
)
from ._model_present import present_recorded_run
from ._model_verify import (
    _evaluate_lorentz_energy_checks,
    _exact_json_equal,
    _validate_single_recorded_trajectory,
    _verify_captured_trajectory_sample,
    _verify_electric_field_report,
    _verify_magnetic_probes_report,
)
from .model_revisions import (
    ModelStore,
    RevisionError,
    decode,
    encode,
    identifier,
    identity,
    put,
    sha256,
)
from .observations import packet_from_dict, run_packet
from .output_safety import protect_saved_evidence


def execute(store_path, reference_path, investigation_path, analysis_path, presentation_path,
            output, *, run_id):
    """Each attempt is a new directory, including rejected analyses and failures."""
    identifier(run_id)
    protect_saved_evidence(output, new_directory=True)
    store = ModelStore(store_path)
    raw = {'reference.json': Path(reference_path).read_bytes(),
           'investigation.json': Path(investigation_path).read_bytes(),
           'analysis.json': Path(analysis_path).read_bytes(),
           'presentation.json': Path(presentation_path).read_bytes()}
    reference, inv, analysis, presentation = [decode(raw[n]) for n in raw]
    revision, revision_raw = store.read(reference)
    raw['revision.json'] = revision_raw
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    for name, b in raw.items():
        put(output / name, b)
    run = {'run_id': run_id, 'reference': reference, 'root_reference': store.info['root'],
           'input_sha256': {name: sha256(b) for name, b in raw.items()},
           'implementation_sha256': {p.name: sha256(p.read_bytes()) for p in sorted(Path(__file__).parent.glob('*.py'))},
           'status': 'pending', 'qualification': 'not independent review; interpretation requires human assessment'}
    put(output / 'run.json', encode(run))
    summary = {'status': 'pending', 'execution_complete': False, 'request_statuses': {},
               'evaluation': {'interpretation_fidelity': 'author recorded; not automatically certified',
                              'physical_correctness': 'see native diagnostics and applicable reference checks',
                              'simulation_coverage': 'explicit per-analysis and per-request outcomes',
                              'educational_usefulness': 'awaiting teacher task feedback',
                              'textbook_answer_completeness': 'optional; not graded'}}
    try:
        packet, mapping = lower(revision, inv, analysis, presentation)
    except (RevisionError, ValueError) as exc:
        summary.update(status='rejected', code=getattr(exc, 'code', 'invalid_analysis'), reason=str(exc))
    else:
        # Unexpected execution exceptions propagate: the pending attempt is retained
        # without a completion/integrity marker, never relabelled unsupported physics.
        put(output / 'mapping.json', encode(mapping))
        native_dir = output / 'native'
        native_dir.mkdir()
        if revision['kind'] in ('static_magnetic_field', 'static_electromagnetic_field'):
            from .magnetic_probes import evaluate as evaluate_magnetic
            if 'native_packets' not in mapping:
                packet_bytes = encode(packet)
                put(native_dir / 'packet.json', packet_bytes)
                report = evaluate_magnetic(packet_bytes)
                put(native_dir / 'result.json', encode(report))
                result = {
                    'request_statuses': {p['probe_id']: p['status'] for p in report['probes']},
                    'unfulfilled_requests': {p['probe_id']: p['status'] for p in report['probes'] if p['status'] != 'ok'},
                    'render_ready': False,
                    'numerical_checks_passed': report['status'] == 'ok',
                    'verification_scope': 'native static_magnetic_field evaluation; no independent per-run reference implied',
                }
                complete = not result['unfulfilled_requests'] and result['numerical_checks_passed']
            else:
                packets_by_file = (
                    packet['packets']
                    if len(mapping['native_packets']) > 1
                    else {mapping['native_packets'][0]['packet_file']: packet}
                )
                reports_by_slot = {}
                packet_hashes = {}
                for entry in mapping['native_packets']:
                    pfile, rfile, slot = entry['packet_file'], entry['result_file'], entry['slot']
                    pkt = packets_by_file[pfile]
                    pkt_bytes = encode(pkt)
                    put(native_dir / pfile, pkt_bytes)
                    packet_hashes[pfile] = sha256(pkt_bytes)
                    if entry['evaluator'] == 'magnetic_probes':
                        rep = evaluate_magnetic(pkt_bytes)
                    else:
                        rep = run_packet(pkt)
                    put(native_dir / rfile, encode(rep))
                    reports_by_slot[slot] = rep
                obs_rows = _extract_static_em_observations(mapping, reports_by_slot)
                put(native_dir / 'observations.json', encode({'packet_sha256': packet_hashes, 'results': obs_rows}))
                unfulfilled = {r['id']: r['status'] for r in obs_rows if r['status'] != 'ok'}
                checks_ok = all(rep['status'] == 'ok' for rep in reports_by_slot.values())
                result = {
                    'request_statuses': {r['id']: r['status'] for r in obs_rows},
                    'unfulfilled_requests': unfulfilled,
                    'render_ready': False,
                    'numerical_checks_passed': checks_ok,
                    'verification_scope': f'native {revision["kind"]} evaluation; no independent per-run reference implied',
                }
                complete = not unfulfilled and checks_ok
        elif revision['kind'] == 'lorentz_motion':
            from .lorentz_dynamics import evaluate as evaluate_lorentz
            packet_bytes = encode(packet)
            put(native_dir / 'packet.json', packet_bytes)
            report = evaluate_lorentz(packet_bytes)
            put(native_dir / 'result.json', encode(report))
            obs_rows = _extract_lorentz_observations(report, inv)
            put(native_dir / 'observations.json', encode({'input_sha256': report['input_sha256'], 'results': obs_rows}))
            energy_checks, drift_ok = _evaluate_lorentz_energy_checks(
                packet, report, float(analysis['checks']['max_normalized_energy_drift'])
            )
            unfulfilled = {r['id']: r['status'] for r in obs_rows if r['status'] != 'ok'}
            checks_ok = (report['status'] == 'ok') and drift_ok
            complete = not unfulfilled and checks_ok
            result = {
                'request_statuses': {r['id']: r['status'] for r in obs_rows},
                'unfulfilled_requests': unfulfilled,
                'render_ready': complete,
                'numerical_checks_passed': checks_ok,
                'energy_drift_within_tolerance': drift_ok,
                'energy_checks': energy_checks,
                'verification_scope': 'native DOP853 Lorentz trajectory integration and shared energy-balance check; no independent per-run reference implied',
            }
        else:
            if analysis['mode'] == 'trajectory' or not packet['scene']['particles']:
                # Empty-particle static scenes can retain an empty capture without
                # integrating. A fields-only query must not propagate unrequested bodies.
                result, report = study._capture(native_dir, packet, analysis.get('checks', {}))
            else:
                report = run_packet(packet)  # no full-scene capture and no integration
                put(native_dir / 'packet.json', encode(packet))
                put(native_dir / 'result.json', encode(report))
                result = {'request_statuses': {r['id']: r['status'] for r in report['results']},
                          'render_ready': False, 'numerical_checks_passed': True,
                          'verification_scope': 'native analytic evaluation; no independent per-run reference implied'}
            result['unfulfilled_requests'] = {
                r['id']: r['status'] if r['status'] != 'ok' else 'reference_mismatch'
                for r in report['results'] if r['status'] != 'ok' or r.get('check', {}).get('passed') is False}
            complete = not result['unfulfilled_requests'] and result['numerical_checks_passed']
        summary.update(result, status='complete' if complete else 'partial', execution_complete=complete,
                       mode=analysis['mode'], plan=mapping['plan'])
    put(output / 'summary.json', encode(summary))
    put(output / 'integrity.json', encode({'files': _inventory(output)}))
    lines = [f'# Model {revision["model_id"]}: revision {revision["revision_id"]}',
             f'Run: {run_id}', f'Parent: {revision["parent"]}',
             f'Scenario intent: {revision["interpretation"]["scenario_intent"]}',
             f'Investigation: {inv.get("id")}; analysis: {analysis.get("id")}',
             f'Status: {summary["status"]}', '',
             'This is a separate prescribed scenario, not a physical transition from its parent.',
             'Canonical records and exact identities are in this directory. REPORT is a presentation only.',
             '', '## Outcomes', json.dumps(summary, indent=2), '',
             '## Physical change', json.dumps(revision['operation'], indent=2),
             '', '## Interpretation', json.dumps(revision['interpretation'], indent=2)]
    # The readable report is an independent presentation, outside sealed evidence.
    report_path = output.parent / (output.name + '.REPORT.md')
    # Avoid accidental overwrite when a different output name shares an existing report.
    if not report_path.exists():
        put(report_path, ('\n'.join(lines) + '\n').encode())
    return summary


def inspect_run(output, *, expected_reference=None):
    """Verify saved bindings and re-lower data only; never integrates or uses latest."""
    output = Path(output)
    recorded = decode((output / 'integrity.json').read_bytes())
    if recorded.get('files') != _inventory(output):
        raise RevisionError('run_integrity', 'run file inventory or exact bytes changed')
    run = decode((output / 'run.json').read_bytes())
    for name, digest in run['input_sha256'].items():
        if sha256((output / name).read_bytes()) != digest:
            raise RevisionError('run_integrity', 'captured input changed')
    raw = (output / 'revision.json').read_bytes()
    revision = decode(raw)
    if identity(revision, raw) != run['reference']:
        raise RevisionError('wrong_revision', 'run is not bound to the recorded model revision')
    if expected_reference is not None and run['reference'] != expected_reference:
        raise RevisionError('wrong_revision', 'requested revision differs from the recorded run')
    if decode((output / 'reference.json').read_bytes()) != run['reference']:
        raise RevisionError('wrong_revision', 'run reference and captured reference disagree')
    summary = decode((output / 'summary.json').read_bytes())
    if summary['status'] == 'rejected':
        return run, revision, summary, None
    inv = decode((output / 'investigation.json').read_bytes())
    analysis = decode((output / 'analysis.json').read_bytes())
    packet, mapping = lower(revision, inv,
                            analysis, decode((output / 'presentation.json').read_bytes()))
    if not _exact_json_equal(mapping, decode((output / 'mapping.json').read_bytes())):
        raise RevisionError('wrong_revision', 'native input or physical ID mapping belongs to another revision')
    if revision['kind'] in ('static_magnetic_field', 'static_electromagnetic_field') and 'native_packets' in mapping:
        native_dir = output / 'native'
        expected_native_files = (
            {'observations.json'}
            | {e['packet_file'] for e in mapping['native_packets']}
            | {e['result_file'] for e in mapping['native_packets']}
        )
        actual_native_files = {p.relative_to(native_dir).as_posix() for p in native_dir.rglob('*') if p.is_file()}
        if actual_native_files != expected_native_files:
            raise RevisionError('wrong_revision', 'native directory contains unexpected or missing static magnetic/EM artifacts')
        packets_by_file = (
            packet['packets']
            if len(mapping['native_packets']) > 1
            else {mapping['native_packets'][0]['packet_file']: packet}
        )
        reports_by_slot = {}
        packet_hashes = {}
        for entry in mapping['native_packets']:
            pfile, rfile, slot = entry['packet_file'], entry['result_file'], entry['slot']
            pkt = packets_by_file[pfile]
            pkt_raw = (output / 'native' / pfile).read_bytes()
            if not _exact_json_equal(pkt, decode(pkt_raw)):
                raise RevisionError('wrong_revision', f'native packet {pfile} belongs to another revision')
            packet_hashes[pfile] = sha256(pkt_raw)
            rep = decode((output / 'native' / rfile).read_bytes())
            if entry['evaluator'] == 'magnetic_probes':
                _verify_magnetic_probes_report(pkt, pkt_raw, rep)
            else:
                _verify_electric_field_report(pkt, rep)
            reports_by_slot[slot] = rep
        obs_rows = _extract_static_em_observations(mapping, reports_by_slot)
        expected_obs = {'packet_sha256': packet_hashes, 'results': obs_rows}
        recorded_obs = decode((output / 'native/observations.json').read_bytes())
        if not _exact_json_equal(recorded_obs, expected_obs):
            raise RevisionError('wrong_revision', 'recorded static magnetic/EM observations disagree with native results')
        expected_statuses = {r['id']: r['status'] for r in obs_rows}
        expected_unfulfilled = {r['id']: r['status'] for r in obs_rows if r['status'] != 'ok'}
        expected_num_ok = all(rep['status'] == 'ok' for rep in reports_by_slot.values())
        expected_complete = expected_num_ok and not expected_unfulfilled
        if (summary.get('request_statuses') != expected_statuses
                or summary.get('unfulfilled_requests') != expected_unfulfilled
                or summary.get('numerical_checks_passed') is not expected_num_ok
                or summary.get('render_ready') is not False
                or summary.get('execution_complete') is not expected_complete
                or summary.get('status') != ('complete' if expected_complete else 'partial')):
            raise RevisionError('wrong_revision', 'summary acceptance flags disagree with native observations')
        return run, revision, summary, recorded_obs
    packet_raw = (output / 'native/packet.json').read_bytes()
    if not _exact_json_equal(packet, decode(packet_raw)):
        raise RevisionError('wrong_revision', 'native input or physical ID mapping belongs to another revision')
    report = decode((output / 'native/result.json').read_bytes())
    if revision['kind'] in ('static_magnetic_field', 'lorentz_motion'):
        if report.get('input_sha256') != sha256(packet_raw):
            raise RevisionError('wrong_revision', 'native results belong to another generated packet')
        if revision['kind'] == 'static_magnetic_field':
            native_dir = output / 'native'
            actual_native_files = {p.relative_to(native_dir).as_posix() for p in native_dir.rglob('*') if p.is_file()}
            if actual_native_files != {'packet.json', 'result.json'}:
                raise RevisionError('wrong_revision', 'native directory contains unexpected or missing V1 magnetic artifacts')
            _verify_magnetic_probes_report(packet, packet_raw, report)
            probes = report['probes']
            expected_statuses = {p['probe_id']: p['status'] for p in probes}
            expected_unfulfilled = {p['probe_id']: p['status'] for p in probes if p['status'] != 'ok'}
            expected_num_ok = report.get('status') == 'ok'
            expected_complete = expected_num_ok and not expected_unfulfilled
            if (summary.get('request_statuses') != expected_statuses
                    or summary.get('unfulfilled_requests') != expected_unfulfilled
                    or summary.get('numerical_checks_passed') is not expected_num_ok
                    or summary.get('render_ready') is not False
                    or summary.get('execution_complete') is not expected_complete
                    or summary.get('status') != ('complete' if expected_complete else 'partial')):
                raise RevisionError('wrong_revision', 'summary acceptance flags disagree with native probes')
        else:
            trajectories = report.get('trajectories')
            expected_particles = packet['particles']
            if not isinstance(trajectories, list) or len(trajectories) != len(expected_particles):
                raise RevisionError('wrong_revision', 'native lorentz trajectories disagree with generated packet')
            for tr, part in zip(trajectories, expected_particles):
                if (not isinstance(tr, dict)
                        or tr.get('id') != part['id']
                        or not _exact_json_equal(tr.get('mass_kg'), part['mass_kg'])
                        or not _exact_json_equal(tr.get('charge_C'), part['charge_C'])):
                    raise RevisionError('wrong_revision', 'native lorentz particle metadata disagrees with generated packet')
                if tr.get('status') == 'ok':
                    times = tr.get('time_s')
                    pos = tr.get('position_m')
                    vel = tr.get('velocity_m_s')
                    kin = tr.get('kinetic_J')
                    pot = tr.get('potential_J')
                    expected_times = np.linspace(0.0, float(packet['time']['duration_s']), int(packet['time']['samples']))
                    if (not isinstance(times, list) or len(times) != len(expected_times)
                            or any(type(t) not in (int, float) for t in times)):
                        raise RevisionError('wrong_revision', 'native lorentz time grid or initial state disagrees with generated packet')
                    times_arr = np.asarray(times, dtype=float)
                    if (not np.all(np.isfinite(times_arr))
                            or not np.all(np.diff(times_arr) > 0.0)
                            or not np.array_equal(times_arr, expected_times)
                            or not isinstance(pos, list) or len(pos) != len(expected_times)
                            or not _exact_json_equal(pos[0], [float(x) for x in part['position_m']])
                            or not isinstance(vel, list) or len(vel) != len(expected_times)
                            or not _exact_json_equal(vel[0], [float(x) for x in part['velocity_m_s']])
                            or not isinstance(kin, list) or len(kin) != len(expected_times)
                            or not isinstance(pot, list) or len(pot) != len(expected_times)):
                        raise RevisionError('wrong_revision', 'native lorentz time grid or initial state disagrees with generated packet')
            recorded_obs = decode((output / 'native/observations.json').read_bytes())
            expected_obs = {'input_sha256': report['input_sha256'], 'results': _extract_lorentz_observations(report, inv)}
            if not _exact_json_equal(recorded_obs, expected_obs):
                raise RevisionError('wrong_revision', 'recorded lorentz observations disagree with native results')
            expected_energy_checks, expected_drift_ok = _evaluate_lorentz_energy_checks(
                packet, report, float(analysis['checks']['max_normalized_energy_drift'])
            )
            expected_statuses = {r['id']: r['status'] for r in recorded_obs['results']}
            expected_unfulfilled = {r['id']: r['status'] for r in recorded_obs['results'] if r['status'] != 'ok'}
            expected_checks_ok = (report.get('status') == 'ok') and expected_drift_ok
            expected_complete = (not expected_unfulfilled) and expected_checks_ok
            if (summary.get('request_statuses') != expected_statuses
                    or summary.get('unfulfilled_requests') != expected_unfulfilled
                    or not _exact_json_equal(summary.get('energy_checks'), expected_energy_checks)
                    or summary.get('energy_drift_within_tolerance') is not expected_drift_ok
                    or summary.get('numerical_checks_passed') is not expected_checks_ok
                    or summary.get('execution_complete') is not expected_complete
                    or summary.get('render_ready') is not expected_complete
                    or summary.get('status') != ('complete' if expected_complete else 'partial')):
                raise RevisionError('wrong_revision', 'summary acceptance flags disagree with native lorentz energy/trajectory checks')
    else:
        if not _exact_json_equal(report.get('input'), packet):
            raise RevisionError('wrong_revision', 'native results belong to another generated packet')
        kind = packet['scene']['kind']
        if report.get('kind') != kind:
            raise RevisionError('wrong_revision', 'native result kind disagrees with generated packet')
        native = output / 'native'
        nested = native / 'integrity.json'
        captured = analysis['mode'] == 'trajectory' or not packet['scene']['particles']
        required_captured = {'packet.json', 'result.json', 'checks.json', 'trajectories.npz'}
        if nested.is_file():
            saved_nested = decode(nested.read_bytes())
            actual_nested = {p.name: sha256(p.read_bytes()) for p in native.iterdir()
                             if p.is_file() and p.name != 'integrity.json'}
            if (not isinstance(saved_nested, dict)
                    or not _exact_json_equal(saved_nested.get('files'), actual_nested)
                    or saved_nested.get('scene_sha256') != report.get('scene_sha256')):
                raise RevisionError('invalid_native_run', 'nested native inventory or scene SHA mismatch')
            if captured and set(actual_nested) != required_captured:
                raise RevisionError('invalid_native_run', 'captured native archive inventory is incomplete')
        elif captured:
            raise RevisionError('invalid_native_run', 'captured run lacks required native inventory')
        results = report.get('results')
        expected_obs = packet['observations']
        if not isinstance(results, list) or len(results) != len(expected_obs):
            raise RevisionError('wrong_revision', 'native result count disagrees with generated packet')
        for req, row in zip(expected_obs, results):
            if (not isinstance(row, dict) or row.get('id') != req['id']
                    or row.get('type') != req['type'] or row.get('kind') != kind):
                raise RevisionError('wrong_revision', 'native result identity or type disagrees with generated packet')
            if 'position_m' in req and not _exact_json_equal(row.get('position_m'), req['position_m']):
                raise RevisionError('wrong_revision', 'field result location disagrees with generated packet')
            if 'from_m' in req and (not _exact_json_equal(row.get('from_m'), req['from_m'])
                                    or not _exact_json_equal(row.get('to_m'), req['to_m'])):
                raise RevisionError('wrong_revision', 'field result location endpoints disagree with generated packet')
            if req['type'] == 'force':
                coupling_key = 'test_charge_C' if kind == 'electric' else 'test_mass_kg'
                if not _exact_json_equal(row.get(coupling_key), req[coupling_key]):
                    raise RevisionError('wrong_revision', f'native force {coupling_key} disagrees with generated packet')
            if req['type'] == 'trajectory_sample':
                if (not _exact_json_equal(row.get('particle_index'), req['particle_index'])
                        or row.get('quantity') != req['quantity']):
                    raise RevisionError('wrong_revision', 'native trajectory_sample metadata disagrees with generated packet')
                if ('sample_index' in req and row.get('status') == 'ok'
                        and not _exact_json_equal(row.get('sample_index'), req['sample_index'])):
                    raise RevisionError('wrong_revision', 'native trajectory_sample sample_index disagrees with generated packet')
            if req['type'] == 'trajectory_event':
                if not _exact_json_equal(row.get('particle_index'), req['particle_index']):
                    raise RevisionError('wrong_revision', 'native trajectory_event particle_index disagrees with generated packet')
            expected_unit = _expected_observation_unit(kind, req)
            if expected_unit is not None:
                if row.get('status') == 'ok' and row.get('unit') != expected_unit:
                    raise RevisionError('wrong_revision', 'native result unit disagrees with generated packet')
                if 'unit' in row and row['unit'] != expected_unit:
                    raise RevisionError('wrong_revision', 'native result unit disagrees with generated packet')
        expected_statuses = {r['id']: r['status'] for r in results}
        expected_unfulfilled = {
            r['id']: r['status'] if r['status'] != 'ok' else 'reference_mismatch'
            for r in results
            if r['status'] != 'ok' or (isinstance(r.get('check'), dict) and r['check'].get('passed') is False)
        }
        if analysis['mode'] == 'trajectory' or not packet['scene']['particles']:
            checks_rec = decode((output / 'native/checks.json').read_bytes())
            if not isinstance(checks_rec, dict) or checks_rec.get('scene_sha256') != report.get('scene_sha256'):
                raise RevisionError('invalid_native_run', 'native checks metadata disagrees with scene')
            traj_checks = checks_rec.get('trajectory_checks')
            expected_particles = packet['scene']['particles']
            if not isinstance(traj_checks, list) or len(traj_checks) != len(expected_particles):
                raise RevisionError('invalid_native_run', 'native trajectory_checks count disagrees with scene particles')
            for i, check in enumerate(traj_checks):
                if (not isinstance(check, dict)
                        or type(check.get('particle_index')) is not int
                        or check['particle_index'] != i
                        or type(check.get('passed')) is not bool):
                    raise RevisionError('invalid_native_run', 'malformed native trajectory check record')
            expected_num_ok = all(c['passed'] for c in traj_checks)
            if type(checks_rec.get('render_ready')) is not bool or (checks_rec['render_ready'] and not expected_num_ok):
                raise RevisionError('invalid_native_run', 'native checks render_ready flag is invalid')
            expected_render_ready = checks_rec['render_ready']
            ok_sample_pairs = [
                (req, row) for req, row in zip(expected_obs, results)
                if req['type'] == 'trajectory_sample' and row.get('status') == 'ok'
            ]
            if expected_render_ready:
                scene_obj, _ = packet_from_dict(packet)
                expected_npz_keys = {f'p{i}_{k}' for i in range(len(scene_obj.particles)) for k in study.ARRAYS}
                try:
                    with open(native / 'trajectories.npz', 'rb') as fp, np.load(fp, allow_pickle=False) as archive:
                        if set(archive.files) != expected_npz_keys:
                            raise RevisionError('invalid_native_run', 'recorded trajectory archive inventory disagrees with scene')
                        if any(not np.issubdtype(archive[k].dtype, np.floating) for k in expected_npz_keys):
                            raise RevisionError('invalid_native_run', 'recorded trajectory archive contains non-floating arrays')
                        recorded_trajs = tuple(
                            study.Trajectory(**{k: archive[f'p{i}_{k}'].copy() for k in study.ARRAYS}, evaluations=0)
                            for i in range(len(scene_obj.particles))
                        )
                    study.validate_recorded(scene_obj, recorded_trajs)
                    for req, row in ok_sample_pairs:
                        pidx = req['particle_index']
                        if type(pidx) is not int or pidx < 0 or pidx >= len(recorded_trajs):
                            raise RevisionError('invalid_native_run', 'recorded trajectory_sample particle_index out of range')
                        _verify_captured_trajectory_sample(recorded_trajs[pidx], req, row)
                except RevisionError:
                    raise
                except (OSError, KeyError, ValueError, TypeError, zipfile.BadZipFile) as exc:
                    raise RevisionError('invalid_native_run', f'recorded trajectory archive invalid: {exc}') from exc
            elif ok_sample_pairs:
                scene_obj, _ = packet_from_dict(packet)
                needed_particles = []
                for req, _ in ok_sample_pairs:
                    pidx = req['particle_index']
                    if type(pidx) is not int or pidx < 0 or pidx >= len(scene_obj.particles):
                        raise RevisionError('invalid_native_run', 'recorded trajectory_sample particle_index out of range')
                    if pidx not in needed_particles:
                        needed_particles.append(pidx)
                try:
                    with open(native / 'trajectories.npz', 'rb') as fp, np.load(fp, allow_pickle=False) as archive:
                        archive_files = set(archive.files)
                        loaded_trajs = {}
                        for pidx in needed_particles:
                            part_keys = {f'p{pidx}_{k}' for k in study.ARRAYS}
                            if not part_keys.issubset(archive_files):
                                raise RevisionError('invalid_native_run', 'partial run trajectory archive missing arrays for ok trajectory_sample')
                            if any(not np.issubdtype(archive[k].dtype, np.floating) for k in part_keys):
                                raise RevisionError('invalid_native_run', 'recorded trajectory archive contains non-floating arrays')
                            traj = study.Trajectory(**{k: archive[f'p{pidx}_{k}'].copy() for k in study.ARRAYS}, evaluations=0)
                            _validate_single_recorded_trajectory(scene_obj, scene_obj.particles[pidx], traj)
                            loaded_trajs[pidx] = traj
                    for req, row in ok_sample_pairs:
                        _verify_captured_trajectory_sample(loaded_trajs[req['particle_index']], req, row)
                except RevisionError:
                    raise
                except (OSError, KeyError, ValueError, TypeError, zipfile.BadZipFile) as exc:
                    raise RevisionError('invalid_native_run', f'recorded trajectory archive invalid: {exc}') from exc
        else:
            expected_num_ok = True
            expected_render_ready = False
        expected_complete = (not expected_unfulfilled) and expected_num_ok
        if (summary.get('request_statuses') != expected_statuses
                or summary.get('unfulfilled_requests') != expected_unfulfilled
                or summary.get('numerical_checks_passed') is not expected_num_ok
                or summary.get('render_ready') is not expected_render_ready
                or summary.get('execution_complete') is not expected_complete
                or summary.get('status') != ('complete' if expected_complete else 'partial')):
            raise RevisionError('wrong_revision', 'summary acceptance flags disagree with native results')
    return run, revision, summary, report


def compare_runs(left, right):
    a, ar, asum, av = inspect_run(left)
    b, br, bsum, bv = inspect_run(right)
    if a['root_reference'] != b['root_reference']:
        raise RevisionError('incompatible_models', 'comparisons require the same root model lineage')
    ai = decode((Path(left) / 'investigation.json').read_bytes())
    bi = decode((Path(right) / 'investigation.json').read_bytes())
    if ai['observations'] != bi['observations'] or ar['kind'] != br['kind']:
        raise RevisionError('incompatible_observations', 'world-coordinate measurements and units must match')
    obs_ids = [obs['id'] for obs in ai['observations']]
    left_missing = asum.get('status', 'not_available')
    right_missing = bsum.get('status', 'not_available')
    if ar['kind'] in ('static_magnetic_field', 'static_electromagnetic_field'):
        def _static_em_rows(folder, inspected_val):
            if inspected_val is None:
                return {}
            mapping = decode((Path(folder) / 'mapping.json').read_bytes())
            if 'native_packets' in mapping:
                return inspected_val
            return _magnetic_observation_rows(inspected_val)

        left_rows = _static_em_rows(left, av)
        right_rows = _static_em_rows(right, bv)
        measurements = study._comparisons(
            left_rows, right_rows,
            observation_ids=obs_ids, baseline_missing_status=left_missing, variant_missing_status=right_missing,
        )
    elif ar['kind'] == 'lorentz_motion':
        left_obs = decode((Path(left) / 'native/observations.json').read_bytes()) if av is not None else {}
        right_obs = decode((Path(right) / 'native/observations.json').read_bytes()) if bv is not None else {}
        measurements = study._comparisons(
            left_obs, right_obs,
            observation_ids=obs_ids, baseline_missing_status=left_missing, variant_missing_status=right_missing,
        )
    else:
        measurements = study._comparisons(
            av or {}, bv or {},
            observation_ids=obs_ids, baseline_missing_status=left_missing, variant_missing_status=right_missing,
        )
    if ar['kind'] in ('electric', 'gravity', 'lorentz_motion') and _potential_gauge_signature(ar) != _potential_gauge_signature(br):
        obs_by_id = {req['id']: req for req in ai['observations']}
        for row in measurements:
            req = obs_by_id.get(row['id'], {})
            gauge_dependent = (
                req.get('type') == 'potential'
                or (req.get('type') == 'trajectory_sample'
                    and req.get('quantity') in ('potential_energy', 'total_energy'))
            )
            if gauge_dependent:
                row['potential_gauge_compatible'] = False
                if row.get('comparison') == 'variant_minus_baseline':
                    row['comparison'] = 'incompatible_potential_gauge'
                    row['reason'] = 'potential reference (uniform/plane origin_m or line reference_radius_m) differs between scenarios'
                    for key in ('difference', 'baseline', 'variant', 'time_s', 'unit'):
                        row.pop(key, None)
    left_checks = bool(asum.get('numerical_checks_passed', False))
    right_checks = bool(bsum.get('numerical_checks_passed', False))
    if asum.get('status') == 'rejected' or bsum.get('status') == 'rejected':
        agg_status = 'rejected'
    elif (asum.get('status') == 'complete' and bsum.get('status') == 'complete'
          and left_checks and right_checks
          and all(m.get('comparison') in ('variant_minus_baseline', 'separate_event_states_not_equal_times')
                  for m in measurements)):
        agg_status = 'complete'
    else:
        agg_status = 'partial'
    return {'status': agg_status,
            'left_run': a['run_id'], 'right_run': b['run_id'],
            'left_status': asum.get('status'), 'right_status': bsum.get('status'),
            'left_numerical_checks_passed': left_checks, 'right_numerical_checks_passed': right_checks,
            'left_revision': a['reference'], 'right_revision': b['reference'],
            'measurements': measurements,
            'meaning': 'Separate scenarios; energy differences do not model charging or accretion work.'}


def present_run(output, *, presentation_path=None, sample_index=0, screenshot_directory=None):
    """A separate presentation of one sealed run; snapshots never change source state."""
    return present_recorded_run(
        output,
        inspect_run_fn=inspect_run,
        presentation_path=presentation_path,
        sample_index=sample_index,
        screenshot_directory=screenshot_directory,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('import'); p.add_argument('source'); p.add_argument('--assignment', required=True); p.add_argument('--store', required=True)
    p = sub.add_parser('reference'); p.add_argument('revision_id'); p.add_argument('--store', required=True)
    p = sub.add_parser('revise'); p.add_argument('proposal'); p.add_argument('--store', required=True)
    p = sub.add_parser('run'); p.add_argument('reference'); p.add_argument('--store', required=True)
    for name in ('investigation', 'analysis', 'presentation', 'output', 'run-id'):
        p.add_argument('--' + name, required=True)
    p = sub.add_parser('compare'); p.add_argument('left'); p.add_argument('right')
    p = sub.add_parser('view'); p.add_argument('run'); p.add_argument('--presentation'); p.add_argument('--sample-index', type=int, default=0); p.add_argument('--output')
    args = parser.parse_args(argv)
    try:
        if args.command == 'import':
            _, result = ModelStore.import_legacy(args.source, args.assignment, args.store)
        elif args.command == 'reference':
            result = ModelStore(args.store).reference(args.revision_id)
        elif args.command == 'revise':
            result = ModelStore(args.store).revise(args.proposal)
        elif args.command == 'run':
            result = execute(args.store, args.reference, args.investigation, args.analysis,
                             args.presentation, args.output, run_id=args.run_id)
        elif args.command == 'compare':
            result = compare_runs(args.left, args.right)
        else:
            present_run(args.run, presentation_path=args.presentation, sample_index=args.sample_index,
                        screenshot_directory=args.output)
            result = {'presentation': 'completed; not teacher accepted'}
        print(json.dumps(result, indent=2, allow_nan=False))
        return 1 if result.get('status') in ('rejected', 'partial', 'no_op') else 0
    except (ValueError, OSError, KeyError, TypeError) as exc:
        print(f'emfeeld model: {exc}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())

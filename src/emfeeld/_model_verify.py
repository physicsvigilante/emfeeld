"""Pure semantic report and recorded-trajectory verification for named model runs.

Internal submodule of `emfeeld.model_runs`. Performs zero disk writes, zero ODE
integration, and imports no PyVista/VTK modules.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from . import study
from ._model_lowering import _is_finite_vec3
from .model_revisions import RevisionError, sha256


def _exact_json_equal(a, b):
    """Type-aware JSON equality that never conflates bool with int/float."""
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_exact_json_equal(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_exact_json_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a == b
    return type(a) is type(b) and a == b


def _verify_magnetic_probes_report(pkt: dict, pkt_raw: bytes, report: dict) -> None:
    """Semantically bind a V1/V2/V3/V4 magnetic_probes report to its generated packet."""
    from scipy.constants import epsilon_0 as scipy_eps0, mu_0 as scipy_mu0

    valid_statuses = ('ok', 'domain_error', 'numerical_error')
    expected_top_keys = {
        1: {'report_version', 'kind', 'input_sha256', 'mu_0_T_m_per_A', 'probes', 'status'},
        2: {'report_version', 'kind', 'input_sha256', 'mu_0_T_m_per_A', 'probes', 'force_observations', 'status'},
        3: {'report_version', 'kind', 'input_sha256', 'mu_0_T_m_per_A', 'epsilon_0_F_per_m',
            'probes', 'electric_probes', 'force_observations', 'status'},
        4: {'report_version', 'kind', 'input_sha256', 'mu_0_T_m_per_A', 'wire_force_observations', 'status'},
    }
    version = pkt['model_version']
    if (not isinstance(report, dict)
            or set(report.keys()) != expected_top_keys.get(version)
            or report.get('input_sha256') != sha256(pkt_raw)
            or not _exact_json_equal(report.get('report_version'), version)
            or report.get('kind') != pkt['kind']
            or not _exact_json_equal(report.get('mu_0_T_m_per_A'), float(scipy_mu0))):
        raise RevisionError('wrong_revision', 'native magnetic/electromagnetic report disagrees with generated packet')
    if version == 3 and not _exact_json_equal(report.get('epsilon_0_F_per_m'), float(scipy_eps0)):
        raise RevisionError('wrong_revision', 'native V3 report epsilon_0 disagrees with runtime constant')

    def _verify_contributions(contribs, expected_ids: list[str], unit_key: str,
                              parent_status: str, label: str) -> None:
        if not isinstance(contribs, list) or len(contribs) != len(expected_ids):
            raise RevisionError('wrong_revision', f'{label} disagrees with packet sources')
        failures = set()
        for c, sid in zip(contribs, expected_ids):
            if (not isinstance(c, dict) or c.get('source_id') != sid
                    or c.get('status') not in valid_statuses
                    or (c.get('status') == 'ok' and not _is_finite_vec3(c.get(unit_key)))
                    or (c.get('status') != 'ok' and c.get(unit_key) is not None)):
                raise RevisionError('wrong_revision', f'{label} entry invalid for source {sid}')
            if c['status'] != 'ok':
                failures.add(c['status'])
        if 'domain_error' in failures:
            if parent_status != 'domain_error':
                raise RevisionError('wrong_revision', f'{label} domain_error must propagate to parent status')
        elif 'numerical_error' in failures:
            if parent_status != 'numerical_error':
                raise RevisionError('wrong_revision', f'{label} numerical_error must propagate to parent status')
        elif parent_status == 'domain_error':
            raise RevisionError('wrong_revision', f'{label} cannot report domain_error when all source contributions succeeded')

    all_rows = []
    probe_by_id = {}
    eprobe_by_id = {}
    mag_source_ids = [s['id'] for s in pkt['sources']]
    if version in (1, 2, 3):
        probes = report.get('probes')
        expected_probes = pkt['probes']
        if not isinstance(probes, list) or len(probes) != len(expected_probes):
            raise RevisionError('wrong_revision', 'native magnetic probes disagree with generated packet')
        for p, q in zip(probes, expected_probes):
            if (not isinstance(p, dict) or p.get('probe_id') != q['id']
                    or p.get('status') not in valid_statuses
                    or not _exact_json_equal(p.get('position_m'), [float(x) for x in q['position_m']])
                    or (p.get('status') == 'ok' and not _is_finite_vec3(p.get('total_B_T')))
                    or (p.get('status') != 'ok' and p.get('total_B_T') is not None)):
                raise RevisionError('wrong_revision', 'native magnetic probes disagree with generated packet')
            _verify_contributions(p.get('contributions'), mag_source_ids, 'B_T', p['status'], 'magnetic probe contributions')
        probe_by_id = {p['probe_id']: p for p in probes}
        all_rows.extend(probes)
    if version == 3:
        eprobes = report.get('electric_probes')
        expected_probes = pkt['probes']
        elec_source_ids = [s['id'] for s in pkt['electric_sources']]
        if not isinstance(eprobes, list) or len(eprobes) != len(expected_probes):
            raise RevisionError('wrong_revision', 'native electric probes disagree with generated packet')
        for p, q in zip(eprobes, expected_probes):
            if (not isinstance(p, dict) or p.get('probe_id') != q['id']
                    or p.get('status') not in valid_statuses
                    or not _exact_json_equal(p.get('position_m'), [float(x) for x in q['position_m']])
                    or (p.get('status') == 'ok' and not _is_finite_vec3(p.get('total_E_N_C')))
                    or (p.get('status') != 'ok' and p.get('total_E_N_C') is not None)):
                raise RevisionError('wrong_revision', 'native electric probes disagree with generated packet')
            _verify_contributions(p.get('contributions'), elec_source_ids, 'E_N_C', p['status'], 'electric probe contributions')
        eprobe_by_id = {p['probe_id']: p for p in eprobes}
        all_rows.extend(eprobes)
    if version in (2, 3):
        forces = report.get('force_observations')
        expected_forces = pkt['force_observations']
        if not isinstance(forces, list) or len(forces) != len(expected_forces):
            raise RevisionError('wrong_revision', 'native force observations disagree with generated packet')
        for frow, req in zip(forces, expected_forces):
            if (not isinstance(frow, dict) or frow.get('id') != req['id']
                    or frow.get('probe_id') != req['probe_id']
                    or frow.get('status') not in valid_statuses
                    or not _exact_json_equal(frow.get('charge_C'), float(req['charge_C']))
                    or not _exact_json_equal(frow.get('velocity_m_s'), [float(x) for x in req['velocity_m_s']])
                    or (frow.get('status') == 'ok' and not _is_finite_vec3(frow.get('force_N')))
                    or (frow.get('status') != 'ok' and frow.get('force_N') is not None)):
                raise RevisionError('wrong_revision', 'native force observation metadata/value disagrees with generated packet')
            if version == 2:
                pstatus = probe_by_id[req['probe_id']]['status']
                if pstatus != 'ok':
                    if frow['status'] != pstatus:
                        raise RevisionError('wrong_revision', 'native V2 force observation must preserve failed probe status')
                elif frow['status'] == 'domain_error':
                    raise RevisionError('wrong_revision', 'native V2 force observation cannot report domain_error when its probe succeeded')
            if version == 3:
                for subkey in ('electric', 'magnetic'):
                    sub = frow.get(subkey)
                    if (not isinstance(sub, dict) or sub.get('status') not in valid_statuses
                            or (sub.get('status') == 'ok' and not _is_finite_vec3(sub.get('force_N')))
                            or (sub.get('status') != 'ok' and sub.get('force_N') is not None)):
                        raise RevisionError('wrong_revision', f'native V3 {subkey} force contribution invalid')
                mp_status = probe_by_id[req['probe_id']]['status']
                ep_status = eprobe_by_id[req['probe_id']]['status']
                if mp_status != 'ok':
                    if frow['magnetic']['status'] != mp_status:
                        raise RevisionError('wrong_revision', 'native V3 magnetic force must preserve failed magnetic probe status')
                elif frow['magnetic']['status'] == 'domain_error':
                    raise RevisionError('wrong_revision', 'native V3 magnetic force cannot report domain_error when magnetic probe succeeded')
                if ep_status != 'ok':
                    if frow['electric']['status'] != ep_status:
                        raise RevisionError('wrong_revision', 'native V3 electric force must preserve failed electric probe status')
                elif frow['electric']['status'] == 'domain_error':
                    raise RevisionError('wrong_revision', 'native V3 electric force cannot report domain_error when electric probe succeeded')
                sub_statuses = (frow['electric']['status'], frow['magnetic']['status'])
                if any(s != 'ok' for s in sub_statuses):
                    expected_total = 'domain_error' if 'domain_error' in sub_statuses else 'numerical_error'
                    if frow['status'] != expected_total:
                        raise RevisionError('wrong_revision', 'native V3 total force must propagate exact contribution error class')
                elif frow['status'] == 'domain_error':
                    raise RevisionError('wrong_revision', 'native V3 total force cannot report domain_error when both contributions succeeded')
        all_rows.extend(forces)
    if version == 4:
        from .magnetic_probes import validate_packet as validate_magnetic_packet

        wires = report.get('wire_force_observations')
        expected_wires = pkt['wire_force_observations']
        parsed_wire_reqs = validate_magnetic_packet(pkt)['wire_requests']
        src_by_id = {s['id']: s for s in pkt['sources']}
        if not isinstance(wires, list) or len(wires) != len(expected_wires):
            raise RevisionError('wrong_revision', 'native wire force observations disagree with generated packet')
        for wrow, req, (_, _, wire_obj, _, exp_pos, _) in zip(wires, expected_wires, parsed_wire_reqs):
            ext_status = wrow.get('external_B_status') if isinstance(wrow, dict) else None
            if (not isinstance(wrow, dict) or wrow.get('id') != req['id']
                    or wrow.get('wire_id') != req['wire_id']
                    or wrow.get('excluded_source_id') != req['wire_id']
                    or wrow.get('status') not in valid_statuses
                    or ext_status not in valid_statuses
                    or not _exact_json_equal(wrow.get('axis_distance_m'), float(req['axis_distance_m']))
                    or not _exact_json_equal(wrow.get('position_m'), list(exp_pos))
                    or not _exact_json_equal(wrow.get('tangent'), list(wire_obj.axis_direction))
                    or not _exact_json_equal(wrow.get('current_A'), float(src_by_id[req['wire_id']]['current_A']))
                    or (ext_status == 'ok' and not _is_finite_vec3(wrow.get('external_B_T')))
                    or (ext_status != 'ok' and wrow.get('external_B_T') is not None)
                    or (wrow.get('status') == 'ok' and not _is_finite_vec3(wrow.get('force_per_length_N_per_m')))
                    or (wrow.get('status') != 'ok' and wrow.get('force_per_length_N_per_m') is not None)):
                raise RevisionError('wrong_revision', 'native wire force observation metadata/value disagrees with generated packet')
            ext_ids = [sid for sid in mag_source_ids if sid != req['wire_id']]
            _verify_contributions(wrow.get('external_contributions'), ext_ids, 'B_T', ext_status, 'V4 external_contributions')
            if ext_status != 'ok':
                if wrow['status'] != ext_status:
                    raise RevisionError('wrong_revision', 'native V4 wire force cannot succeed or change status when external_B failed')
            elif wrow['status'] == 'domain_error':
                raise RevisionError('wrong_revision', 'native V4 wire force cannot report domain_error when external_B succeeded')
        all_rows.extend(wires)
    good = sum(r.get('status') == 'ok' for r in all_rows)
    expected_status = 'ok' if good == len(all_rows) else ('partial' if good else 'failed')
    if report.get('status') != expected_status:
        raise RevisionError('wrong_revision', 'native magnetic/electromagnetic report aggregate status disagrees with rows')


def _verify_electric_field_report(pkt: dict, report: dict) -> None:
    """Semantically bind an electric-field observations.run_packet report to its packet."""
    from .fields import G, epsilon_0
    from .observations import _digest

    valid_statuses = ('ok', 'domain_error', 'numerical_error')
    if (not isinstance(report, dict)
            or not _exact_json_equal(report.get('observation_result_version'), 1)
            or not _exact_json_equal(report.get('input'), pkt)
            or report.get('kind') != 'electric'
            or report.get('scene_sha256') != _digest(pkt['scene'])
            or report.get('packet_sha256') != _digest(pkt)
            or not _exact_json_equal(report.get('constants_SI'), {'G': float(G), 'epsilon_0': float(epsilon_0)})):
        raise RevisionError('wrong_revision', 'native electric field report disagrees with generated packet')
    results = report.get('results')
    expected_obs = pkt['observations']
    if not isinstance(results, list) or len(results) != len(expected_obs):
        raise RevisionError('wrong_revision', 'native electric field results count disagrees with packet')
    for row, req in zip(results, expected_obs):
        if (not isinstance(row, dict) or row.get('id') != req['id']
                or row.get('type') != 'field' or row.get('kind') != 'electric' or row.get('unit') != 'N/C'
                or row.get('status') not in valid_statuses
                or not _exact_json_equal(row.get('position_m'), [float(x) for x in req['position_m']])
                or (row.get('status') == 'ok' and not _is_finite_vec3(row.get('value')))
                or (row.get('status') != 'ok' and row.get('value') is not None)):
            raise RevisionError('wrong_revision', 'native electric field result disagrees with generated packet')
    good = sum(r.get('status') == 'ok' for r in results)
    expected_status = 'ok' if good == len(results) else ('partial' if good else 'failed')
    if report.get('status') != expected_status:
        raise RevisionError('wrong_revision', 'native electric field report status disagrees with rows')


def _evaluate_lorentz_energy_checks(packet: dict, report: dict, max_drift_limit: float) -> tuple[dict, bool]:
    """Run shared energy.check_energy_balance on saved Lorentz trajectory arrays (no integration)."""
    from .energy import check_energy_balance
    from .lorentz_dynamics import validate_model as validate_lorentz_model

    _, electric_model, _, _ = validate_lorentz_model(packet)
    energy_checks = {}
    drift_ok = True
    for tr in report.get('trajectories', []):
        if tr.get('status') != 'ok':
            energy_checks[tr['id']] = {'status': tr.get('status', 'error'), 'passed': False}
            drift_ok = False
            continue
        pos_arr = np.asarray(tr['position_m'], dtype=float)
        vel_arr = np.asarray(tr['velocity_m_s'], dtype=float)
        kin_arr = np.asarray(tr['kinetic_J'], dtype=float)
        pot_arr = np.asarray(tr['potential_J'], dtype=float)
        stationary_zero_force = False
        if np.all(vel_arr == 0.0) and np.all(pos_arr == pos_arr[0]):
            if tr['charge_C'] == 0.0 or electric_model is None:
                stationary_zero_force = True
            else:
                try:
                    e0 = electric_model.field(pos_arr[0])
                    stationary_zero_force = bool(np.all(e0 == 0.0))
                except Exception:
                    stationary_zero_force = False
        traj_view = SimpleNamespace(
            position_m=pos_arr, velocity_m_s=vel_arr,
            kinetic_J=kin_arr, potential_J=pot_arr,
        )
        try:
            chk = check_energy_balance(
                traj_view, float(max_drift_limit), stationary_zero_force=stationary_zero_force
            )
            energy_checks[tr['id']] = {
                'status': chk['status'],
                'passed': chk['passed'],
                'normalized_residual': chk['normalized_residual'],
                'resolution_ratio': chk['resolution_ratio'],
            }
            if not chk['passed']:
                drift_ok = False
        except (FloatingPointError, ValueError) as exc:
            energy_checks[tr['id']] = {'status': 'unresolved_precision', 'passed': False, 'reason': str(exc)}
            drift_ok = False
    return energy_checks, drift_ok


def _validate_single_recorded_trajectory(scene_obj, particle, traj):
    """Validate one particle's recorded NPZ arrays against scene grid and initial state."""
    times = np.linspace(0.0, scene_obj.duration_s, scene_obj.samples)
    shapes = ((scene_obj.samples,), (scene_obj.samples, 3), (scene_obj.samples, 3),
              (scene_obj.samples,), (scene_obj.samples,))
    for name, shape in zip(study.ARRAYS, shapes):
        arr = np.asarray(getattr(traj, name))
        if arr.shape != shape or not np.isfinite(arr).all():
            raise ValueError(f'invalid recorded {name}')
    if (not np.array_equal(traj.time_s, times)
            or not np.array_equal(traj.position_m[0], particle.position_m)
            or not np.array_equal(traj.velocity_m_s[0], particle.velocity_m_s)):
        raise ValueError('recorded times or initial conditions do not match scene')


def _verify_captured_trajectory_sample(traj, req, row):
    """Bind a successful trajectory_sample JSON row to its saved NPZ arrays without re-solving."""
    if 'sample_index' in req:
        expected_selection = {'sample_index': req['sample_index']}
    else:
        expected_selection = {'time_s': req['time_s'], 'time_selection': req['time_selection']}
        if 'max_time_error_s' in req:
            expected_selection['max_time_error_s'] = req['max_time_error_s']
    if not _exact_json_equal(row.get('selection'), expected_selection):
        raise RevisionError('invalid_native_run', 'recorded trajectory_sample selection disagrees with request')
    t = traj.time_s
    if 'sample_index' in req:
        selected = req['sample_index']
        offset = None
    else:
        requested = float(req['time_s'])
        right = int(np.searchsorted(t, requested))
        if right < len(t) and float(t[right]) == requested:
            selected = right
        elif req.get('time_selection') == 'exact':
            raise RevisionError('invalid_native_run', 'complete trajectory_sample has no exact saved time in archive')
        else:
            candidates = [i for i in (right - 1, right) if 0 <= i < len(t)]
            if not candidates:
                raise RevisionError('invalid_native_run', 'nearest selector has no saved time in archive')
            selected = min(candidates, key=lambda i: (abs(float(t[i]) - requested), i))
            tolerance = float(req['max_time_error_s'])
            if abs(float(t[selected]) - requested) > tolerance:
                raise RevisionError('invalid_native_run', 'saved trajectory_sample violates nearest time tolerance')
        offset = float(t[selected]) - requested
    if (type(selected) is not int or selected < 0 or selected >= len(t)
            or type(row.get('sample_index')) is not int or row['sample_index'] != selected
            or not _exact_json_equal(row.get('time_s'), float(t[selected]))):
        raise RevisionError('invalid_native_run', 'recorded trajectory_sample disagrees with saved NPZ archive')
    saved_offset = row.get('time_offset_s')
    if (saved_offset is not None if offset is None else not _exact_json_equal(saved_offset, offset)):
        raise RevisionError('invalid_native_run', 'recorded trajectory_sample time offset disagrees with saved NPZ archive')
    quantity = req['quantity']
    if quantity == 'time':
        expected = float(t[selected])
    elif quantity == 'position':
        expected = [float(x) for x in traj.position_m[selected]]
    elif quantity == 'velocity':
        expected = [float(x) for x in traj.velocity_m_s[selected]]
    elif quantity == 'speed':
        expected = float(np.hypot.reduce(traj.velocity_m_s[selected]))
    elif quantity == 'kinetic_energy':
        expected = float(traj.kinetic_J[selected])
    elif quantity == 'potential_energy':
        expected = float(traj.potential_J[selected])
    elif quantity == 'total_energy':
        expected = float(traj.kinetic_J[selected] + traj.potential_J[selected])
    else:
        raise RevisionError('invalid_native_run', 'unknown saved trajectory_sample quantity')
    if not _exact_json_equal(row.get('value'), expected):
        raise RevisionError('invalid_native_run', 'recorded trajectory_sample value disagrees with saved NPZ archive')

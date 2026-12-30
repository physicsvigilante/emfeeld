"""Pure lowering, presentation validation, and observation extraction for named model runs.

Internal submodule of `emfeeld.model_runs`. Performs zero disk writes, zero ODE
integration, and imports no PyVista/VTK modules.
"""
from __future__ import annotations

from copy import deepcopy
import math

import numpy as np

from .model_revisions import (
    REQUIREMENTS,
    RevisionError,
    _electric_source_records,
    electromagnetic_packet_data,
    exact_keys,
    identifier,
    lorentz_packet_data,
    magnetic_packet_data,
    scene_data,
    validate_snapshot,
    wire_force_packet_data,
)
from .observations import _number, packet_from_dict

LORENTZ_QUANTITIES = {
    'position': 'm',
    'velocity': 'm/s',
    'speed': 'm/s',
    'kinetic_energy': 'J',
    'potential_energy': 'J',
    'total_energy': 'J',
}


def _magnetic_observation_rows(report: dict) -> dict:
    """Normalize static_magnetic_field V1 probes into study._comparisons rows."""
    rows = []
    for p in report.get('probes', []):
        if p.get('status') == 'ok':
            rows.append({'id': p['probe_id'], 'status': 'ok', 'unit': 'T', 'value': p['total_B_T']})
        else:
            rows.append({'id': p['probe_id'], 'status': p.get('status', 'error'),
                         'unit': 'T', 'reason': p.get('reason', '')})
    return {'results': rows}


def _alloc_probe_id(used: set[str], prefix: str, index: int) -> str:
    base = f'{prefix}_{index}'
    cand = base
    suffix = 1
    while cand in used:
        cand = f'{base}_{suffix}'
        suffix += 1
    used.add(cand)
    return cand


def _is_finite_vec3(value) -> bool:
    return (isinstance(value, list) and len(value) == 3
            and all(type(x) in (int, float) and math.isfinite(float(x)) for x in value))


def _lower_static_em(revision: dict, requests: list[dict], presentation: dict,
                     source_map: dict, particle_map: dict):
    """Lower static_magnetic_field (V1/V2/V4) or static_electromagnetic_field (V3/mixed)."""
    kind = revision['kind']
    allowed_types = (
        ('magnetic_field', 'magnetic_force', 'wire_force_per_length')
        if kind == 'static_magnetic_field'
        else ('magnetic_field', 'electric_field', 'magnetic_force',
              'electromagnetic_force', 'wire_force_per_length')
    )
    seen_obs = set()
    parsed = []
    for request in requests:
        if not isinstance(request, dict):
            raise ValueError('observation must be an object')
        if 'particle_index' in request:
            raise RevisionError('positional_reference', 'new investigations must not use positional particle_index')
        if 'particle_id' in request:
            raise RevisionError('wrong_role', 'static world-coordinate observations do not bind a particle')
        rtype = request.get('type')
        if not isinstance(rtype, str) or rtype not in allowed_types:
            raise RevisionError('unsupported_analysis', f'{kind} investigations do not support observation type: {rtype}')
        if rtype in ('magnetic_field', 'electric_field'):
            exact_keys(request, ('id', 'type', 'position_m'))
        elif rtype in ('magnetic_force', 'electromagnetic_force'):
            exact_keys(request, ('id', 'type', 'position_m', 'charge_C', 'velocity_m_s'))
        else:
            exact_keys(request, ('id', 'type', 'wire_id', 'axis_distance_m'))
            wid = request['wire_id']
            ent = revision['entities'].get(wid) if isinstance(wid, str) else None
            if ent is None or ent.get('role') != 'source' or ent['properties'].get('type') != 'infinite_straight_wire':
                raise RevisionError('wrong_role', 'wire_force_per_length requires an existing infinite_straight_wire source id')
        oid = identifier(request['id'])
        if oid in seen_obs:
            raise ValueError(f'duplicate observation id: {oid}')
        seen_obs.add(oid)
        parsed.append((oid, rtype, request))

    # Preserve exact V1 packet/mapping layout for pure static_magnetic_field magnetic_field probes.
    if kind == 'static_magnetic_field' and all(rtype == 'magnetic_field' for _, rtype, _ in parsed):
        probes = [{'id': oid, 'position_m': req['position_m']} for oid, _, req in parsed]
        packet = magnetic_packet_data(revision, probes)
        from .magnetic_probes import validate_model as validate_magnetic_model
        validate_magnetic_model(packet)
        return packet, {'sources': source_map, 'particles': particle_map,
                        'world_coordinate_probes': True, 'physical_time_origin_s': 0.,
                        'plan': 'rebuild_existing_source_assembly; fresh requested calculations',
                        'analysis_mode': 'static', 'cached_cross_revision_results': False}

    from .magnetic_probes import validate_packet as validate_magnetic_packet
    mag_probes = []
    mag_probe_ids = {oid for oid, rtype, _ in parsed if rtype == 'magnetic_field'}
    mag_forces = []
    em_probes = []
    em_probe_ids = set()
    em_forces = []
    wire_reqs = []
    elec_reqs = []
    obs_bindings = []

    for idx, (oid, rtype, req) in enumerate(parsed):
        if rtype == 'magnetic_field':
            mag_probes.append({'id': oid, 'position_m': req['position_m']})
            obs_bindings.append({'id': oid, 'type': rtype, 'slot': 'magnetic'})
        elif rtype == 'magnetic_force':
            pid = _alloc_probe_id(mag_probe_ids, 'mf_probe', idx)
            mag_probes.append({'id': pid, 'position_m': req['position_m']})
            mag_forces.append({'id': oid, 'probe_id': pid,
                               'charge_C': req['charge_C'], 'velocity_m_s': req['velocity_m_s']})
            obs_bindings.append({'id': oid, 'type': rtype, 'slot': 'magnetic', 'probe_id': pid})
        elif rtype == 'electromagnetic_force':
            pid = _alloc_probe_id(em_probe_ids, 'em_probe', idx)
            em_probes.append({'id': pid, 'position_m': req['position_m']})
            em_forces.append({'id': oid, 'probe_id': pid,
                              'charge_C': req['charge_C'], 'velocity_m_s': req['velocity_m_s']})
            obs_bindings.append({'id': oid, 'type': rtype, 'slot': 'em', 'probe_id': pid})
        elif rtype == 'wire_force_per_length':
            wire_reqs.append({'id': oid, 'wire_id': req['wire_id'], 'axis_distance_m': req['axis_distance_m']})
            obs_bindings.append({'id': oid, 'type': rtype, 'slot': 'wire'})
        else:
            elec_reqs.append({'id': oid, 'type': 'field', 'position_m': req['position_m']})
            obs_bindings.append({'id': oid, 'type': rtype, 'slot': 'electric'})

    slot_packets = []
    if em_forces:
        pkt = electromagnetic_packet_data(revision, em_probes, em_forces)
        validate_magnetic_packet(pkt)
        slot_packets.append(('em', 'magnetic_probes', pkt))
    if mag_probes:
        pkt = magnetic_packet_data(revision, mag_probes, force_observations=mag_forces or None)
        validate_magnetic_packet(pkt)
        slot_packets.append(('magnetic', 'magnetic_probes', pkt))
    if wire_reqs:
        pkt = wire_force_packet_data(revision, wire_reqs)
        validate_magnetic_packet(pkt)
        slot_packets.append(('wire', 'magnetic_probes', pkt))
    if elec_reqs:
        elec_sources = [{k: v for k, v in rec.items() if k != 'id'} for rec in _electric_source_records(revision)]
        pkt = {
            'observation_schema_version': 1,
            'scene': {
                'schema_version': 1,
                'title': revision['title'],
                'kind': 'electric',
                'sources': elec_sources,
                'particles': [],
                'duration_s': 1.0,
                'samples': 2,
                'bounds_m': list(presentation['bounds_m']),
            },
            'observations': elec_reqs,
        }
        packet_from_dict(pkt)
        slot_packets.append(('electric', 'observations', pkt))

    native_meta = []
    if len(slot_packets) == 1:
        slot, evaluator, single_pkt = slot_packets[0]
        native_meta.append({'slot': slot, 'packet_file': 'packet.json',
                            'result_file': 'result.json', 'evaluator': evaluator})
        packet_out = single_pkt
    else:
        bundle = {}
        for slot, evaluator, pkt in slot_packets:
            pfile = f'{slot}_packet.json'
            rfile = f'{slot}_result.json'
            native_meta.append({'slot': slot, 'packet_file': pfile,
                                'result_file': rfile, 'evaluator': evaluator})
            bundle[pfile] = pkt
        packet_out = {'bundle_version': 1, 'packets': bundle}

    if kind == 'static_electromagnetic_field':
        mag_ids = [s['id'] for s in magnetic_packet_data(revision, [{'id': 'p0', 'position_m': [0.0, 0.0, 0.0]}])['sources']]
        elec_ids = [s['id'] for s in _electric_source_records(revision)]
        mapping_sources = {
            'magnetic_sources': {sid: i for i, sid in enumerate(mag_ids)},
            'electric_sources': {sid: i for i, sid in enumerate(elec_ids)},
        }
        mapping = {
            'sources': mapping_sources,
            'revision_source_order': source_map,
            'particles': particle_map,
            'native_packets': native_meta,
            'observation_bindings': obs_bindings,
            'world_coordinate_probes': True, 'physical_time_origin_s': 0.,
            'plan': 'rebuild_existing_source_assembly; fresh requested calculations',
            'analysis_mode': 'static', 'cached_cross_revision_results': False,
        }
    else:
        mapping = {
            'sources': source_map,
            'particles': particle_map,
            'native_packets': native_meta,
            'observation_bindings': obs_bindings,
            'world_coordinate_probes': True, 'physical_time_origin_s': 0.,
            'plan': 'rebuild_existing_source_assembly; fresh requested calculations',
            'analysis_mode': 'static', 'cached_cross_revision_results': False,
        }
    return packet_out, mapping


def _extract_static_em_observations(mapping: dict, reports_by_slot: dict[str, dict]) -> list[dict]:
    """Build normalized observation rows in exact authored order from verified sub-reports."""
    mag_rep = reports_by_slot.get('magnetic')
    mag_probes = {p['probe_id']: p for p in mag_rep.get('probes', [])} if mag_rep else {}
    mag_forces = {f['id']: f for f in mag_rep.get('force_observations', [])} if mag_rep else {}
    em_rep = reports_by_slot.get('em')
    em_forces = {f['id']: f for f in em_rep.get('force_observations', [])} if em_rep else {}
    wire_rep = reports_by_slot.get('wire')
    wire_rows = {w['id']: w for w in wire_rep.get('wire_force_observations', [])} if wire_rep else {}
    elec_rep = reports_by_slot.get('electric')
    elec_rows = {e['id']: e for e in elec_rep.get('results', [])} if elec_rep else {}

    rows = []
    for bind in mapping['observation_bindings']:
        oid, rtype = bind['id'], bind['type']
        if rtype == 'magnetic_field':
            src = mag_probes[oid]
            row = {'id': oid, 'type': rtype, 'unit': 'T', 'status': src['status']}
            if src['status'] == 'ok':
                row['value'] = src['total_B_T']
            else:
                row['reason'] = src.get('reason', '')
        elif rtype == 'magnetic_force':
            src = mag_forces[oid]
            row = {'id': oid, 'type': rtype, 'unit': 'N', 'status': src['status']}
            if src['status'] == 'ok':
                row['value'] = src['force_N']
            else:
                row['reason'] = src.get('reason', '')
        elif rtype == 'wire_force_per_length':
            src = wire_rows[oid]
            row = {'id': oid, 'type': rtype, 'unit': 'N/m', 'status': src['status']}
            if src['status'] == 'ok':
                row['value'] = src['force_per_length_N_per_m']
            else:
                row['reason'] = src.get('reason', '')
        elif rtype == 'electromagnetic_force':
            src = em_forces[oid]
            row = {
                'id': oid, 'type': rtype, 'unit': 'N', 'status': src['status'],
                'electric_status': src['electric']['status'],
                'magnetic_status': src['magnetic']['status'],
                'electric_force_N': src['electric']['force_N'],
                'magnetic_force_N': src['magnetic']['force_N'],
            }
            if src['status'] == 'ok':
                row['value'] = src['force_N']
            else:
                row['reason'] = src.get('reason', '')
        else:
            src = elec_rows[oid]
            row = {'id': oid, 'type': rtype, 'unit': 'N/C', 'status': src['status']}
            if src['status'] == 'ok':
                row['value'] = src['value']
            else:
                err = src.get('error')
                row['reason'] = err.get('message', '') if isinstance(err, dict) else ''
        rows.append(row)
    return rows


def _potential_gauge_signature(revision: dict) -> dict[str, tuple]:
    """Source-ID-keyed potential-reference parameters for uniform/line/plane sources."""
    sig: dict[str, tuple] = {}
    for sid in revision['source_order']:
        props = revision['entities'][sid]['properties']
        stype = props.get('type')
        if stype == 'uniform':
            sig[sid] = ('uniform', tuple(float(x) for x in props['origin_m']))
        elif stype == 'line':
            sig[sid] = ('line', float(props['reference_radius_m']))
        elif stype == 'plane':
            sig[sid] = ('plane', tuple(float(x) for x in props['origin_m']))
    return sig


def _expected_observation_unit(kind: str, req: dict) -> str | None:
    rtype = req.get('type')
    if rtype == 'field':
        return 'N/C' if kind == 'electric' else 'm/s^2'
    if rtype in ('potential', 'potential_difference'):
        return 'V' if kind == 'electric' else 'J/kg'
    if rtype == 'force':
        return 'N'
    if rtype == 'trajectory_sample':
        from .trajectory_samples import QUANTITIES
        info = QUANTITIES.get(req.get('quantity'))
        return info[0] if info is not None else None
    return None


def _extract_lorentz_observations(report: dict, investigation: dict) -> list[dict]:
    """Extract named trajectory_sample observations from a saved lorentz_motion report (no re-solve)."""
    by_id = {row['id']: row for row in report.get('trajectories', [])}
    rows = []
    for req in investigation['observations']:
        pid = req['particle_id']
        qty = req['quantity']
        idx = req['sample_index']
        unit = LORENTZ_QUANTITIES[qty]
        tr = by_id[pid]
        if tr['status'] != 'ok':
            rows.append({'id': req['id'], 'type': 'trajectory_sample', 'particle_id': pid,
                         'quantity': qty, 'sample_index': idx, 'unit': unit,
                         'status': tr['status'], 'reason': tr.get('reason', 'trajectory_unavailable')})
            continue
        t = float(tr['time_s'][idx])
        if qty == 'position':
            val = list(tr['position_m'][idx])
        elif qty == 'velocity':
            val = list(tr['velocity_m_s'][idx])
        elif qty == 'speed':
            val = float(np.linalg.norm(np.asarray(tr['velocity_m_s'][idx], dtype=float)))
        elif qty == 'kinetic_energy':
            val = float(tr['kinetic_J'][idx])
        elif qty == 'potential_energy':
            val = float(tr['potential_J'][idx])
        else:
            val = float(tr['kinetic_J'][idx] + tr['potential_J'][idx])
        rows.append({'id': req['id'], 'type': 'trajectory_sample', 'particle_id': pid,
                     'quantity': qty, 'sample_index': idx, 'time_s': t, 'unit': unit,
                     'status': 'ok', 'value': val})
    return rows


def _presentation(data, revision):
    exact_keys(data, ('presentation_version', 'id', 'bounds_m'),
               ('replay_seconds', 'camera', 'entity_order'))
    if type(data['presentation_version']) is not int or data['presentation_version'] != 1:
        raise ValueError('only presentation_version 1 is supported')
    identifier(data['id'])
    order = data.get('entity_order', list(revision['entities']))
    if (not isinstance(order, list) or any(not isinstance(key, str) for key in order)
            or len(order) != len(set(order)) or set(order) != set(revision['entities'])):
        raise ValueError('display ordering must name each entity exactly once')
    for name in ('bounds_m', 'camera'):
        if name not in data:
            continue
        values = data[name]
        if not isinstance(values, list) or (name == 'camera' and any(not isinstance(r, list) for r in values)):
            raise ValueError('presentation coordinates must have the declared array shape')
        flat = [x for r in values for x in r] if name == 'camera' else values
        if not isinstance(values, list) or any(type(x) not in (int, float) for x in flat):
            raise ValueError('presentation coordinates must be finite JSON numbers')
        for value in flat:
            _number(value, 'presentation.' + name)
        a = np.asarray(values, dtype=float)
        if a.shape != ((3, 3) if name == 'camera' else (6,)) or not np.isfinite(a).all():
            raise ValueError('invalid display bounds or camera')
        if name == 'bounds_m' and np.any(a[::2] >= a[1::2]):
            raise ValueError('display bounds need min < max')
        if name == 'camera':
            try:
                with np.errstate(over='raise', invalid='raise', divide='raise'):
                    direction = a[1] - a[0]
                    direction_length = float(np.hypot.reduce(direction))
                    up_length = float(np.hypot.reduce(a[2]))
                    if (not np.isfinite(direction_length) or not np.isfinite(up_length)
                            or direction_length == 0 or up_length == 0):
                        raise ValueError('camera position, focal point and view-up must be resolved')
                    cross = np.cross(direction / direction_length, a[2] / up_length)
                    if not np.any(cross):
                        raise ValueError('camera view-up must not be parallel to the viewing direction')
            except FloatingPointError as exc:
                raise ValueError('camera geometry is outside finite numeric range') from exc
    speed = data.get('replay_seconds', 12.)
    _number(speed, 'replay_seconds', positive=True)


def lower(revision, investigation, analysis, presentation):
    """Named physical input -> unchanged observation packet + explicit index receipt."""
    validate_snapshot(revision)
    exact_keys(investigation, ('investigation_version', 'id', 'model_id', 'observations'))
    if type(investigation['investigation_version']) is not int or investigation['investigation_version'] != 1:
        raise ValueError('only investigation_version 1 is supported')
    identifier(investigation['id'])
    if investigation['model_id'] != revision['model_id']:
        raise RevisionError('wrong_model', 'investigation belongs to another physical model')
    kind = revision['kind']
    analysis_optional = ('duration_s', 'samples', 'checks', 'max_step_s') if kind == 'lorentz_motion' else ('duration_s', 'samples', 'checks')
    exact_keys(analysis, ('analysis_version', 'id', 'mode'), analysis_optional)
    if type(analysis['analysis_version']) is not int or analysis['analysis_version'] != 1:
        raise ValueError('only analysis_version 1 is supported')
    identifier(analysis['id'])
    mode = analysis['mode']
    if mode not in ('static', 'trajectory'):
        raise RevisionError('unsupported_analysis', 'only prescribed static probes and existing test trajectories are qualified')
    if kind in ('static_magnetic_field', 'static_electromagnetic_field') and mode != 'static':
        raise RevisionError('unsupported_analysis', f'{kind} models support only static probe/force analyses')
    if kind == 'lorentz_motion' and mode != 'trajectory':
        raise RevisionError('unsupported_analysis', 'lorentz_motion models support trajectory analyses; use static_magnetic_field for static probes')
    if mode == 'trajectory':
        if kind == 'lorentz_motion':
            exact_keys(analysis, ('analysis_version', 'id', 'mode', 'duration_s', 'samples', 'checks'), ('max_step_s',))
            if 'max_step_s' in analysis:
                _number(analysis['max_step_s'], 'max_step_s', positive=True)
        else:
            exact_keys(analysis, ('analysis_version', 'id', 'mode', 'duration_s', 'samples', 'checks'))
        exact_keys(analysis['checks'], ('position_atol_m', 'velocity_atol_m_s', 'rtol', 'max_normalized_energy_drift'))
        for key, value in analysis['checks'].items():
            _number(value, key, positive=True)
    elif set(analysis) != {'analysis_version', 'id', 'mode'}:
        raise ValueError('static analysis has no trajectory horizon, sampling or trajectory checks')
    _presentation(presentation, revision)
    requirements = revision['interpretation']['requirements']
    unsupported = [r for r in requirements if r not in REQUIREMENTS]
    if unsupported:
        raise RevisionError('unsupported_physics', f'unsupported declared physical requirements: {unsupported}')
    unknown = [x['description'] for x in revision['interpretation']['unresolved']
               if x['affects'] in ('all', mode)]
    for key, entity in revision['entities'].items():
        if entity['role'] == 'source' or mode == 'trajectory':
            unknown += [f'{key}.{p}' for p, origin in entity['provenance'].items() if origin['origin'] == 'unknown']
    if unknown:
        raise RevisionError('incomplete_physics', f'missing information required for this analysis: {unknown}')
    stale = [x for x in revision['stale_dependencies']
             if mode == 'trajectory' or revision['entities'][x['target_id']]['role'] == 'source']
    if stale:
        raise RevisionError('stale_computation', f'changed dependencies require new computation evidence: {stale}')
    source_map = {k: i for i, k in enumerate(revision['source_order'])}
    particle_map = {k: i for i, k in enumerate(revision['particle_order'])}
    requests = deepcopy(investigation['observations'])
    if not isinstance(requests, list) or not requests:
        raise ValueError('investigation observations must be a nonempty array')
    if kind in ('static_magnetic_field', 'static_electromagnetic_field'):
        return _lower_static_em(revision, requests, presentation, source_map, particle_map)
    if kind == 'lorentz_motion':
        seen_obs = set()
        samples = analysis['samples']
        if type(samples) is not int:
            raise ValueError('samples must be an integer')
        for request in requests:
            if not isinstance(request, dict):
                raise ValueError('observation must be an object')
            if 'particle_index' in request:
                raise RevisionError('positional_reference', 'new investigations must address physical particle_id, not array indices')
            exact_keys(request, ('id', 'type', 'particle_id', 'quantity', 'sample_index'))
            if request['type'] != 'trajectory_sample':
                raise RevisionError('unsupported_analysis', 'lorentz_motion investigations support trajectory_sample observations')
            oid = identifier(request['id'])
            if oid in seen_obs:
                raise ValueError(f'duplicate observation id: {oid}')
            seen_obs.add(oid)
            pid = request['particle_id']
            if not isinstance(pid, str) or pid not in particle_map:
                raise RevisionError('wrong_role', 'missing or wrong-role named particle reference')
            if request['quantity'] not in LORENTZ_QUANTITIES:
                raise ValueError(f'unsupported lorentz trajectory quantity: {request["quantity"]}')
            sidx = request['sample_index']
            if type(sidx) is not int or not 0 <= sidx < samples:
                raise ValueError('sample_index must be an integer within 0..samples-1')
        time_spec = {
            'duration_s': analysis['duration_s'],
            'samples': samples,
            'rtol': analysis['checks']['rtol'],
            'position_atol_m': analysis['checks']['position_atol_m'],
            'velocity_atol_m_s': analysis['checks']['velocity_atol_m_s'],
        }
        if 'max_step_s' in analysis:
            time_spec['max_step_s'] = analysis['max_step_s']
        packet = lorentz_packet_data(revision, time_spec)
        from .lorentz_dynamics import validate_model as validate_lorentz_model
        validate_lorentz_model(packet)
        magnetic_map = {s['id']: i for i, s in enumerate(packet['magnetic_sources'])}
        electric_map = {s['id']: i for i, s in enumerate(packet['electric_sources'])}
        return packet, {'sources': {'magnetic_sources': magnetic_map, 'electric_sources': electric_map},
                        'revision_source_order': source_map,
                        'particles': particle_map,
                        'world_coordinate_probes': True, 'physical_time_origin_s': 0.,
                        'plan': 'rebuild_existing_source_assembly; fresh requested calculations',
                        'analysis_mode': mode, 'cached_cross_revision_results': False}
    for request in requests:
        if not isinstance(request, dict):
            raise ValueError('observation must be an object')
        if 'particle_index' in request:
            raise RevisionError('positional_reference', 'new investigations must address physical particle_id, not array indices')
        if request.get('type') in ('trajectory_sample', 'trajectory_event'):
            if mode != 'trajectory':
                raise RevisionError('unsupported_analysis', 'trajectory requests require a trajectory analysis')
            key = request.pop('particle_id', None)
            if not isinstance(key, str) or key not in particle_map:
                raise RevisionError('wrong_role', 'missing or wrong-role named particle reference')
            request['particle_index'] = particle_map[key]
        elif 'particle_id' in request:
            raise RevisionError('wrong_role', 'static world-coordinate observations do not bind a particle')
    packet = {'observation_schema_version': 1,
              'scene': scene_data(revision, duration_s=analysis.get('duration_s', 1.),
                    samples=analysis.get('samples', 2), bounds_m=presentation['bounds_m']),
              'observations': requests}
    packet_from_dict(packet)
    return packet, {'sources': source_map, 'particles': particle_map,
                    'world_coordinate_probes': True, 'physical_time_origin_s': 0.,
                    'plan': 'rebuild_existing_source_assembly; fresh requested calculations',
                    'analysis_mode': mode, 'cached_cross_revision_results': False}

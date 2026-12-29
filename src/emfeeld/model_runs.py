"""Named investigations of immutable model revisions; legacy physics stays authoritative.

python -m emfeeld.model_runs --help
Runtime dependency: Teaching Study V1 capture/presentation adapter, not a new solver.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import replace
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace
import zipfile

import numpy as np
from .output_safety import protect_saved_evidence

from . import study
from .model_revisions import (ModelStore, RevisionError, REQUIREMENTS, decode,
    electromagnetic_packet_data, encode, exact_keys, identifier, identity,
    lorentz_packet_data, magnetic_packet_data, put, scene_data, sha256, text,
    validate_snapshot, wire_force_packet_data, _electric_source_records)
from .observations import packet_from_dict, run_packet, _number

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
            or report.get('report_version') != version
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
            or report.get('observation_result_version') != 1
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
        if name not in data: continue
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


def _inventory(path):
    return {p.relative_to(path).as_posix(): sha256(p.read_bytes())
            for p in sorted(path.rglob('*')) if p.is_file() and p != path/'integrity.json'}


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
    output = Path(output); output.mkdir(parents=True, exist_ok=False)
    for name, b in raw.items(): put(output/name, b)
    run = {'run_id': run_id, 'reference': reference, 'root_reference': store.info['root'],
           'input_sha256': {name: sha256(b) for name, b in raw.items()},
           'implementation_sha256': {p.name: sha256(p.read_bytes()) for p in sorted(Path(__file__).parent.glob('*.py'))},
           'status': 'pending', 'qualification': 'not independent review; interpretation requires human assessment'}
    put(output/'run.json', encode(run))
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
        put(output/'mapping.json', encode(mapping))
        native_dir = output/'native'; native_dir.mkdir()
        if revision['kind'] in ('static_magnetic_field', 'static_electromagnetic_field'):
            from .magnetic_probes import evaluate as evaluate_magnetic
            if 'native_packets' not in mapping:
                packet_bytes = encode(packet)
                put(native_dir/'packet.json', packet_bytes)
                report = evaluate_magnetic(packet_bytes)
                put(native_dir/'result.json', encode(report))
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
                    put(native_dir/pfile, pkt_bytes)
                    packet_hashes[pfile] = sha256(pkt_bytes)
                    if entry['evaluator'] == 'magnetic_probes':
                        rep = evaluate_magnetic(pkt_bytes)
                    else:
                        rep = run_packet(pkt)
                    put(native_dir/rfile, encode(rep))
                    reports_by_slot[slot] = rep
                obs_rows = _extract_static_em_observations(mapping, reports_by_slot)
                put(native_dir/'observations.json', encode({'packet_sha256': packet_hashes, 'results': obs_rows}))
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
            put(native_dir/'packet.json', packet_bytes)
            report = evaluate_lorentz(packet_bytes)
            put(native_dir/'result.json', encode(report))
            obs_rows = _extract_lorentz_observations(report, inv)
            put(native_dir/'observations.json', encode({'input_sha256': report['input_sha256'], 'results': obs_rows}))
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
                put(native_dir/'packet.json', encode(packet)); put(native_dir/'result.json', encode(report))
                result = {'request_statuses': {r['id']: r['status'] for r in report['results']},
                          'render_ready': False, 'numerical_checks_passed': True,
                          'verification_scope': 'native analytic evaluation; no independent per-run reference implied'}
            result['unfulfilled_requests'] = {
                r['id']: r['status'] if r['status'] != 'ok' else 'reference_mismatch'
                for r in report['results'] if r['status'] != 'ok' or r.get('check', {}).get('passed') is False}
            complete = not result['unfulfilled_requests'] and result['numerical_checks_passed']
        summary.update(result, status='complete' if complete else 'partial', execution_complete=complete,
                       mode=analysis['mode'], plan=mapping['plan'])
    put(output/'summary.json', encode(summary))
    put(output/'integrity.json', encode({'files': _inventory(output)}))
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
    report_path = output.parent / (output.name+'.REPORT.md')
    # Avoid accidental overwrite when a different output name shares an existing report.
    if not report_path.exists(): put(report_path, ('\n'.join(lines)+'\n').encode())
    return summary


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


def inspect_run(output, *, expected_reference=None):
    """Verify saved bindings and re-lower data only; never integrates or uses latest."""
    output = Path(output)
    recorded = decode((output/'integrity.json').read_bytes())
    if recorded.get('files') != _inventory(output):
        raise RevisionError('run_integrity', 'run file inventory or exact bytes changed')
    run = decode((output/'run.json').read_bytes())
    for name, digest in run['input_sha256'].items():
        if sha256((output/name).read_bytes()) != digest:
            raise RevisionError('run_integrity', 'captured input changed')
    raw = (output/'revision.json').read_bytes(); revision = decode(raw)
    if identity(revision, raw) != run['reference']:
        raise RevisionError('wrong_revision', 'run is not bound to the recorded model revision')
    if expected_reference is not None and run['reference'] != expected_reference:
        raise RevisionError('wrong_revision', 'requested revision differs from the recorded run')
    if decode((output/'reference.json').read_bytes()) != run['reference']:
        raise RevisionError('wrong_revision', 'run reference and captured reference disagree')
    summary = decode((output/'summary.json').read_bytes())
    if summary['status'] == 'rejected':
        return run, revision, summary, None
    inv = decode((output/'investigation.json').read_bytes())
    analysis = decode((output/'analysis.json').read_bytes())
    packet, mapping = lower(revision, inv,
                            analysis, decode((output/'presentation.json').read_bytes()))
    if not _exact_json_equal(mapping, decode((output/'mapping.json').read_bytes())):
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
            pkt_raw = (output/'native'/pfile).read_bytes()
            if not _exact_json_equal(pkt, decode(pkt_raw)):
                raise RevisionError('wrong_revision', f'native packet {pfile} belongs to another revision')
            packet_hashes[pfile] = sha256(pkt_raw)
            rep = decode((output/'native'/rfile).read_bytes())
            if entry['evaluator'] == 'magnetic_probes':
                _verify_magnetic_probes_report(pkt, pkt_raw, rep)
            else:
                _verify_electric_field_report(pkt, rep)
            reports_by_slot[slot] = rep
        obs_rows = _extract_static_em_observations(mapping, reports_by_slot)
        expected_obs = {'packet_sha256': packet_hashes, 'results': obs_rows}
        recorded_obs = decode((output/'native/observations.json').read_bytes())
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
    packet_raw = (output/'native/packet.json').read_bytes()
    if not _exact_json_equal(packet, decode(packet_raw)):
        raise RevisionError('wrong_revision', 'native input or physical ID mapping belongs to another revision')
    report = decode((output/'native/result.json').read_bytes())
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
            recorded_obs = decode((output/'native/observations.json').read_bytes())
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
            checks_rec = decode((output/'native/checks.json').read_bytes())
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
    a, ar, asum, av = inspect_run(left); b, br, bsum, bv = inspect_run(right)
    if a['root_reference'] != b['root_reference']:
        raise RevisionError('incompatible_models', 'comparisons require the same root model lineage')
    ai = decode((Path(left)/'investigation.json').read_bytes())
    bi = decode((Path(right)/'investigation.json').read_bytes())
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
        left_obs = decode((Path(left)/'native/observations.json').read_bytes()) if av is not None else {}
        right_obs = decode((Path(right)/'native/observations.json').read_bytes()) if bv is not None else {}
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
    run, revision, summary, report = inspect_run(output)
    if not summary.get('render_ready'):
        raise RevisionError('preview_unavailable', 'this run has no complete checked trajectories; static measurements remain available')
    presentation = decode(Path(presentation_path).read_bytes()) if presentation_path else decode((Path(output)/'presentation.json').read_bytes())
    _presentation(presentation, revision)
    if revision['kind'] == 'lorentz_motion':
        from .lorentz_presentation import prepare_from_report
        from .lorentz_view import render_lorentz_pyvista
        pres_data = prepare_from_report(
            report,
            source_model_raw=(Path(output)/'native/packet.json').read_bytes(),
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
        plot = render_lorentz_pyvista(pres_data, off_screen=dest is not None,
                                      replay_seconds=presentation.get('replay_seconds', 12.))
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
                plot.screenshot(str(dest/'frame.png'))
                put(dest/'presentation.json', encode({
                    'run_id': run['run_id'], 'reference': run['reference'],
                    'run_integrity_sha256': sha256((Path(output)/'integrity.json').read_bytes()),
                    'settings': presentation, 'sample_index': sample_index, 'time_s': time_val,
                    'frame_sha256': sha256((dest/'frame.png').read_bytes()),
                    'meaning': 'Recorded sample; no reintegration or interpolation; not teacher acceptance.',
                }))
        finally:
            plot.close()
        return
    from .viewer import make_plotter
    scene, trajectories = study.load_recorded(Path(output)/'native')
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
    label = (f'Model: {revision["model_id"]}\nRevision: {revision["revision_id"]}'
             f'\nRun: {run["run_id"]} | ' +
             ('static field; no dynamics' if summary.get('mode') == 'static' else 'captured trajectory'))
    plot = make_plotter(replace(scene, title=label), recorded=trajectories,
                        off_screen=dest is not None, replay_seconds=presentation.get('replay_seconds', 12.))
    try:
        title_actor = plot.actors['title']
        title_actor.SetMaximumFontSize(16)
        title_actor.SetMinimumFontSize(16)
        if 'camera' in presentation: plot.camera_position = presentation['camera']
        if dest is None:
            plot.show()
        else:
            plot.show(auto_close=False)
            time = float(np.linspace(0, scene.duration_s, scene.samples)[sample_index])
            if trajectories: plot._emfeeld_playback.seek(time)
            plot.screenshot(str(dest/'frame.png'))
            put(dest/'presentation.json', encode({'run_id': run['run_id'], 'reference': run['reference'],
                'run_integrity_sha256': sha256((Path(output)/'integrity.json').read_bytes()),
                'settings': presentation, 'sample_index': sample_index, 'time_s': time if trajectories else None,
                'frame_sha256': sha256((dest/'frame.png').read_bytes()),
                'meaning': 'Recorded sample; no reintegration or interpolation; not teacher acceptance.'}))
    finally:
        plot.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('import'); p.add_argument('source'); p.add_argument('--assignment', required=True); p.add_argument('--store', required=True)
    p = sub.add_parser('reference'); p.add_argument('revision_id'); p.add_argument('--store', required=True)
    p = sub.add_parser('revise'); p.add_argument('proposal'); p.add_argument('--store', required=True)
    p = sub.add_parser('run'); p.add_argument('reference'); p.add_argument('--store', required=True)
    for name in ('investigation', 'analysis', 'presentation', 'output', 'run-id'): p.add_argument('--'+name, required=True)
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

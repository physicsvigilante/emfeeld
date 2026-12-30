"""Generate a versioned authoring catalogue from shared parser keys and adapters.

This is discovery data, not a second validator or a natural-language solver.
Use the runtime packet validator after authoring. No physics is evaluated here.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import tempfile
from .output_safety import protect_saved_evidence

from .fields import KINDS
from .scene import REGISTRY, SCENE_REQUIRED, SCENE_OPTIONAL, source_keys, source_from_dict
from .observations import TYPES, ID_PATTERN
from .magnetic_probes import SOURCE_TYPES as MAGNETIC_SOURCE_TYPES
from .model_revisions import (INTENTS,
                              LORENTZ_ELECTRIC_SOURCE_TYPES,
                              MAGNETIC_SOURCE_TYPES as NAMED_MAGNETIC_SOURCE_TYPES,
                              ORIGINS,
                              REQUIREMENTS,
                              STATIC_ELECTRIC_SOURCE_TYPES,
                              allowed_property_edits)
from .sweeps import SUPPORTED_KINDS as SWEEP_SUPPORTED_KINDS
from .explore import (
    CONDUCTOR_KINDS as EXPLORE_CONDUCTOR_KINDS,
    CONDUCTOR_REQUIREMENTS as EXPLORE_CONDUCTOR_REQUIREMENTS,
    EXPLORE_VERSION,
    NAMED_MODEL_KINDS as EXPLORE_NAMED_MODEL_KINDS,
    _ALLOWED_SWEEP_INTENTS as EXPLORE_SWEEP_INTENTS,
    _ALLOWED_SWEEP_ORIGINS as EXPLORE_SWEEP_ORIGINS,
    _REPLACE_PROPERTY_CATEGORIES as EXPLORE_REPLACE_CATEGORIES,
    _TOP_LEVEL_ORIGINS as EXPLORE_TOP_LEVEL_ORIGINS,
    _VARIANT_OPERATIONS as EXPLORE_VARIANT_OPERATIONS,
)
from .trajectory_samples import QUANTITIES, SOLVER_SETTINGS
from .plane_events import DIRECTIONS
from .radial_events import DIRECTIONS as RADIAL_DIRECTIONS
from .turning_events import EXTREMA, TurningCondition
from .rest_turning_events import POLICY
from .event_core import UNITS

# Observation enums come from adapters; structural descriptions below are tested
# against runtime validation (required/unknown fields, selectors and units).
# They do not replace that validator or modify its established behaviour.
SAMPLE_REQUIRED = ("id", "type", "particle_index", "quantity")
SAMPLE_OPTIONAL = ("sample_index", "time_s", "time_selection", "max_time_error_s", "expectation")
EVENT_REQUIRED = {
    "plane": ("id", "type", "particle_index", "condition", "occurrence", "max_step_s", "min_normal_speed_m_s", "accuracy"),
    "radial": ("id", "type", "particle_index", "condition", "occurrence", "max_step_s", "min_radial_speed_m_s", "accuracy"),
    "radial_turning": ("id", "type", "particle_index", "condition", "occurrence", "max_step_s", "min_distance_m", "min_radial_acceleration_m_s2", "accuracy"),
}
CONDITION_REQUIRED = {
    "plane": ("type", "point_m", "normal", "direction"),
    "radial": ("type", "center_m", "radius_m", "direction"),
    "radial_turning": ("type", "center_m", "extremum"),
}
EVENT_ACCURACY_KEYS = ("time_atol_s", "position_atol_m", "velocity_atol_m_s", "rtol")
TURNING_ACCURACY_KEYS = ("time_atol_s", "position_atol_m", "velocity_atol_m_s", "radial_speed_atol_m_s", "rtol")


def static_request_keys(kind, typ):
    position = ("from_m", "to_m") if typ == "potential_difference" else ("position_m",)
    coupling = (("test_charge_C" if kind == "electric" else "test_mass_kg"),) if typ == "force" else ()
    return ("id", "type", *position, *coupling)


_UNITS = {
    'charge_C': 'C', 'mass_kg': 'kg', 'radius_m': 'm', 'center_m': 'm', 'origin_m': 'm',
    'direction': '1', 'normal': '1', 'reference_radius_m': 'm',
    'charge_per_m_C_m': 'C/m', 'mass_per_m_kg_m': 'kg/m',
    'charge_per_m2_C_m2': 'C/m^2', 'mass_per_m2_kg_m2': 'kg/m^2',
    'field_N_C': 'N/C', 'field_m_s2': 'm/s^2',
}
_VECTOR_KEYS = ('center_m', 'origin_m', 'normal', 'direction', 'field_N_C', 'field_m_s2')
_GEOMETRY_DEFAULTS = {'center_m': [0, 0, 0], 'origin_m': [0, 0, 0],
                      'direction': [0, 0, 1], 'normal': [0, 0, 1]}
_SOURCE_MEANING = {
    'point': 'Fixed point source; centre is singular for nonzero strength.',
    'solid_sphere': 'Prescribed uniform volume density, penetrable; not a polarizable conductor or collision surface.',
    'shell': 'Prescribed uniform infinitesimally thin shell; potential continuous, field undefined at shell surface.',
    'line': 'Prescribed infinite uniform line; axis is singular for nonzero strength.',
    'plane': 'Prescribed infinite uniform sheet; potential continuous, field undefined on the sheet.',
    'uniform': 'Prescribed constant vector field; no localized source geometry.',
}
_REFERENCE = {
    'point': 'zero at infinity', 'solid_sphere': 'zero at infinity', 'shell': 'zero at infinity',
    'line': 'zero at the explicitly supplied finite reference_radius_m',
    'plane': 'zero on the plane', 'uniform': 'zero at origin_m',
}


def _source(kind, typ):
    required, optional = source_keys(kind, typ)
    params = {}
    for key in (*required, *optional):
        if key == 'type':
            continue
        item = {'unit': _UNITS[key], 'shape': [3] if key in _VECTOR_KEYS else []}
        if key in _VECTOR_KEYS:
            item['constraint'] = 'three finite JSON numbers'
            if key in ('normal', 'direction'):
                item['constraint'] += '; nonzero representable length, normalized by the source'
        else:
            item['constraint'] = ('finite and strictly positive' if key in ('radius_m', 'reference_radius_m')
                                  else 'finite and nonnegative' if kind == 'gravity' else 'finite, signed or zero')
        if key in optional:
            item['default'] = list(_GEOMETRY_DEFAULTS[key])
        params[key] = item
    example = {'type': typ}
    for key in required:
        if key == 'type':
            continue
        example[key] = ([0, 0, 1] if key in _VECTOR_KEYS else
                        1.0 if key in ('radius_m', 'reference_radius_m') else
                        1e-9 if kind == 'electric' else 1e6)
    # Construction only: query the actual adapter flag, never evaluate a field.
    model = source_from_dict(kind, example)
    return {'required': list(required), 'optional': list(optional), 'parameters': params,
            'semantics': _SOURCE_MEANING[typ], 'potential_reference': _REFERENCE[typ],
            'trajectory_supported': bool(model.trajectory_safe),
            'motion_caveat': ('Only away from physical singularities; convergence is not certified globally.'
                             if model.trajectory_safe else
                             'Any composition containing this source rejects trajectories, including zero strength.'),
            'example_source': example}


def _static(kind, typ):
    required = static_request_keys(kind, typ)
    request = {'id': typ+'_probe', 'type': typ}
    if typ == 'potential_difference':
        request.update(from_m=[2, 0, 0], to_m=[3, 0, 0])
    else:
        request['position_m'] = [2, 0, 0]
    if typ == 'force':
        request['test_charge_C' if kind == 'electric' else 'test_mass_kg'] = 1e-6 if kind == 'electric' else 1
    vector = typ in ('field', 'force')
    return {'required': list(required), 'optional': ['expectation'],
            'coordinate_shape': [3], 'coordinate_unit': 'm',
            'result_shape': [3] if vector else [],
            'result_unit': ('N' if typ == 'force' else
                            ('N/C' if kind == 'electric' else 'm/s^2') if typ == 'field' else
                            ('V' if kind == 'electric' else 'J/kg')),
            'semantics': ('potential(to_m) - potential(from_m)' if typ == 'potential_difference' else
                          'independent test force: qE or mg; no feedback/self-force' if typ == 'force' else
                          'analytic source evaluation'),
            'coupling_rule': ('test_mass_kg > 0; test_charge_C may be signed or zero' if typ == 'force' else None),
            'example_request': request}


def _event(typ):
    keys = TURNING_ACCURACY_KEYS if typ == 'radial_turning' else EVENT_ACCURACY_KEYS
    request = {'id': typ+'_measurement', 'type': 'trajectory_event', 'particle_index': 0,
               'condition': {'type': typ}, 'occurrence': 'first', 'max_step_s': 0.01,
               'accuracy': {k: 1e-6 if k != 'rtol' else 1e-7 for k in keys}}
    if typ == 'plane':
        request['condition'].update(point_m=[1, 0, 0], normal=[1, 0, 0], direction='negative')
        request['min_normal_speed_m_s'] = 1e-6
        options = {'direction': list(DIRECTIONS)}
    elif typ == 'radial':
        request['condition'].update(center_m=[0, 0, 0], radius_m=1, direction='inward')
        request['min_radial_speed_m_s'] = 1e-6
        options = {'direction': list(RADIAL_DIRECTIONS)}
    else:
        request['condition'].update(center_m=[0, 0, 0], extremum='minimum')
        request.update(min_distance_m=1e-7, min_radial_acceleration_m_s2=1e-6)
        options = {'extremum': list(EXTREMA)}
    result = {
        'required': list(EVENT_REQUIRED[typ]),
        'optional': ['initial_policy'] if typ == 'radial_turning' else [],
        'condition_required': list(CONDITION_REQUIRED[typ]), 'condition_options': options,
        'accuracy_required': list(keys),
        'accuracy_constraints': 'absolute tolerances strictly positive in named SI units; rtol >= 0',
        'accuracy_meaning': 'Agreement between two native runs, not solver settings or a certified error bound.',
        'max_step_s': 'duration_s/10000 <= max_step_s <= duration_s; max_step_s/2 must be positive and representable',
        'measurement_thresholds': 'strictly positive SI values; reject unresolved results, never soften forces',
        'occurrence': 'first detected qualifying positive-time event, not proven mathematically first',
        'initial_policy_default': ('reject initial radial stationarity, centre or unresolved geometry'
                                   if typ == 'radial_turning' else
                                   'reject launch on or numerically unresolved relative to the observation surface'),
        'example_request': request,
    }
    if typ == 'radial_turning':
        result['rest_launch_option'] = {
            'initial_policy': POLICY,
            'requires': ['exactly zero initial velocity', 'resolved nonzero initial distance',
                         'resolved nonzero initial radial acceleration'],
            'excludes': 'Only the launch root, algebraically; no altered initial state or skipped time interval.',
            'limits': 'No nonzero-speed apsidal starts, equilibrium starts, centre roots or degenerate extrema.',
        }
    return result


def _admitted_sweep_properties(kind: str) -> dict:
    """Implementation-bound map of admitted single-property sweep categories/properties."""
    def _filter(allowed: dict[str, set[str]], valid_keys: set[str]) -> dict[str, list[str]]:
        return {
            cat: sorted(props & valid_keys)
            for cat, props in sorted(allowed.items())
            if props & valid_keys
        }

    if kind == 'static_magnetic_field':
        return {
            'source': {
                stype: _filter(
                    allowed_property_edits(kind, 'source', stype),
                    set(MAGNETIC_SOURCE_TYPES[stype][1]),
                )
                for stype in sorted(NAMED_MAGNETIC_SOURCE_TYPES)
            }
        }
    if kind == 'static_electromagnetic_field':
        magnetic_sources = {
            stype: _filter(
                allowed_property_edits(kind, 'source', stype),
                set(MAGNETIC_SOURCE_TYPES[stype][1]),
            )
            for stype in sorted(NAMED_MAGNETIC_SOURCE_TYPES)
        }
        electric_sources = {}
        for stype in sorted(STATIC_ELECTRIC_SOURCE_TYPES):
            req, opt = source_keys('electric', stype)
            electric_sources[stype] = _filter(
                allowed_property_edits(kind, 'source', stype),
                (set(req) | set(opt)) - {'type'},
            )
        return {
            'magnetic_source': magnetic_sources,
            'electric_source': electric_sources,
        }
    if kind == 'lorentz_motion':
        magnetic_sources = {
            stype: _filter(
                allowed_property_edits(kind, 'source', stype),
                set(MAGNETIC_SOURCE_TYPES[stype][1]),
            )
            for stype in sorted(NAMED_MAGNETIC_SOURCE_TYPES)
        }
        electric_sources = {}
        for stype in sorted(LORENTZ_ELECTRIC_SOURCE_TYPES):
            req, opt = source_keys('electric', stype)
            electric_sources[stype] = _filter(
                allowed_property_edits(kind, 'source', stype),
                (set(req) | set(opt)) - {'type'},
            )
        return {
            'magnetic_source': magnetic_sources,
            'electric_source': electric_sources,
            'particle': _filter(
                allowed_property_edits(kind, 'particle'),
                {'mass_kg', 'charge_C', 'position_m', 'velocity_m_s'},
            ),
        }
    raise ValueError(f'unsupported sweep capability summary kind: {kind}')


def get_capabilities() -> dict:
    """Return a fresh, JSON-serializable discovery document. Never run a simulation."""
    source_types = (*REGISTRY, 'uniform')
    return {
        'catalogue_version': 1,
        'format': 'emfeeld.capability_catalogue; descriptive discovery data, not JSON Schema',
        'authority': 'Runtime validation is authoritative. Source keys and observation enums are shared; observation structures and restrictions are checked against it by tests.',
        'commands': {
            'magnetic_field': 'python -m emfeeld magnetic-field MODEL.json [--output NEW_REPORT.json]',
            'lorentz_motion': 'python -m emfeeld lorentz-motion MODEL.json [--output NEW_REPORT.json]',
            'lorentz_view': 'python -m emfeeld.lorentz_view REPORT_OR_MODEL.json [--model MODEL.json] [--screenshot NEW.png]',
            'grounded_plane': 'python -m emfeeld grounded-plane MODEL.json [--output NEW_REPORT.json]',
            'conducting_sphere': 'python -m emfeeld conducting-sphere MODEL.json [--output NEW_REPORT.json]',
            'conducting_cavity': 'python -m emfeeld conducting-cavity MODEL.json [--output NEW_REPORT.json]',
            'catalogue': 'python -m emfeeld capabilities',
            'save_catalogue': 'python -m emfeeld capabilities --output capabilities.json',
            'validate_packet': 'python -m emfeeld.observations PACKET.json --validate-only',
            'execute_packet': 'python -m emfeeld.observations PACKET.json --output RESULT.json',
            'view_scene': 'python -m emfeeld view TARGET [--screenshot PNG] [--sample-index N]',
            'view_packet_note': 'Accepts scene JSON, observation packet JSON (validated before display), lorentz_motion model/report JSON, and sealed render-ready model_runs or explore directories (recorded views never re-solve).',
            'verify': 'python tools/replay_packets.py MANIFEST.json --output NEW_OUTPUT_DIRECTORY',
        },
        'static_magnetic_field': {
            'model_version': 1, 'required': ['model_version', 'kind', 'sources', 'probes'],
            'version_4': {'kind': 'static_magnetic_field',
                          'required': ['model_version', 'kind', 'sources', 'wire_force_observations'],
                          'wire_force_observation': ['id', 'wire_id', 'axis_distance_m'],
                          'quantity': 'instantaneous local magnetic force per unit length in N/m on a named prescribed straight wire, excluding only its own field by source id',
                          'units': 'N/m',
                          'example': 'examples/magnetic/parallel_wires_force.json'},
            'version_3': {'kind': 'static_electromagnetic_field',
                          'additional_required_over_v2': ['electric_sources'],
                          'electric_source_types': list(source_types),
                          'electric_units': 'N/C', 'magnetic_units': 'T', 'force_units': 'N',
                          'example': 'examples/magnetic/velocity_selector.json'},
            'version_2': {'additional_required': ['force_observations'],
                          'force_observation': ['id', 'probe_id', 'charge_C', 'velocity_m_s'],
                          'quantity': 'instantaneous magnetic force in N at the referenced field probe',
                          'example': 'examples/magnetic/test_charge_force.json'},
            'sources': {kind: ['id', 'type', *keys] for kind, (_, keys) in MAGNETIC_SOURCE_TYPES.items()},
            'finite_segment_note': 'A single finite_straight_wire_segment gives one straight filament Biot-Savart contribution; compose segments into a closed loop for steady DC current continuity.',
            'circular_loop_note': 'circular_current_loop computes the exact analytic off-axis and on-axis Biot-Savart field of an ideal thin circular filament (right-hand rule around normal) via high-precision elliptic integrals.',
            'probe': ['id', 'position_m'], 'positions': 'world Cartesian metres',
            'output': 'per-source and total magnetic field vectors in tesla; unavailable totals are null',
            'example': 'examples/magnetic/two_wires.json',
            'square_loop_example': 'examples/magnetic/square_loop_field.json',
            'helmholtz_example': 'examples/magnetic/helmholtz_coils_field.json',
        },
        'lorentz_motion': {
            'model_version': 1,
            'kind': 'lorentz_motion',
            'required': ['model_version', 'kind', 'magnetic_sources', 'electric_sources', 'particles', 'time'],
            'magnetic_sources': {kind: ['id', 'type', *keys] for kind, (_, keys) in MAGNETIC_SOURCE_TYPES.items()},
            'electric_sources': 'required (possibly empty) array of trajectory-safe electric sources (shell/plane refused)',
            'particle': ['id', 'mass_kg', 'charge_C', 'position_m', 'velocity_m_s'],
            'time_required': ['duration_s', 'samples'],
            'time_optional': ['rtol', 'position_atol_m', 'velocity_atol_m_s', 'max_step_s'],
            'solver': 'SciPy DOP853; nonrelativistic d2r/dt2 = (q/m)(E + v x B); static B does zero work',
            'boundaries': 'fixed prescribed vacuum sources; no backreaction, radiation, relativistic dynamics, collisions or particle-particle forces',
            'example': 'examples/magnetic/crossed_field_trajectories.json',
        },
        'grounded_conducting_plane': {
            'model_version': 1,
            'kind': 'grounded_conducting_plane',
            'required': ['model_version', 'kind', 'plane', 'free_charges'],
            'optional': ['probes', 'surface_probes', 'charge_force_observations'],
            'plane': ['origin_m', 'normal'],
            'free_charge': ['id', 'position_m', 'charge_C'],
            'probe': ['id', 'position_m'],
            'surface_probe': ['id', 'position_m'],
            'charge_force_observation': ['id', 'charge_id'],
            'physics': 'exact method-of-images superposition for arbitrary free point charges in the physical vacuum half-space (s > 0) above an infinite grounded conducting plane (V = 0); E = 0 and V = 0 inside the conductor (s < 0); images are mathematical only, never physical charges',
            'quantities': 'E_N_C, V_V, surface sigma_C_per_m2 and E_vacuum_side_N_C, total_induced_charge_C, induced/other/total charge forces in N, and half-space system_interaction_energy in J',
            'example': 'examples/conductors/grounded_plane_charges.json',
        },
        'conducting_sphere': {
            'model_version': 1,
            'kind': 'conducting_sphere',
            'required': ['model_version', 'kind', 'sphere', 'free_charges'],
            'optional': ['probes', 'surface_probes', 'charge_force_observations'],
            'sphere_required': ['center_m', 'radius_m', 'boundary'],
            'sphere_boundaries': ['grounded', 'isolated_neutral', 'isolated_charged'],
            'sphere_optional': ['net_charge_C (required iff boundary is isolated_charged; forbidden otherwise)'],
            'free_charge': ['id', 'position_m', 'charge_C'],
            'probe': ['id', 'position_m'],
            'surface_probe': ['id', 'position_m'],
            'charge_force_observation': ['id', 'charge_id'],
            'physics': 'exact Kelvin method-of-images superposition for arbitrary static free point charges strictly outside an ideal conducting sphere (r > R), distinguishing grounded (V = 0), isolated_neutral (Q_net = 0), and isolated_charged (prescribed Q_net) boundary conditions; E = 0 and V = V_sphere inside the conductor (r < R); images are mathematical only, never physical charges',
            'quantities': 'sphere_potential_V, total_surface_charge_C, isolated_sphere_self_energy_J, E_N_C, V_V, surface sigma_C_per_m2 and E_vacuum_side_N_C, conductor/other/total charge forces in N, and system_interaction_energy in J',
            'example': 'examples/conductors/conducting_sphere_charges.json',
        },
        'conducting_cavity': {
            'model_version': 1,
            'kind': 'conducting_cavity',
            'required': ['model_version', 'kind', 'cavity', 'free_charges'],
            'optional': ['probes', 'surface_probes', 'charge_force_observations'],
            'cavity_required': ['center_m', 'inner_radius_m', 'outer_radius_m', 'boundary'],
            'cavity_boundaries': ['grounded', 'isolated_neutral', 'isolated_charged'],
            'cavity_optional': ['net_conductor_charge_C (required iff boundary is isolated_charged; forbidden otherwise)'],
            'free_charge': ['id', 'position_m', 'charge_C'],
            'probe': ['id', 'position_m'],
            'surface_probe': ['id', 'surface (inner|outer)', 'position_m'],
            'charge_force_observation': ['id', 'charge_id'],
            'physics': 'exact Kelvin exterior method-of-images superposition for arbitrary static free point charges strictly inside a concentric spherical conducting cavity (r < R_in, no external free charges), distinguishing grounded (V = 0, complete shielding), isolated_neutral (net_conductor_charge_C = 0), and isolated_charged (prescribed net_conductor_charge_C); E = 0 and V = V_conductor inside the metal wall (R_in < r < R_out); images are mathematical only',
            'quantities': 'conductor_potential_V, inner_surface_charge_C, outer_surface_charge_C, outer_field_energy_J, E_N_C, V_V, inner/outer surface sigma_C_per_m2 and E_vacuum_side_N_C, conductor/other/total charge forces in N, and cavity_interaction_energy in J',
            'example': 'examples/conductors/conducting_cavity_charges.json',
        },
        'named_model_workflow': {
            'commands': [
                'python -m emfeeld model import SOURCE.json --assignment IDS.json --store STORE',
                'python -m emfeeld model reference REVISION_ID --store STORE',
                'python -m emfeeld model revise PROPOSAL.json --store STORE',
                'python -m emfeeld model run REFERENCE.json --store STORE --investigation INV.json --analysis ANALYSIS.json --presentation VIEW.json --run-id ID --output DIR',
                'python -m emfeeld model apply PROPOSAL.json --store STORE --using SEALED_RUN --output DIR [--view|--render]',
                'python -m emfeeld model compare LEFT_RUN RIGHT_RUN',
                'python -m emfeeld model view SEALED_RUN [--sample-index N] [--output DIR]',
                'python -m emfeeld.sweeps run SPEC.json --store STORE --using SEALED_RUN --output NEW_DIR',
                'python -m emfeeld.sweeps inspect SWEEP_DIR',
            ],
            'supported_kinds': ['electric', 'gravity', 'static_magnetic_field', 'static_electromagnetic_field', 'lorentz_motion'],
            'model_apply_proposals': 'supports proposal_version 1, 2, and 3 across all supported kinds',
            'static_magnetic_field': {
                'import_version': 1,
                'supported_source_model_versions': [1, 2, 4],
                'analysis_modes': ['static'],
                'observations': ['magnetic_field', 'magnetic_force', 'wire_force_per_length'],
                'revisions': 'V1 property edits (current_A, radius_m, center_m, axis_direction, start_m, end_m, normal, B_T, wire origin_m), V2 add_source/remove_source, V3 atomic edits',
                'sweeps': _admitted_sweep_properties('static_magnetic_field'),
                'recorded_preview': False,
            },
            'static_electromagnetic_field': {
                'import_version': 1,
                'supported_source_model_versions': [3],
                'analysis_modes': ['static'],
                'observations': ['magnetic_field', 'electric_field', 'magnetic_force', 'electromagnetic_force', 'wire_force_per_length'],
                'revisions': 'V1 property edits (magnetic sources, electric sources without uniform origin_m or line reference_radius_m gauge shifts), V2 add_source/remove_source (retaining at least one magnetic and one electric source), V3 atomic edits',
                'sweeps': _admitted_sweep_properties('static_electromagnetic_field'),
                'recorded_preview': False,
            },
            'lorentz_motion': {
                'import_version': 1,
                'analysis_modes': ['trajectory'],
                'observations': ['trajectory_sample (position, velocity, speed, kinetic_energy, potential_energy, total_energy)'],
                'revisions': 'V1 property edits (magnetic sources, electric sources without uniform origin_m or line reference_radius_m gauge shifts, particle mass_kg/charge_C/position_m/velocity_m_s), V2 add_source/remove_source/add_particle/remove_particle, V3 atomic edits',
                'sweeps': _admitted_sweep_properties('lorentz_motion'),
                'recorded_preview': True,
            },
            'sweep_kinds': list(SWEEP_SUPPORTED_KINDS),
            'scenario_comparison_and_ensemble_kinds': ['electric', 'gravity'],
        },
        'explore_facade': {
            'explore_version': EXPLORE_VERSION,
            'commands': [
                'python -m emfeeld explore SPEC.json --output NEW_DIR',
                'python -m emfeeld explore SPEC.json --validate-only',
                'python -m emfeeld explore --inspect EXPLORE_DIR',
                'python -m emfeeld view TARGET [--screenshot PNG] [--sample-index N]',
            ],
            'unified_view_targets': [
                'scene JSON (schema_version 1)',
                'observation packet JSON (observation_schema_version 1; validated before display)',
                'lorentz_motion model JSON (evaluates once) or saved report JSON (read-only playback; never re-solves)',
                'sealed model_runs directory or render-ready explore directory (read-only playback; never re-solves)',
            ],
            'python_api': ['emfeeld.validate_explore', 'emfeeld.run_explore', 'emfeeld.inspect_explore'],
            'required_top_level_keys': ['explore_version', 'id', 'title', 'kind', 'provenance', 'interpretation', 'model'],
            'optional_named_model_keys': ['observations (required for named models)', 'analysis', 'presentation', 'variants (1..8)', 'sweeps (1..8)'],
            'named_model_kinds': list(EXPLORE_NAMED_MODEL_KINDS),
            'conductor_kinds': list(EXPLORE_CONDUCTOR_KINDS),
            'provenance_schema': {
                'required': ['origin', 'reason', 'evidence (nonempty string)'],
                'top_level_origins': list(EXPLORE_TOP_LEVEL_ORIGINS),
                'change_or_variant_origins': list(ORIGINS),
                'sweep_origins': list(EXPLORE_SWEEP_ORIGINS),
            },
            'interpretation_schema': {
                'required': ['statement', 'assumptions (list of strings)', 'unresolved (list of {description, affects})', 'scenario_intent'],
                'optional': ['requirements (nonempty list of strings)'],
                'scenario_intents': list(INTENTS),
                'unresolved_affects': ['all', 'static', 'trajectory'],
                'default_requirements': {
                    'named_model': list(REQUIREMENTS),
                    'conductor': list(EXPLORE_CONDUCTOR_REQUIREMENTS),
                },
            },
            'model_keys_by_kind': {
                'electric': {'required': ['sources'], 'optional': ['particles']},
                'gravity': {'required': ['sources'], 'optional': ['particles']},
                'static_magnetic_field': {'required': ['sources'], 'optional': []},
                'static_electromagnetic_field': {
                    'required': ['magnetic_sources', 'electric_sources'],
                    'optional': [],
                    'note': 'Uses magnetic_sources + electric_sources (not native V3 sources).',
                },
                'lorentz_motion': {
                    'required': ['magnetic_sources', 'particles'],
                    'optional': ['electric_sources'],
                    'note': 'Put duration_s and samples in top-level analysis (mode="trajectory"), not model.time.',
                },
                'grounded_conducting_plane': {
                    'required': ['plane', 'free_charges'],
                    'optional': ['probes', 'surface_probes', 'charge_force_observations'],
                },
                'conducting_sphere': {
                    'required': ['sphere', 'free_charges'],
                    'optional': ['probes', 'surface_probes', 'charge_force_observations'],
                },
                'conducting_cavity': {
                    'required': ['cavity', 'free_charges'],
                    'optional': ['probes', 'surface_probes', 'charge_force_observations'],
                },
            },
            'variant_schema': {
                'required': ['id', 'scenario_intent', 'changes (1..4)'],
                'optional': ['provenance', 'presentation'],
                'scenario_intents': list(INTENTS),
                'operations': list(EXPLORE_VARIANT_OPERATIONS),
                'expected_roles': ['source', 'particle'],
                'replace_property_categories': list(EXPLORE_REPLACE_CATEGORIES),
                'structural_change_rules': 'add_source/remove_source/add_particle/remove_particle require category="structural_change" and expected_role="source" or "particle"; add_source.source and add_particle.particle must omit "id" (use change.target_id).',
            },
            'sweep_schema': {
                'required': ['id', 'target_id', 'expected_role', 'category', 'property', 'values', 'scenario_intent'],
                'optional': ['expected_value', 'provenance'],
                'expected_roles': ['source', 'particle'],
                'categories': list(EXPLORE_REPLACE_CATEGORIES),
                'scenario_intents': list(EXPLORE_SWEEP_INTENTS),
                'provenance_origins': list(EXPLORE_SWEEP_ORIGINS),
            },
            'semantics': 'Compiles one strict explore_version: 1 document onto existing immutable ModelStore/model_runs/model_cli/sweeps or conductor image backends inside a fresh sealed output directory; no second store, no second solver, and no hidden physics assumptions.',
            'defaults_disclosed': 'Any facade defaults (static analysis mode, default DOP853 checks, display bounds_m, default requirements, or root-pinned expected_value lookups) are explicitly listed in defaults_applied and written into compiled/ artifacts.',
        },
        'packet': {'observation_schema_version': 1,
                   'required': ['observation_schema_version', 'scene', 'observations'], 'optional': ['notes'],
                   'scene': 'embedded scene object, never an external path or executable code',
                   'observations': 'nonempty array with unique ids', 'id_pattern': ID_PATTERN,
                   'numbers': 'finite JSON numbers only, no bool/string coercion or implicit unit conversion',
                   'unknown_keys': 'rejected', 'notes': 'string, if supplied'},
        'scene': {'schema_version': 1, 'required': list(SCENE_REQUIRED), 'optional': list(SCENE_OPTIONAL),
                  'title': 'nonempty string', 'kinds': list(KINDS), 'sources': 'nonempty flat JSON array',
                  'bounds_m': '[xmin,xmax,ymin,ymax,zmin,zmax], finite, each min < max; display bounds only',
                  'duration_s': 'finite positive; required if particles is nonempty, otherwise default 1',
                  'samples': {'default': 401, 'minimum': 2, 'maximum': 100000, 'type': 'integer'},
                  'particle': {'required': ['mass_kg', 'position_m', 'velocity_m_s'],
                               'additional_required_electric': ['charge_C'],
                               'mass_kg': 'strictly positive', 'charge_C': 'finite, signed or zero',
                               'position_m': '3-vector, m', 'velocity_m_s': '3-vector, m/s',
                               'gravity_charge_C': 'optional metadata, ignored by gravitational dynamics; not mixed coupling'}},
        'sources_by_kind': {kind: {typ: _source(kind, typ) for typ in source_types} for kind in KINDS},
        'composition': {'same_kind_only': True, 'mixed_electric_gravity': False,
                        'json_nested_groups': False, 'python_nested_superposition': True,
                        'semantics': 'Prescribed fixed sources add fields and potentials; particles never become sources.'},
        'static_observations_by_kind': {kind: {typ: _static(kind, typ) for typ in TYPES} for kind in KINDS},
        'trajectory_sample': {
            'required': list(SAMPLE_REQUIRED), 'optional_union': list(SAMPLE_OPTIONAL),
            'particle_index': 'zero-based integer referring to scene.particles',
            'quantities': {name: {'unit': unit, 'shape': list(shape)} for name, (unit, shape) in QUANTITIES.items()},
            'selectors': {
                'index': {'required': ['sample_index'], 'range': '0 <= index < scene.samples'},
                'exact': {'required': ['time_s', 'time_selection'], 'time_selection': 'exact'},
                'nearest': {'required': ['time_s', 'time_selection', 'max_time_error_s'], 'time_selection': 'nearest'},
            },
            'selection_rules': 'Exactly one selector; time within [0,duration]; exact float64 equality or explicit nearest allowance; no hidden snapping/clamping/interpolation. Ties choose earlier sample.',
            'max_time_error_s': 'finite nonnegative, nearest mode only',
            'solver': {'method': 'DOP853', **SOLVER_SETTINGS, 'max_step_s': 'duration_s/200'},
            'reuse': 'one solve per requested particle per packet, including failures; full horizon must succeed',
        },
        'trajectory_event': {
            'conditions': {typ: _event(typ) for typ in EVENT_REQUIRED},
            'units': dict(UNITS),
            'extra_turning_units': dict(TurningCondition.extra_units),
            'reuse': 'two terminal native searches per distinct request; packet-local duplicate cache, separate from saved states',
            'expectation': 'not accepted; check native event states with a separate verification manifest',
            'limits': ['multiple roots within a step can be missed', 'refinement is not proof of completeness',
                       'no_event is no numerical detection, not proof of no intersection',
                       'local turning point is not global closest approach', 'observation surfaces are not collisions'],
        },
        'expectation': {'available_for': [*TYPES, 'trajectory_sample'], 'required': ['value', 'atol', 'rtol'],
                        'value': 'same shape as the requested value, no broadcasting',
                        'tolerances': 'finite nonnegative; atol in result units, rtol dimensionless',
                        'meaning': 'authored reference check, not independent correctness or solver accuracy'},
        'result_handling': {
            'aggregate': ['ok', 'partial', 'failed'],
            'static_statuses': ['ok', 'domain_error', 'numerical_error'],
            'sample_statuses': ['ok', 'selection_error', 'unsupported_trajectory', 'domain_error', 'numerical_error', 'integration_error'],
            'event_statuses': ['ok', 'no_event', 'initial_condition_error', 'ambiguous_event', 'convergence_error', 'unsupported_trajectory', 'domain_error', 'numerical_error', 'integration_error'],
            'exit_codes': {'0': 'aggregate ok (can contain no_event), or schema-only success',
                           '1': 'local failures/failed expectations; detailed report retained',
                           '2': 'schema, input or I/O error'},
            'must_inspect': 'Check each requested observation, its status, units, shape and value/state; exit 0 alone does not answer an event question.',
        },
        'unsupported': [
            'general or multi-body conductor polarization and PDE/BEM boundary solving (single grounded plane, conducting sphere, and concentric conducting cavity image solvers are supported via their dedicated commands)',
            'moving/self-consistent sources or particle backreaction',
            'simultaneous electric-plus-gravity coupling',
            'relativity and radiation',
            'shell/plane-source trajectories',
            'material collision response',
            'native inverse/symbolic solving',
            'global closest approach/minimum launch speed',
            'electric/gravity rings, disks, finite rods, and nonuniform radial density sources (magnetic circular_current_loop and finite_straight_wire_segment are supported)',
            'arbitrary executable spatial/time-dependent field expressions',
            'flux/line-integral observation requests',
        ],
        'python_only_integrals': 'line_contributions and sphere_flux exist in Python; they are not packet observations, and singular-surface flux is not qualified.',
        'authoring_rules': ['Separate supplied, converted, author-derived and illustrative values.',
                            'Do not substitute a prescribed sphere for conductor polarization.',
                            'State restricted field-equivalence domains; do not animate beyond qualified physics.',
                            'Validate the full packet before execution; schema validity does not prove physical interpretation.',
                            'Keep study reference answers separate; compare native results without replacement outputs.'],
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, help='save the same generated JSON printed to stdout')
    args = parser.parse_args(argv)
    try:
        if args.output is not None:
            protect_saved_evidence(args.output)
        text = json.dumps(get_capabilities(), indent=2, allow_nan=False) + '\n'
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            temporary = None
            try:
                with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', newline='\n',
                        dir=args.output.parent, prefix='.emfeeld-', suffix='.json', delete=False) as handle:
                    temporary = Path(handle.name)
                    handle.write(text)
                os.replace(temporary, args.output)
            finally:
                if temporary is not None:
                    temporary.unlink(missing_ok=True)
        print(text, end='')
    except (OSError, ValueError) as exc:
        print(f'emfeeld capabilities: {exc}', file=sys.stderr)
        return 2
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

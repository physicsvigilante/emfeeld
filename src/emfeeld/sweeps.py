"""Bounded one-property investigation sweeps over existing native model APIs.

No new physics, solver, model format, implicit latest, interpolation or display.
Each hypothesis is an immutable sibling of one exactly pinned model revision.
"""
from __future__ import annotations

import argparse
import math
from copy import deepcopy
from pathlib import Path, PurePosixPath, PureWindowsPath
import sys

from . import model_runs
from .output_safety import protect_saved_evidence
from .model_cli import _settings
from .model_revisions import (INTENTS, ModelStore, RevisionError, allowed_property_edits,
                              check_reference, decode, derive, encode, exact_keys,
                              identifier, identity, put, sha256)

LIMIT = 8
SUPPORTED_KINDS = ('electric', 'gravity', 'static_magnetic_field', 'static_electromagnetic_field', 'lorentz_motion')
_CAPTURED_SETTINGS = ('investigation.json', 'analysis.json', 'presentation.json')


def _inventory(folder: Path):
    return {p.relative_to(folder).as_posix(): sha256(p.read_bytes())
            for p in sorted(folder.rglob('*'))
            if p.is_file() and p != folder / 'integrity.json'}


def _same_value(a, b):
    """Physical equality, excluding bool, while not relying on JSON formatting."""
    if type(a) in (int, float) and type(b) in (int, float):
        return a == b
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_same_value(x, y) for x, y in zip(a, b))
    return False


def validate_spec(spec, parent):
    exact_keys(spec, ('sweep_version', 'id', 'parent', 'target_id', 'expected_role',
                      'category', 'property', 'expected_value', 'values',
                      'scenario_intent', 'provenance'))
    if type(spec['sweep_version']) is not int or spec['sweep_version'] != 1:
        raise ValueError('only sweep_version 1 is supported')
    identifier(spec['id']); identifier(spec['target_id'])
    # The generated native proposal/revision/run IDs must retain their safe length.
    if len(spec['id']) > 39:
        raise ValueError('sweep ID must be at most 39 characters for safe member identities')
    check_reference(spec['parent'])
    if spec['scenario_intent'] not in INTENTS or spec['scenario_intent'] not in ('teacher_hypothesis', 'illustrative_exploration'):
        raise ValueError('sweeps must have an explicit hypothetical/illustrative scenario intent')
    exact_keys(spec['provenance'], ('origin', 'reason', 'evidence'))
    if spec['provenance']['origin'] not in ('adopted_assumption', 'illustrative_choice', 'supplied_fact'):
        raise ValueError('sweep values must be labelled as an explicit authored assumption, choice or fact')
    for key in ('reason', 'evidence'):
        if not isinstance(spec['provenance'][key], str) or not spec['provenance'][key].strip():
            raise ValueError('sweep provenance requires a nonempty reason and evidence')
    if parent.get('kind') not in SUPPORTED_KINDS:
        raise RevisionError('unsupported_kind',
                            f"sweeps are not qualified for model kind: {parent.get('kind')}")
    row = parent['entities'].get(spec['target_id'])
    if row is None or row['role'] != spec['expected_role']:
        raise RevisionError('wrong_role', 'sweep target must be a pre-existing physical ID with the asserted role')
    field = spec['property']
    if not isinstance(field, str) or field not in row['properties']:
        raise RevisionError('unknown_property', 'sweep property must exist in the pinned parent')
    allowed = allowed_property_edits(
        parent['kind'],
        row['role'],
        row['properties'].get('type') if row['role'] == 'source' else None,
    )
    category = spec['category']
    if not isinstance(category, str) or category not in allowed or field not in allowed[category]:
        raise RevisionError('unsupported_change',
                            'sweep property/category is not qualified for this role/type/domain')
    actual = row['properties'][field]
    if not _same_value(actual, spec['expected_value']):
        raise RevisionError('old_value_mismatch', 'expected sweep baseline value does not match the pinned parent')
    # Type/shape preflight checks protect the meaning of "one complete property";
    # the existing revision parser remains authoritative for physical admissibility.
    values = spec['values']
    if not isinstance(values, list) or not 1 <= len(values) <= LIMIT:
        raise ValueError('1..8 explicit non-baseline sweep values are required')
    for index, value in enumerate(values):
        def shape_matches(x, y):
            if type(x) in (float, int):
                return type(y) in (float, int)
            if isinstance(x, list) and isinstance(y, list):
                return len(x) == len(y) and all(shape_matches(a, b) for a,b in zip(x,y))
            return False
        if not shape_matches(actual, value):
            raise ValueError(f'sweep member {index}: invalid property shape or type')
        def finite(x):
            if isinstance(x, list):
                return all(finite(z) for z in x)
            try:
                return type(x) in (int, float) and math.isfinite(x)
            except OverflowError:
                return False  # Finite JSON integers must fit the numerical backend.
        if not finite(value):
            raise ValueError(f'sweep member {index}: finite physical values are required')
        if _same_value(actual, value) or any(_same_value(value, prior) for prior in values[:index]):
            raise ValueError('sweep values must be distinct from one another and the baseline')
    return actual


def _member_id(sweep_id, index):
    return f'sweep-{sweep_id}-{index:02d}'


def run_sweep(spec_path, *, store_path, using, output):
    """Run a bounded authored sweep; retain rejected/partial results memberwise.

    Unexpected computation failure preserves a pending attempt, not a false pass.
    """
    spec_path, store_path, using, output = map(Path, (spec_path, store_path, using, output))
    if output.exists() or output.is_symlink():
        raise FileExistsError('sweep output must be a new directory')
    for protected in (store_path, using):
        if output.resolve().is_relative_to(protected.resolve()):
            raise ValueError('sweep output must be outside store and template run')
    protect_saved_evidence(output)
    raw_spec = spec_path.read_bytes()
    spec = decode(raw_spec)
    if not isinstance(spec, dict): raise ValueError('sweep must be a JSON object')
    store = ModelStore(store_path)
    parent, _ = store.read(spec['parent'])
    validate_spec(spec, parent)
    captured, template = _settings(using, store)
    requested_ids = [row['id'] for row in
                     decode(captured['investigation.json'])['observations']]
    native, revision, summary, _ = model_runs.inspect_run(using, expected_reference=spec['parent'])
    if not summary.get('execution_complete') or native['reference'] != spec['parent']:
        raise RevisionError('invalid_template', 'the sealed template must be a complete run of this exact parent')
    # Reject collision preflight before output or any mutation. Incomplete attempts
    # also consume identities and must never be overwritten or silently retried.
    for i in range(1, len(spec['values']) + 1):
        ident = _member_id(spec['id'], i)
        if (store._directory(ident).exists() or
                (store.path / 'proposals' / sha256(ident.encode())).exists()):
            raise RevisionError('identity_conflict', f'sweep member identity already reserved: {ident}')
    output.mkdir(parents=True, exist_ok=False)
    inputs = output / 'inputs'; inputs.mkdir()
    put(inputs / 'sweep.json', raw_spec)
    put(inputs / 'template.json', encode(template))
    for name, b in captured.items(): put(inputs / name, b)
    put(output / 'started.json', encode({'status': 'started', 'sweep_version': 1,
        'input_sha256': {p.name: sha256(p.read_bytes()) for p in inputs.iterdir()},
        'meaning': 'A completed summary and inventory, not this started marker, establishes completion.'}))
    ref_path = output / 'parent.reference.json'; put(ref_path, encode(spec['parent']))
    base_dir = output / 'baseline'
    baseline = model_runs.execute(store.path, ref_path, inputs/'investigation.json',
        inputs/'analysis.json', inputs/'presentation.json', base_dir,
        run_id=_member_id(spec['id'], 0))
    report = {'sweep_version': 1, 'id': spec['id'], 'parent': spec['parent'],
              'target_id': spec['target_id'], 'property': spec['property'],
              'expected_value': spec['expected_value'], 'template': template,
              'baseline': {'status': baseline['status'], 'path': 'baseline',
                           'reference': spec['parent']},
              'members': [], 'status': 'started',
              'scope': 'separate stationary prescribed scenarios, not time evolution between variants',
              'verification': 'existing native numerical checks; no independent review or classroom claim'}
    if baseline['execution_complete']:
        model_runs.inspect_run(base_dir, expected_reference=spec['parent'])
        for i, value in enumerate(spec['values'], start=1):
            ident = _member_id(spec['id'], i)
            member_dir = output / f'member-{i:02d}'; member_dir.mkdir()
            proposal = {'proposal_version': 1, 'proposal_id': ident,
                        'revision_id': ident, 'parent': spec['parent'],
                        'category': spec['category'], 'target_id': spec['target_id'],
                        'expected_role': spec['expected_role'], 'property': spec['property'],
                        'expected_value': deepcopy(spec['expected_value']),
                        'value': deepcopy(value), 'scenario_intent': spec['scenario_intent'],
                        'provenance': deepcopy(spec['provenance'])}
            path = member_dir / 'proposal.json'; put(path, encode(proposal))
            decision = store.revise(path)
            put(member_dir / 'decision.json', encode(decision))
            row = {'index': i, 'value': value, 'revision_id': ident,
                   'proposal_sha256': sha256(path.read_bytes()),
                   'decision': decision['status'], 'status': 'rejected',
                   'reference': decision.get('reference')}
            if decision['status'] != 'accepted':
                row['reason'] = decision.get('reason', 'native revision rejected')
            else:
                ref = member_dir / 'reference.json'; put(ref, encode(decision['reference']))
                child_dir = member_dir / 'run'
                calculated = model_runs.execute(store.path, ref, inputs/'investigation.json',
                    inputs/'analysis.json', inputs/'presentation.json', child_dir,
                    run_id=ident)
                row['status'] = 'complete' if calculated['execution_complete'] else 'partial'
                row['run_path'] = child_dir.relative_to(output).as_posix()
                row['request_statuses'] = calculated.get('request_statuses', {})
                row['unfulfilled_requests'] = calculated.get('unfulfilled_requests', {})
                if calculated['execution_complete']:
                    model_runs.inspect_run(child_dir, expected_reference=decision['reference'])
                    comparison = model_runs.compare_runs(base_dir, child_dir)
                    put(member_dir / 'comparison.json', encode(comparison))
                    row['comparison_path'] = (member_dir / 'comparison.json').relative_to(output).as_posix()
                    measurements = comparison['measurements']
                    # Empty, missing, duplicated or unknown comparison rows cannot
                    # turn a fulfilled native run into a fulfilled investigation.
                    admitted = ('variant_minus_baseline',
                                'separate_event_states_not_equal_times')
                    if (comparison.get('status') != 'complete'
                            or [m.get('id') for m in measurements] != requested_ids
                            or any(m.get('comparison') not in admitted
                                   for m in measurements)):
                        row['status'] = 'partial'
                        row['reason'] = 'native comparison unavailable for at least one observation'
            report['members'].append(row)
    else:
        report['reason'] = 'fresh baseline was incomplete; no hypotheses executed'
        report['members'] = [
            {'index': i, 'value': value, 'revision_id': _member_id(spec['id'], i),
             'decision': 'not_attempted', 'status': 'not_run', 'reference': None,
             'reason': 'fresh baseline incomplete; member not executed'}
            for i, value in enumerate(spec['values'], start=1)
        ]
    report['status'] = ('complete' if baseline['execution_complete'] and
                        all(m['status'] == 'complete' for m in report['members']) else 'partial')
    put(output / 'summary.json', encode(report))
    lines = ['# Bounded native investigation sweep', '',
             f"Sweep: {spec['id']}", f"Status: {report['status']}",
             f"Parent: {spec['parent']}",
             f"Property: {spec['target_id']}.{spec['property']}",
             'All members are distinct hypotheses, not physical transitions.',
             'Comparisons are native matched-time observations only; no invented quantities.',
             'Failures are retained and omitted values never mean zero.',
             'See summary.json and sealed run directories for evidence.', '']
    put(output / 'REPORT.md', '\n'.join(lines).encode())
    put(output / 'integrity.json', encode({'files': _inventory(output)}))
    return report


def _captured_path(root: Path, value: str) -> Path:
    """Read relative artifact paths from either platform, without changing bytes."""
    if not isinstance(value, str) or not value:
        raise RevisionError('sweep_integrity', 'captured path must be a relative string')
    posix = PurePosixPath(value.replace('\\', '/'))
    windows = PureWindowsPath(value)
    if (posix.is_absolute() or windows.drive or windows.root or
            '..' in posix.parts or not posix.parts):
        raise RevisionError('sweep_integrity', 'captured path must stay inside sweep')
    path = root.joinpath(*posix.parts)
    if not path.resolve().is_relative_to(root.resolve()):
        raise RevisionError('sweep_integrity', 'captured path escapes sweep')
    return path


def _exact_json_equal(actual, expected) -> bool:
    """Recursive JSON equality that never equates Python bool with int/float 0 or 1."""
    if isinstance(actual, bool) or isinstance(expected, bool):
        return type(actual) is type(expected) and actual == expected
    if isinstance(actual, (int, float)) and isinstance(expected, (int, float)):
        return actual == expected
    if isinstance(actual, list) and isinstance(expected, list):
        return len(actual) == len(expected) and all(_exact_json_equal(a, b) for a, b in zip(actual, expected))
    if isinstance(actual, dict) and isinstance(expected, dict):
        return set(actual) == set(expected) and all(_exact_json_equal(actual[k], expected[k]) for k in actual)
    return type(actual) is type(expected) and actual == expected


def inspect_sweep(output):
    """Verify the captured sweep, member summaries, and comparisons without executing physics."""
    output = Path(output)
    saved = decode((output/'integrity.json').read_bytes())
    if saved.get('files') != _inventory(output):
        raise RevisionError('sweep_integrity', 'sweep artifact changed or has missing/extra files')
    report = decode((output/'summary.json').read_bytes())
    raw = (output/'inputs/sweep.json').read_bytes()
    spec = decode(raw)
    for key in ('id', 'parent', 'target_id', 'property', 'expected_value'):
        if not _exact_json_equal(spec.get(key), report.get(key)):
            raise RevisionError('sweep_integrity', f'sweep summary {key} disagrees with captured sweep input')
    inv = decode((output/'inputs/investigation.json').read_bytes())
    requested_ids = [obs['id'] for obs in inv['observations']]
    captured_settings = {name: (output/'inputs'/name).read_bytes() for name in _CAPTURED_SETTINGS}
    if decode((output/'parent.reference.json').read_bytes()) != report['parent']:
        raise RevisionError('sweep_integrity', 'captured parent.reference.json disagrees with sweep summary')

    def _verify_run_settings(run_dir: Path, label: str) -> None:
        for name, expected_bytes in captured_settings.items():
            if (run_dir / name).read_bytes() != expected_bytes:
                raise RevisionError('sweep_integrity', f'{label} {name} disagrees with captured sweep inputs')

    # Failed/rejected native baselines have sealed evidence too. Inspect them
    # without claiming their calculations succeeded.
    base_dir = output / 'baseline'
    base_run, base_revision, base_summary, _ = model_runs.inspect_run(base_dir, expected_reference=report['parent'])
    _verify_run_settings(base_dir, 'baseline')
    validate_spec(spec, base_revision)
    if (base_run.get('run_id') != _member_id(spec['id'], 0)
            or report.get('baseline', {}).get('path') != 'baseline'
            or report.get('baseline', {}).get('status') != base_summary['status']
            or report.get('baseline', {}).get('reference') != report['parent']):
        raise RevisionError('sweep_integrity', 'sweep baseline summary disagrees with inspected baseline run')
    members = report.get('members')
    if not isinstance(members, list) or len(members) != len(spec['values']):
        raise RevisionError('sweep_integrity', 'sweep member count disagrees with captured values')
    admitted = ('variant_minus_baseline', 'separate_event_states_not_equal_times')
    for i, (expected_value, member) in enumerate(zip(spec['values'], members), start=1):
        ident = _member_id(spec['id'], i)
        if (type(member.get('index')) is not int or member.get('index') != i
                or not _exact_json_equal(member.get('value'), expected_value)
                or member.get('revision_id') != ident):
            raise RevisionError('sweep_integrity', f'member {i} identity or value disagrees with sweep spec')
        if not base_summary['execution_complete']:
            if (member.get('decision') != 'not_attempted' or member.get('status') != 'not_run'
                    or member.get('reference') is not None
                    or 'run_path' in member or 'comparison_path' in member):
                raise RevisionError('sweep_integrity', f'member {i} status disagrees with incomplete baseline')
            continue
        member_dir = output / f'member-{i:02d}'
        proposal_raw = (member_dir / 'proposal.json').read_bytes()
        proposal = decode(proposal_raw)
        proposal_digest = sha256(proposal_raw)
        expected_proposal = {
            'proposal_version': 1, 'proposal_id': ident, 'revision_id': ident,
            'parent': spec['parent'], 'category': spec['category'],
            'target_id': spec['target_id'], 'expected_role': spec['expected_role'],
            'property': spec['property'], 'expected_value': spec['expected_value'],
            'value': expected_value, 'scenario_intent': spec['scenario_intent'],
            'provenance': spec['provenance'],
        }
        decision = decode((member_dir / 'decision.json').read_bytes())
        if (member.get('proposal_sha256') != proposal_digest
                or not _exact_json_equal(proposal, expected_proposal)
                or decision.get('proposal_sha256') != proposal_digest
                or decision.get('proposal_id') != ident
                or member.get('decision') != decision.get('status')
                or member.get('reference') != decision.get('reference')):
            raise RevisionError('sweep_integrity', f'member {i} proposal/decision disagrees with retained files')
        if decision.get('status') != 'accepted':
            if (decision.get('status') != 'rejected'
                    or decision.get('reference') is not None
                    or member.get('status') != 'rejected'
                    or 'run_path' in member or 'comparison_path' in member):
                raise RevisionError('sweep_integrity', f'rejected member {i} has inconsistent summary or decision')
            continue
        try:
            expected_child = derive(base_revision, proposal, report['parent'])
        except (RevisionError, ValueError) as exc:
            raise RevisionError('sweep_integrity', f'accepted member {i} proposal does not derive a valid revision: {exc}') from exc
        expected_ref = identity(expected_child, encode(expected_child))
        if (decision.get('reference') != expected_ref
                or decode((member_dir / 'reference.json').read_bytes()) != expected_ref):
            raise RevisionError('sweep_integrity', f'accepted member {i} reference disagrees with derived revision')
        if not member.get('run_path'):
            raise RevisionError('sweep_integrity', f'accepted member {i} is missing run_path')
        child_dir = _captured_path(output, member['run_path'])
        if child_dir.resolve() != (member_dir / 'run').resolve():
            raise RevisionError('sweep_integrity', f'accepted member {i} run_path must bind to member-{i:02d}/run')
        child_run, child_revision, child_summary, _ = model_runs.inspect_run(child_dir, expected_reference=expected_ref)
        _verify_run_settings(child_dir, f'member {i}')
        if child_run.get('run_id') != ident or not _exact_json_equal(child_revision, expected_child):
            raise RevisionError('sweep_integrity', f'accepted member {i} run disagrees with derived revision')
        if (member.get('request_statuses') != child_summary.get('request_statuses', {})
                or member.get('unfulfilled_requests') != child_summary.get('unfulfilled_requests', {})):
            raise RevisionError('sweep_integrity', f'member {i} request statuses disagree with inspected run')
        if child_summary['execution_complete']:
            if not member.get('comparison_path'):
                raise RevisionError('sweep_integrity', f'complete member {i} is missing comparison_path')
            cmp_path = _captured_path(output, member['comparison_path'])
            if cmp_path.resolve() != (member_dir / 'comparison.json').resolve():
                raise RevisionError('sweep_integrity', f'complete member {i} comparison_path must bind to member-{i:02d}/comparison.json')
            saved_cmp = decode(cmp_path.read_bytes())
            expected_cmp = model_runs.compare_runs(base_dir, child_dir)
            if not _exact_json_equal(saved_cmp, expected_cmp):
                raise RevisionError('sweep_integrity', f'member {i} saved comparison disagrees with inspected runs')
            measurements = expected_cmp['measurements']
            expected_status = (
                'partial'
                if (expected_cmp.get('status') != 'complete'
                    or [m.get('id') for m in measurements] != requested_ids
                    or any(m.get('comparison') not in admitted for m in measurements))
                else 'complete'
            )
            if member.get('status') != expected_status:
                raise RevisionError('sweep_integrity', f'member {i} status disagrees with reconstructed comparison')
        else:
            if member.get('status') != 'partial' or 'comparison_path' in member:
                raise RevisionError('sweep_integrity', f'incomplete member {i} must have partial status and no comparison')
    expected_overall = (
        'complete'
        if base_summary['execution_complete'] and all(m['status'] == 'complete' for m in members)
        else 'partial'
    )
    if report.get('status') != expected_overall:
        raise RevisionError('sweep_integrity', 'sweep overall status disagrees with reconstructed members')
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=('run', 'inspect'))
    p.add_argument('spec_or_output')
    p.add_argument('--store')
    p.add_argument('--using')
    p.add_argument('--output')
    args = p.parse_args(argv)
    try:
        if args.command == 'inspect':
            if any((args.store, args.using, args.output)):
                raise ValueError('inspect accepts only the completed sweep directory')
            result = inspect_sweep(args.spec_or_output)
        else:
            if not all((args.store, args.using, args.output)):
                raise ValueError('run requires --store, --using and --output')
            result = run_sweep(args.spec_or_output, store_path=args.store, using=args.using, output=args.output)
        print(encode(result).decode(), end='')
        return 0 if result['status'] == 'complete' else 1
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f'emfeeld sweeps: {exc}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())

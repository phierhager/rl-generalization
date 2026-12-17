"""Register an equal-budget live comparison of where unfamiliar readings force retreat."""

import argparse
import gzip
from functools import partial
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from confirmatory.study import file_hash, read_json, write_json
from wide_transfer import live_checked_representation_local_guard_development as learner
from wide_transfer import live_report_group_runner as previous
from wide_transfer.verify import ROOT


BASE = 'live-local-history-scope'
PROTOCOL = 'WIDE_TRANSFER_LIVE_LOCAL_HISTORY_SCOPE.md'
WORKFLOW = f'.github/workflows/wide-transfer-{BASE}.yml'
FIXTURE = f'wide_transfer/{BASE}-engineering.json'
LOCK = ROOT / f'wide_transfer/{BASE}-lock.json'
SOURCE = (PROTOCOL, WORKFLOW, FIXTURE, 'wide_transfer/live_local_history_scope_study.py',
          'wide_transfer/live_checked_representation_local_guard_development.py',
          'wide_transfer/checked_representation_local_guard.py',
          'wide_transfer/checked_representation_teacher_capacity_development.py')
CONTROL, WIDE, PRIMARY = ARMS = learner.ARMS
PHASES = 'early', 'sampled', 'final'
LATE = PHASES[1:]
NAMESPACE = 'registered-disclosed-live-history-scope'
ENGINEERING, SHARDS = 2314540, 8
DRAWS = tuple(range(2314700, 2315084))
PHOTON = 'stochastic_photon_counter_dead_time', 'dynamics'
NATIVE = 'native_dark_hex_hidden_connections', 'actions'
PRESERVE = (('continuous_electroosmotic_counterflow', 'observation'),
            ('irreversible_sorbent_column_packing', 'objective'))
panel, harness = learner.panel, previous.harness
FAMILIES, REFUSAL = panel.FAMILIES, panel.REFUSAL
regimes, ceiling = panel.regimes, panel.ceiling


def evaluate_case(_module, identity):
    traces, shared = {}, None
    for arm in ARMS:
        current, traces[arm] = learner.collect(identity, arm, NAMESPACE)
        if shared is not None and current != shared:
            raise ValueError('all scopes require the same environment, concealed edit and assessment clocks')
        shared = current
    return dict(shared, arms=traces)


def cell(rows, arm):
    with patch.multiple(previous, ARMS=ARMS, PRIMARY=PRIMARY, CONTROL=CONTROL, GROUPED=WIDE):
        result = previous.cell(panel, rows, arm)
    if result['family'] == REFUSAL:
        return result
    counts = dict(wider_fit_histories=0, wider_nominated=0, wider_approved_early=0,
                  wider_approved_sampled=0, wider_approved_final=0, wider_fresh_approvals=0)
    for row in rows:
        trace = row['arms'][arm]
        events = trace['binding_events']
        counts['wider_fit_histories'] += any(event.get('wider_offer') for event in events)
        starts = {event['start'] for event in events if event.get('wider_nomination')}
        counts['wider_nominated'] += bool(starts)
        approvals = [trial for trial in trace['trials'] if trial['start'] in starts and trial['approval']]
        counts['wider_fresh_approvals'] += any(trial['start'] >= row['switch'] for trial in approvals)
        for phase in PHASES:
            counts[f'wider_approved_{phase}'] += any(trial['finish'] <= row['clocks'][phase] for trial in approvals)
    return dict(result, **counts)


def verdict(cells):
    with patch.multiple(previous, ARMS=ARMS, PRIMARY=PRIMARY, CONTROL=CONTROL, GROUPED=WIDE):
        result = previous.verdict(panel, cells)
    by_case = {(row['family'], row['law']): row for row in cells if row['arm'] == PRIMARY}
    photon, native = by_case[PHOTON], by_case[NATIVE]
    lifts = tuple(photon[f'{phase}_{name}'] for phase, name in product(LATE, ('lift', 'lift_vs_grouped')))
    result['gates']['transfer'] = min(lifts) >= previous.LIFT and photon['wider_approved_final'] >= .10*photon['draws']
    result['gates']['photon_joint_80'] = all(photon[f'{phase}_joint_80'] for phase in LATE)
    result['gates']['native_lift'] = min(native[f'{phase}_lift'] for phase in LATE) >= previous.LIFT
    result['gates']['structured_preservation'] = all(by_case[key][f'{phase}_lift'] >= -previous.LIFT
                                                     for key, phase in product(PRESERVE, PHASES))
    result['supported'] = [PHOTON[0]] if result['gates']['transfer'] else []
    result['passed'] = all(result['gates'].values())
    return result


def manifest():
    return dict(prior=panel.lock(), first_draw=DRAWS[0], last_draw=DRAWS[-1], engineering=ENGINEERING,
                shards=SHARDS, sources={file: file_hash(ROOT/file) for file in SOURCE})


def lock():
    if read_json(LOCK) != manifest():
        raise ValueError('the local history scope registration changed')
    return file_hash(LOCK)


def matrix(shards=SHARDS):
    lock()
    return [dict(task=family, law=law, shard=shard)
            for family in FAMILIES for law, shard in product(regimes(family), range(shards))]


def roster(family, law, shard, engineering=False):
    if family not in FAMILIES or law not in regimes(family) or not 0 <= shard < SHARDS:
        raise ValueError('select a registered local history family, law and shard')
    cohort = (ENGINEERING,) if engineering else DRAWS[shard::SHARDS]
    return [(family, law, draw) for draw in cohort]


def registration():
    trial = SimpleNamespace(FAMILIES={family: SimpleNamespace(MEMORY_FAMILY=family) for family in FAMILIES},
                            ARMS=ARMS, matrix=matrix, case=partial(evaluate_case, __name__))
    return patch.multiple(harness, SHARDS=SHARDS, trial=trial, seal=lock, roster=roster, cell=cell, verdict=verdict)


def engineering_checks(directory):
    expected = read_json(ROOT/FIXTURE)
    actual = {}
    for member in directory.glob('*.jsonl.gz'):
        lines = gzip.decompress(member.read_bytes()).splitlines()
        if len(lines) != 1:
            raise ValueError('each engineering shard should contain one reserved identity')
        raw = lines[0]
        row = json.loads(raw)
        key = f"{row['family']}:{row['law']}"
        if key in actual:
            raise ValueError('the engineer must reproduce exactly one reserved identity per condition')
        actual[key] = sha256(raw).hexdigest()
    if actual != expected or len(matrix()) != len(actual)*SHARDS:
        raise ValueError('the hosted engineering identities differ from the frozen local checks')


study = SimpleNamespace(ARMS=ARMS, DRAWS=DRAWS, SHARDS=SHARDS, evaluate_case=evaluate_case, harness=harness)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest='command', required=True)
    commands.add_parser('seal')
    commands.add_parser('matrix')
    check = commands.add_parser('check-engineering')
    check.add_argument('--directory', type=Path, required=True)
    launch = commands.add_parser('generate')
    launch.add_argument('--family', required=True)
    launch.add_argument('--law', required=True)
    launch.add_argument('--shard', type=int, required=True)
    launch.add_argument('--output', type=Path, required=True)
    launch.add_argument('--engineering', action='store_true')
    launch.add_argument('--workers', type=int, default=2)
    assemble = commands.add_parser('assemble')
    assemble.add_argument('--source', type=Path, required=True)
    assemble.add_argument('--output', type=Path, required=True)
    args = vars(cli.parse_args())
    action = args.pop('command')
    if action == 'seal':
        write_json(LOCK, manifest())
    elif action == 'matrix':
        print(json.dumps(dict(include=matrix())))
    elif action == 'check-engineering':
        engineering_checks(**args)
    else:
        with registration():
            (harness.generate if action == 'generate' else harness.assemble)(**args)

"""Register adaptive terminal fitting and a matched direct policy comparison."""

import argparse
from functools import cache
from itertools import product
import json
from pathlib import Path
from statistics import mean
from types import SimpleNamespace
from unittest.mock import patch

from confirmatory.study import file_hash, read_json, write_json
from wide_transfer import history_refinement_live_development as development
from wide_transfer import paired_history_assignment_study as preceding
from wide_transfer.panel import REGIMES
from wide_transfer.verify import ROOT


BASE = 'adaptive-terminal-evidence'
NAMESPACE = 'disclosed-registered-adaptive-terminal-evidence'
SHORT, MORE, DIRECT = ARMS = development.ARMS
PACKET, LOAD, FORECAST = development.FAMILIES
REFUSAL = development.disclosed.disclosed.REFUSAL
FAMILIES = PACKET, LOAD, FORECAST, REFUSAL
NOMINATIONS = {PACKET: 'objective', LOAD: 'observation', FORECAST: 'observation'}
SHARDS, ENGINEERING = 4, 2279599
DRAWS = tuple(range(2279600, 2280112))
TAIL, LIFT, HARM = .00005, .05, .05
PHASES = 'sampled', 'final', 'cumulative'
LOCK = ROOT / f'wide_transfer/{BASE}-lock.json'
PILOT = 'wide_transfer/history-refinement-live-development.csv'
PRIOR = 'wide_transfer/paired-history-assignment-verification.json'
SOURCES = ('WIDE_TRANSFER_ADAPTIVE_TERMINAL_EVIDENCE_PROTOCOL.md',
           'WIDE_TRANSFER_HISTORY_REFINEMENT_LIVE_DEVELOPMENT.md',
           f'.github/workflows/wide-transfer-{BASE}.yml',
           'wide_transfer/adaptive_terminal_evidence_study.py', 'wide_transfer/verify_adaptive_terminal_evidence.py',
           'wide_transfer/history_refinement_live_development.py', 'wide_transfer/cue_localized_return_development.py',
           'wide_transfer/protected_history_policy_refinement.py', PILOT, PRIOR)
live = development.live
metric, harness = live.service.metric, live.service.harness


def regimes(family):
    return development.PANELS[family].regimes(family)


def compare(identity):
    return development.compare(development.PANELS[identity[0]], identity, NAMESPACE)


def evaluate_case(_design, identity):
    return compare(identity)


def cell(rows, arm):
    design = SimpleNamespace(REFUSAL=REFUSAL)
    with (patch.multiple(metric, ARMS=ARMS, REFERENCE=SHORT, COLD=MORE, WARM=DIRECT, PRIMARY=MORE, GAIN_TAIL=TAIL),
          patch.object(metric.live, 'TAIL', TAIL)):
        result = metric.cell(design, rows, arm)
        if result['family'] == REFUSAL:
            return result
        result.update({f'{phase}_lift_vs_direct': metric.lift(rows, arm, DIRECT, phase) for phase in PHASES})
    traces = [row['arms'][arm] for row in rows]
    histories = [fit for trace in traces for fit in trace['history_return']]
    extended = [fit for fit in histories if fit['stage'].startswith('extension_screen')]
    passed = [fit for fit in extended if fit['stage'] == 'extension_screen_passed']
    active_route = live.service.BASE_LEARNER.live.slot.routes.active_route
    result.update(
        extended_screens=len(extended), extension_screen_passes=len(passed),
        extensions_approved=sum(trial['approval'] and trial['route'] == live.TAG
                                for trace in traces for trial in trace['trials']
                                if any(fit['stage'] == 'extension_screen_passed' and fit['start'] == trial['start']
                                       for fit in trace['history_return'])),
        mean_history_charge=mean(sum(fit['charge'] for fit in trace['history_return']) for trace in traces),
        final_history_route=sum(active_route(row, arm, 'final') == live.TAG for row in rows),
        history_early_repair=sum(any(trial['approval'] and trial['route'] == live.TAG
                                    and row['switch'] <= trial['start'] <= trial['finish'] <= row['clocks']['early']
                                    for trial in trace['trials']) for row, trace in zip(rows, traces, strict=True)),
        operating_raw_histories=sum(trace['any_raw_loss'] for trace in traces),
        assessment_loss_histories=sum(any(score['raw_loss'] for score in trace['scores'].values()) for trace in traces))
    return result


def verdict(cells):
    expected = {(name, law, arm) for name in FAMILIES for law in regimes(name) for arm in ARMS}
    if len(cells) != len(expected) or {(r['family'], r['law'], r['arm']) for r in cells} != expected:
        raise ValueError('require the complete adaptive evidence matrix')
    protected = [row for row in cells if row['family'] != REFUSAL]
    ordinary = [row for row in protected if row['arm'] == MORE and row['law'] in REGIMES]
    adverse = [row for row in protected if row['arm'] == MORE and row['law'] not in REGIMES]
    loads = [row for row in ordinary if row['family'] == LOAD]
    nominated_load, = [row for row in loads if row['law'] == NOMINATIONS[LOAD]]
    lift = [row['law'] for row in loads if min(row[f'{phase}_lift'] for phase in PHASES) >= LIFT]
    late = {level: [dict(family=row['family'], law=row['law']) for row in ordinary
                    if row[f'sampled_joint_{level}'] and row[f'final_joint_{level}']] for level in (80, 90)}
    early = {level: [dict(family=row['family'], law=row['law']) for row in ordinary
                     if row[f'early_joint_{level}']] for level in (80, 90)}
    load_80 = [row['law'] for row in late[80] if row['family'] == LOAD]
    unresolved = [dict(family=row['family'], law=row['law'], arm=row['arm'], exposed=row['exposed'])
                  for row in protected if row['exposed'] and metric.live.upper_binomial(0, row['exposed'], TAIL) > HARM]
    gates = dict(
        adaptive_lift=len(lift) >= 2 and NOMINATIONS[LOAD] in lift,
        direct_comparison=nominated_load['final_lift_vs_direct'] >= LIFT,
        load_joint_80=len(load_80) >= 2 and NOMINATIONS[LOAD] in load_80,
        preservation=all(min(row[f'{phase}_lift'] for phase in PHASES) >= -LIFT for row in ordinary),
        harm=all(row['unconditional_upper'] <= HARM and
                 (row['conditional_upper'] is None or row['conditional_upper'] <= HARM) for row in protected),
        exposure_precision=not unresolved,
        adverse_withdrawal=all(row['adverse_active_upper'] <= HARM for row in adverse),
        stationary_alarm=all(row['alarm_upper'] <= HARM for row in ordinary if row['law'] == 'stationary'),
        scope=all(row['paid_losses'] == row['scope_failures'] == 0 for row in protected),
        refusal=all(row['refused'] == row['draws'] and row['refusal_upper'] <= HARM
                    for row in cells if row['family'] == REFUSAL))
    return dict(gates=gates, passed=all(gates.values()), supported_load_edits=lift, load_joint_80=load_80,
                late_joint_80=late[80], late_joint_90=late[90], early_joint_80=early[80], early_joint_90=early[90],
                low_exposure=unresolved)


def manifest():
    registration = preceding.lock()
    receipt = read_json(ROOT / PRIOR)
    if (receipt['registration'] != registration or receipt['report'] != 16955446894 or receipt['shards'] != 60
            or receipt['matched_draws'] != 3840 or receipt['histories'] != receipt['byte_exact']):
        raise ValueError('require the authenticated paired assignment report')
    if file_hash(ROOT / PILOT) != '7de470b93cdfc4ffbdfcf5def4ac2c22f4c4b1cc5c41091057883452edf098bf':
        raise ValueError('require the independently reproduced pilot')
    return dict(preceding=registration, sources={name: file_hash(ROOT / name) for name in SOURCES})


@cache
def lock():
    if read_json(LOCK) != manifest():
        raise ValueError('the adaptive fitting registration changed')
    return file_hash(LOCK)


def matrix(shards=SHARDS):
    lock()
    return [dict(task=family, law=law, shard=shard) for family in FAMILIES
            for law, shard in product(regimes(family), range(shards))]


def roster(family, law, shard, engineering=False):
    if family not in FAMILIES or law not in regimes(family) or not 0 <= shard < SHARDS:
        raise ValueError('select a registered family, law and shard')
    draws = (ENGINEERING,) if engineering else DRAWS[shard::SHARDS]
    return [(family, law, draw) for draw in draws]


def registration(_design=None):
    trial = SimpleNamespace(FAMILIES={name: SimpleNamespace(MEMORY_FAMILY=name) for name in FAMILIES},
                            ARMS=ARMS, matrix=matrix, case=compare)
    return patch.multiple(harness, SHARDS=SHARDS, trial=trial, seal=lock, roster=roster, cell=cell, verdict=verdict)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    operations = cli.add_subparsers(dest='operation', required=True)
    operations.add_parser('seal')
    operations.add_parser('matrix')
    source = operations.add_parser('generate')
    source.add_argument('--family', required=True)
    source.add_argument('--law', required=True)
    source.add_argument('--shard', required=True, type=int)
    source.add_argument('--output', required=True, type=Path)
    source.add_argument('--engineering', action='store_true')
    source.add_argument('--workers', default=2, type=int)
    report = operations.add_parser('assemble')
    report.add_argument('--source', required=True, type=Path)
    report.add_argument('--output', required=True, type=Path)
    settings = vars(cli.parse_args())
    operation = settings.pop('operation')
    if operation == 'seal':
        write_json(LOCK, manifest())
    elif operation == 'matrix':
        print(json.dumps(dict(include=matrix())))
    else:
        with registration():
            (harness.generate if operation == 'generate' else harness.assemble)(**settings)

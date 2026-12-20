"""Match ordered readback discovery and archive repair on fresh disclosed histories."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import gzip
from importlib import import_module
from itertools import product
import json
from pathlib import Path
from statistics import median
from types import SimpleNamespace
from unittest.mock import patch

from confirmatory.study import file_hash, read_json, write_json
from wide_transfer import live_inferred_complete_programs as baseline
from wide_transfer import live_inferred_complete_programs_external as previous
from wide_transfer import live_ordered_policy_credit as service
from wide_transfer import ordered_program_live_preview as preview
from wide_transfer.verified_native_routing_support import signature
from wide_transfer.verify import ROOT


BASE = 'live-ordered-program-development'
LOCK = ROOT / f'wide_transfer/{BASE}-lock.json'
FIXTURE = ROOT / f'wide_transfer/{BASE}-engineering.json'
PARENT = ROOT / f'wide_transfer/{previous.BASE}-verification.json'
ENGINEERING, SHARDS = preview.ENGINEERING, 8
DRAWS = tuple(range(2342700, 2342956))
ARMS, CONTROL, COLD, PRIMARY = service.ARMS, service.CONTROL, service.COLD, service.PRIMARY
FAMILIES, REFUSAL, NOMINATIONS = previous.FAMILIES, previous.REFUSAL, previous.NOMINATIONS
ADVERSE = 'aliased', 'misdirected'
ORDERED_FAMILIES = ('irreversible_directed_edge_orientation', 'native_shapley_adaptive_opponent')
LATE, harness = baseline.LATE, baseline.harness
SOURCES = ('WIDE_TRANSFER_LIVE_ORDERED_PROGRAM_DEVELOPMENT.md', f'.github/workflows/wide-transfer-{BASE}.yml',
           'wide_transfer/live_ordered_program_development.py', 'wide_transfer/ordered_program_live_preview.py',
           'wide_transfer/ordered_public_readback.py', 'wide_transfer/ordered_policy_credit.py',
           'wide_transfer/live_ordered_policy_credit.py', FIXTURE.relative_to(ROOT).as_posix())


def regimes(family):
    return previous.regimes(family) if family == REFUSAL else ('stationary', NOMINATIONS[family], *ADVERSE)


def evaluate(identity):
    return preview.evaluate(identity)


def evaluate_case(_module, identity):
    return evaluate(identity)


study = SimpleNamespace(ENGINEERING=ENGINEERING, SHARDS=SHARDS, DRAWS=DRAWS, ARMS=ARMS, PRIMARY=PRIMARY,
                        evaluate_case=evaluate_case, harness=harness)


def cell(rows, arm):
    with patch.multiple(baseline, ARMS=ARMS, CONTROL=CONTROL, COLD=COLD, PRIMARY=PRIMARY):
        result = baseline.cell(previous, rows, arm)
    if result['family'] == REFUSAL:
        return result
    contrast = baseline.previous.contrasts.metric
    with patch.object(contrast, 'GAIN_TAIL', baseline.TAIL):
        for phase in ('early', *LATE, 'cumulative'):
            result[f'{phase}_ordered_lift'] = contrast.lift(rows, arm, CONTROL, phase)
            result[f'{phase}_ordered_archive_lift'] = contrast.lift(rows, arm, COLD, phase)

    recognized = offers = admitted = active = early = fresh = archived = archive_early = stationary_alarms = 0
    delay, fit_cost, audit_cost, first_alarm = [], [], [], []
    for row in rows:
        trace, switch, clocks = row['arms'][arm], row['switch'], row['clocks']
        recognized += sum(bool(event.get('ordered_readback')) for event in trace['binding_events'])
        proposed = {event['start']: event for event in trace['binding_events'] if event.get('ordered_nomination')}
        offers += len(proposed)
        trials = [trial for trial in trace['trials'] if trial['approval']]
        chosen = [trial for trial in trials if trial['start'] in proposed]
        admitted += len(chosen)
        current = [trial for trial in chosen if trial['start'] >= switch]
        if any(not trial['repair_challenges'] for trial in current):
            raise ValueError('ordered repair needs the original independent pressure admission')
        fresh += len(current)
        early += any(trial['finish'] <= clocks['early'] for trial in current)
        returned = [trial for trial in current if proposed[trial['start']]['ordered_program']['status'] == 'ordered_archive']
        archived += len(returned)
        archive_early += any(trial['finish'] <= clocks['early'] for trial in returned)
        if current:
            first = min(current, key=lambda trial: trial['finish'])
            delay.append(first['finish'] - switch)
            fit_cost.append(first['fit_charge'])
            audit_cost.append(first['audit_charge'])
        if trace['scores']['final']['active']:
            last = max((trial for trial in trials if trial['finish'] <= clocks['final']), key=lambda trial: trial['finish'])
            active += last in chosen
        alarms = [time for time, reason in trace['alarms'] if reason == baseline.checks.ALARM]
        stationary_alarms += sum(time < switch or row['law'] == 'stationary' for time in alarms)
        after_edit = [time - switch for time in alarms if time >= switch]
        if after_edit:
            first_alarm.append(min(after_edit))
    return dict(result, ordered_recognized=recognized, ordered_offers=offers, ordered_admitted=admitted,
                ordered_final=active, ordered_fresh=fresh, ordered_early=early, archived_fresh=archived,
                archived_early=archive_early, stationary_ordered_alarms=stationary_alarms,
                median_ordered_fresh=median(delay) if delay else None, median_ordered_fit=median(fit_cost) if fit_cost else None,
                median_ordered_audit=median(audit_cost) if audit_cost else None,
                median_ordered_readback_alarm=median(first_alarm) if first_alarm else None)


def verdict(cells):
    index = {(row['family'], row['law'], row['arm']): row for row in cells}
    expected = {(job['task'], job['law'], arm) for job in matrix(1) for arm in ARMS}
    if set(index) != expected or len(cells) != len(index):
        raise ValueError('the comparison must score all frozen law and arm cells')
    ordinary = [row for row in cells if row['family'] != REFUSAL and row['law'] not in ADVERSE and row['arm'] == PRIMARY]
    nominated = [index[family, NOMINATIONS[family], PRIMARY] for family in ORDERED_FAMILIES]
    target = [row for row in ordinary if row['family'] in ORDERED_FAMILIES]
    native = nominated[1]
    protected = [row for row in cells if row['family'] != REFUSAL]
    gates = dict(
        paired_transfer=all(row['ordered_final'] >= .25 * row['draws']
                            and min(row[f'{phase}_ordered_lift'] for phase in LATE) >= .05 for row in nominated),
        early_joint_80=all(row['early_joint_80'] for row in nominated),
        late_joint_80=all(all(row[f'{phase}_joint_80'] for phase in LATE) for row in target),
        early_native_archive=native['early_ordered_archive_lift'] >= .05 and native['final_ordered_archive_lift'] >= -.05
        and native['archived_fresh'] >= .25 * native['draws'],
        preservation=all(min(row['final_ordered_lift'], row['cumulative_ordered_lift']) >= -.05 for row in ordinary
                         if row['family'] not in ORDERED_FAMILIES),
        stationary_monitor=all(row['stationary_ordered_alarms'] == 0 for row in protected),
        scope=all(row['paid_losses'] == row['scope_failures'] == row['assessment_loss_histories'] == 0 for row in protected),
        harm=all(row['unconditional_upper'] <= .05 and (not row['exposed'] or row['conditional_upper'] <= .05)
                 for row in protected),
        adverse_withdrawal=all(row['final_active'] == 0 for row in protected if row['law'] in ADVERSE),
        refusal=all(row['refused'] == row['draws'] for row in cells if row['family'] == REFUSAL),
    )
    return dict(passed=all(gates.values()), gates=gates,
                late_joint_80=sum(all(row[f'{phase}_joint_80'] for phase in LATE) for row in ordinary),
                late_joint_90=sum(all(row[f'{phase}_joint_90'] for phase in LATE) for row in ordinary),
                ordinary=len(ordinary), paired_tail=baseline.TAIL)


def manifest():
    verified = read_json(PARENT)
    if (verified['registration'] != previous.lock() or verified['shards'] != 240 or verified['matched_draws'] != 15360
            or verified['histories'] != verified['byte_exact'] or not verified['report']):
        raise ValueError('the complete prior first assessment must be independently authenticated before registration')
    return dict(parent=verified['registration'], parent_report=verified['report_sha256'], arms=list(ARMS),
                engineering=ENGINEERING, first_draw=DRAWS[0], last_draw=DRAWS[-1], shards=SHARDS,
                sources={name: file_hash(ROOT / name) for name in SOURCES})


def lock():
    if read_json(LOCK) != manifest():
        raise ValueError('the frozen ordered program settings or parent evidence changed')
    return file_hash(LOCK)


def roster(family, law, shard, engineering=False):
    if family not in FAMILIES or law not in regimes(family) or not 0 <= shard < SHARDS:
        raise ValueError('choose a registered family, law and shard')
    draws = (ENGINEERING,) if engineering else DRAWS[shard::SHARDS]
    return [(family, law, draw) for draw in draws]


def matrix(shards=SHARDS):
    return [dict(task=family, law=law, shard=shard) for family in FAMILIES for law, shard in product(regimes(family), range(shards))]


def registration():
    trial = SimpleNamespace(FAMILIES={name: SimpleNamespace(MEMORY_FAMILY=name) for name in FAMILIES},
                            ARMS=ARMS, matrix=matrix, case=evaluate)
    return patch.multiple(harness, SHARDS=SHARDS, trial=trial, seal=lock, roster=roster, cell=cell, verdict=verdict)


def fixture(output, workers):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = pool.map(evaluate, preview.CASES)
        write_json(output, {f"{row['family']}:{row['law']}": signature(row) for row in rows})


def verify_engineering(directory):
    signatures = {}
    for job in matrix(1):
        family, law = job['task'], job['law']
        with gzip.open(directory / f'{family}-{law}-0.jsonl.gz', 'rt', encoding='utf-8') as stream:
            line, = stream
        row = json.loads(line)
        if (row['family'], row['law'], row['draw']) != (family, law, ENGINEERING):
            raise ValueError('engineering must use the reserved identity')
        if any(arm.get('scope_failure') or arm.get('paid_loss') for arm in row['arms'].values()):
            raise ValueError('engineering must preserve the original protected capabilities')
        if family == REFUSAL and any(not trace['refused'] or trace['spent'] for trace in row['arms'].values()):
            raise ValueError('unattested engineering controls must refuse before interaction')
        signatures[f'{family}:{law}'] = signature(row)
    if signatures != read_json(FIXTURE):
        raise ValueError('hosted engineering must reproduce the reserved local traces')


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest='command', required=True)
    commands.add_parser('seal')
    commands.add_parser('matrix')
    engineering = commands.add_parser('fixture')
    engineering.add_argument('--output', type=Path, required=True)
    engineering.add_argument('--workers', type=int, default=4)
    generate = commands.add_parser('generate')
    generate.add_argument('--family', required=True)
    generate.add_argument('--law', required=True)
    generate.add_argument('--shard', type=int, required=True)
    generate.add_argument('--output', type=Path, required=True)
    generate.add_argument('--engineering', action='store_true')
    generate.add_argument('--workers', type=int, default=2)
    assemble = commands.add_parser('assemble')
    assemble.add_argument('--source', type=Path, required=True)
    assemble.add_argument('--output', type=Path, required=True)
    verify = commands.add_parser('verify')
    verify.add_argument('--sources', type=Path, required=True)
    verify.add_argument('--report', type=Path)
    verify.add_argument('--output', type=Path, required=True)
    verify.add_argument('--workers', type=int, default=4)

    design = import_module(__spec__.name)
    options = vars(cli.parse_args())
    action = options.pop('command')
    if action == 'seal':
        write_json(design.LOCK, design.manifest())
        print(design.lock())
    elif action == 'matrix':
        design.lock()
        print(json.dumps(dict(include=design.matrix())))
    elif action == 'fixture':
        design.fixture(**options)
    elif action == 'verify':
        from wide_transfer import verify_live_inventory_scope_transfer_external_report as audit

        options['sources'] = read_json(options['sources'])
        options['report'] = read_json(options['report']) if options['report'] else None
        with patch.object(audit, 'design', design):
            audit.verify(**options)
    else:
        with design.registration():
            operation = design.study.harness.generate if action == 'generate' else design.study.harness.assemble
            operation(**options)


if __name__ == '__main__':
    main()

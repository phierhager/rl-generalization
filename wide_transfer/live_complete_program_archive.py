"""Compare fresh fitting with verified complete-program archive repair."""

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
from wide_transfer import complete_program_archive_repair as repair
from wide_transfer import live_complete_program_discovery as prior
from wide_transfer.verified_native_routing_support import signature
from wide_transfer.verify import ROOT


COLD, ARCHIVE, CHECKED = ARMS = 'cold_complete_program', 'archived_complete_program', 'readback_and_archived_program'
FAMILIES, RELAY, NATIVE, REFUSAL, ADVERSE = prior.FAMILIES, prior.RELAY, prior.NATIVE, prior.REFUSAL, prior.ADVERSE
disclosed, live, frozen, harness = prior.disclosed, prior.live, prior.frozen, prior.harness
NAMESPACE, ENGINEERING, DRAWS, SHARDS = 'disclosed-complete-program-archive', 2340399, tuple(range(2340400, 2340656)), 8
BASE = 'live-complete-program-archive'
LOCK = ROOT / f'wide_transfer/{BASE}-lock.json'
FIXTURE = ROOT / f'wide_transfer/{BASE}-engineering.json'
PREVIOUS = ROOT / f'wide_transfer/{prior.BASE}-verification.json'
SOURCES = ('WIDE_TRANSFER_LIVE_COMPLETE_PROGRAM_ARCHIVE.md', f'.github/workflows/wide-transfer-{BASE}.yml',
           'wide_transfer/live_complete_program_archive.py', 'wide_transfer/complete_program_archive_repair.py',
           'wide_transfer/sparse_command_readback.py', FIXTURE.relative_to(ROOT).as_posix())
regimes = prior.regimes


def evaluate(identity):
    header, traces = None, {}
    for arm in ARMS:
        samples = []
        original = frozen.monitor.watch(live.monitor, [], withdraw=True)
        if arm == COLD:
            attempt, monitor = partial(prior.Attempt, aligned=True), original
        else:
            attempt = partial(repair.Attempt, watch_readback=arm == CHECKED)
            monitor = repair.observe_readback(original, samples, withdraw=arm == CHECKED)
        with (patch.multiple(live, panel=disclosed, Attempt=attempt, restore=prior.restore, monitor=monitor),
              patch.object(prior.parent.reserve, 'NAMESPACE', NAMESPACE)):
            matched, trace = prior.parent.reserve.collect(identity, prior.parent.reserve.LEARNED)
        if header is not None and matched != header:
            raise ValueError('archive arms must share their hidden switch and scheduled assessment clocks')
        header = matched
        if samples:
            trace['readback_samples'] = samples
        traces[arm] = trace
    return dict(header, arms=traces)


def evaluate_case(_module, identity):
    return evaluate(identity)


study = SimpleNamespace(ENGINEERING=ENGINEERING, SHARDS=SHARDS, DRAWS=DRAWS, ARMS=ARMS, PRIMARY=CHECKED,
                        evaluate_case=evaluate_case, harness=harness)


def cell(rows, arm):
    with patch.multiple(prior, ARMS=ARMS, CONTROL=COLD, RAW=ARCHIVE, PRIMARY=CHECKED):
        result = prior.cell(rows, arm)
    if result['family'] == REFUSAL:
        return result
    stages = dict(readback_fits=0, ordinary_checks=0, readback_alarm_preedit=0, readback_alarm_by_early=0,
                  readback_alarms=0, archive_attempts=0, archive_admissions=0, archive_admissions_by_early=0,
                  archive_active=0, final_fresh=0, archived_fit_charge=0, transported=0)
    delays, archive_cost = [], []
    for row in rows:
        switch, clocks, trace = row['switch'], row['clocks'], row['arms'][arm]
        events = trace['binding_events']
        shortlisted = {event['start']: event for event in events if event.get('archive_program', {}).get('reason') == 'offered'}
        accepted = [trial for trial in trace['trials'] if trial['approval']]
        offered = [trial for trial in accepted if trial['start'] in shortlisted and trial['start'] >= switch]
        if any(not trial['repair_challenges'] for trial in offered):
            raise ValueError('archive reuse requires the original independent repair pressure checks')
        stages['readback_fits'] += sum(bool(event.get('checked_readback')) for event in events)
        stages['ordinary_checks'] += len(trace.get('readback_samples', ()))
        alarms = [time for time, cause in trace['alarms'] if cause == repair.ALARM]
        stages['readback_alarm_preedit'] += sum(time < switch for time in alarms)
        stages['readback_alarms'] += sum(time >= switch for time in alarms)
        stages['readback_alarm_by_early'] += any(switch <= time <= clocks['early'] for time in alarms)
        stages['archive_attempts'] += sum('archive_program' in event and event['start'] >= switch for event in events)
        stages['archive_admissions'] += len(offered)
        stages['archive_admissions_by_early'] += any(trial['finish'] <= clocks['early'] for trial in offered)
        stages['transported'] += sum(shortlisted[trial['start']]['archive_program']['transported'] for trial in offered)
        stages['archived_fit_charge'] += sum(trial['fit_charge'] for trial in offered)
        delays.extend(trial['finish'] - switch for trial in offered)
        archive_cost.extend(trial['fit_charge'] for trial in offered)
        if trace['scores']['final']['active']:
            last = max((trial for trial in accepted if trial['finish'] <= clocks['final']), key=lambda trial: trial['finish'])
            stages['final_fresh'] += last['start'] >= switch and bool(last['repair_challenges'])
            stages['archive_active'] += last['start'] in shortlisted
    return dict(result, **stages, median_archive_delay=median(delays) if delays else None,
                median_archive_charge=median(archive_cost) if archive_cost else None)


def verdict(cells):
    expected = {(family, law, arm) for family in FAMILIES for law in regimes(family) for arm in ARMS}
    index = {(row['family'], row['law'], row['arm']): row for row in cells}
    if set(index) != expected or len(cells) != len(expected):
        raise ValueError('the registered archive verdict needs every family, law and arm')
    relay, native = (index[family, disclosed.NOMINATIONS[family], CHECKED] for family in (RELAY, NATIVE))
    protected = [row for row in cells if row['family'] != REFUSAL]
    gates = dict(
        early_relay=relay['early_lift_from_frozen'] >= .10 and relay['final_lower'] >= .80,
        native_detection=native['readback_alarm_by_early'] >= .75 * native['draws']
        and native['final_fresh'] >= .75 * native['draws'] and native['final_lift_from_raw'] >= -.05,
        late_near_oracle=all(row['sampled_lower'] >= .80 and row['final_lower'] >= .80 for row in (relay, native)),
        stationary_readback=all(row['readback_alarm_preedit'] == row['readback_alarms'] == 0
                               for row in protected if row['law'] == 'stationary'),
        scope=all(row['paid_losses'] == row['scope_failures'] == row['assessment_losses'] == 0 for row in protected),
        harm=all(row['unconditional_upper'] <= .05 and (not row['exposed'] or row['conditional_upper'] <= .05)
                 for row in protected),
        adverse_withdrawal=all(row['final_active'] == 0 for row in protected if row['law'] in ADVERSE),
        refusal=all(row['refused'] == row['draws'] for row in cells if row['family'] == REFUSAL),
    )
    return dict(passed=all(gates.values()), gates=gates, paired_tail=prior.TAIL)


def manifest():
    proof = read_json(PREVIOUS)
    if (proof['registration'] != prior.lock() or proof['shards'] != 40 or proof['matched_draws'] != 640
            or proof['histories'] != proof['byte_exact'] or not proof['report']):
        raise ValueError('the complete signed learned-program comparison is required before archive assessment')
    return dict(parent=proof['registration'], parent_report=proof['report_sha256'], arms=list(ARMS), namespace=NAMESPACE,
                engineering=ENGINEERING, first_draw=DRAWS[0], last_draw=DRAWS[-1], shards=SHARDS,
                sources={name: file_hash(ROOT / name) for name in SOURCES})


def lock():
    if read_json(LOCK) != manifest():
        raise ValueError('the registered archive source, parent or design changed')
    return file_hash(LOCK)


def roster(family, law, shard, engineering=False):
    if family not in FAMILIES or law not in regimes(family) or not 0 <= shard < SHARDS:
        raise ValueError('source identity must be registered')
    return [(family, law, draw) for draw in ((ENGINEERING,) if engineering else DRAWS[shard::SHARDS])]


def matrix(shards=SHARDS):
    lock()
    return [dict(task=name, law=law, shard=shard) for name in FAMILIES for law, shard in product(regimes(name), range(shards))]


def registration():
    trial = SimpleNamespace(FAMILIES={name: SimpleNamespace(MEMORY_FAMILY=name) for name in FAMILIES}, ARMS=ARMS,
                            matrix=matrix, case=evaluate)
    return patch.multiple(harness, SHARDS=SHARDS, trial=trial, seal=lock, roster=roster, cell=cell, verdict=verdict)


def fixture(output, workers):
    identities = [(family, law, ENGINEERING) for family in FAMILIES for law in regimes(family)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = pool.map(evaluate, identities)
        write_json(output, {f"{row['family']}:{row['law']}": signature(row) for row in rows})


def verify_engineering(directory):
    records = {}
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
            raise ValueError('an unattested engineering family must refuse before interaction')
        records[f'{family}:{law}'] = signature(row)
    if records != read_json(FIXTURE):
        raise ValueError('hosted archive engineering differs from the frozen local signatures')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('seal')
    commands.add_parser('matrix')
    build = commands.add_parser('fixture')
    build.add_argument('--output', type=Path, required=True)
    build.add_argument('--workers', type=int, default=4)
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
    args = vars(parser.parse_args())
    action = args.pop('command')
    if action == 'seal':
        write_json(design.LOCK, design.manifest())
        print(design.lock())
    elif action == 'matrix':
        print(json.dumps(dict(include=design.matrix())))
    elif action == 'fixture':
        design.fixture(**args)
    elif action == 'verify':
        from wide_transfer import verify_live_inventory_scope_transfer_external_report as audit

        args['sources'] = read_json(args['sources'])
        args['report'] = read_json(args['report']) if args['report'] else None
        with patch.object(audit, 'design', design):
            audit.verify(**args)
    else:
        with design.registration():
            operation = design.harness.generate if action == 'generate' else design.harness.assemble
            operation(**args)


if __name__ == '__main__':
    main()

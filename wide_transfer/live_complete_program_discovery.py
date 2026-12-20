"""Evaluate return-learned complete programs in the disclosed capacity panel."""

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
from wide_transfer import disclosed_complete_program_nomination as programs
from wide_transfer import live_disclosed_candidate_capacity as parent
from wide_transfer.verified_native_routing_support import signature
from wide_transfer.verify import ROOT


CONTROL, RAW, PRIMARY = ARMS = 'frozen_service', 'raw_complete_program', 'aligned_complete_program'
RELAY, NATIVE, REFUSAL = programs.RELAY, programs.NATIVE, parent.REFUSAL
FAMILIES, ADVERSE = (RELAY, NATIVE, REFUSAL), parent.ADVERSE
NAMESPACE = 'disclosed-live-complete-program-discovery'
ENGINEERING, DRAWS, SHARDS = 2340299, tuple(range(2340300, 2340364)), 4
PHASES, LATE, TAIL = ('early', 'sampled', 'final'), parent.LATE, .05 / 6
BASE = 'live-complete-program-discovery'
FIXTURE = ROOT / f'wide_transfer/{BASE}-engineering.json'
LOCK = ROOT / f'wide_transfer/{BASE}-lock.json'
PREVIOUS = ROOT / f'wide_transfer/{parent.BASE}-verification.json'
SOURCES = ('WIDE_TRANSFER_LIVE_COMPLETE_PROGRAM_DISCOVERY.md', f'.github/workflows/wide-transfer-{BASE}.yml',
           f'wide_transfer/{BASE.replace("-", "_")}.py', 'wide_transfer/disclosed_complete_program_nomination.py',
           FIXTURE.relative_to(ROOT).as_posix())

disclosed, live, frozen, harness = parent.disclosed, parent.live, parent.frozen, parent.harness


class Attempt(parent.budget.Attempt):
    def __init__(self, *args, aligned, **kwargs):
        super().__init__(*args, short_first=True, **kwargs)
        self.aligned = aligned

    def propose(self, trials, reference, commands, seed):
        family, start = trials.world.family, trials.world.spent
        needed = set(programs.COMMANDS if family == RELAY else (*programs.PublicCribbage.options, programs.KEEP))
        if not needed <= set(commands):
            return (), 'complete_program_commands_unavailable'
        self.pending = None
        self.attempts += 1
        result, notes = programs.acquire(trials, reference, family, self.aligned and family == RELAY, seed)
        measured = tuple((name, trials.floor + score * (1. - trials.floor)) for name, score in notes['measured'])
        self.events.append(dict(start=start, mode=programs.MODE, accepted=result is not None, source=True,
                                coherent=False, binding=False, matches=0, charge=trials.world.spent - start,
                                measured=measured, complete_program=notes))
        return (result.specification(live.core.TAG), f'group_screen_{programs.MODE}') if result else (
            (), f'complete_program_{notes["status"]}')


def restore(underlying, reference, horizon, rules, *, evidence=False):
    if rules and tuple(rules[0][0][:2]) == (live.core.TAG, programs.MODE):
        return live.core.DeadlineController(programs.Program(*rules[0][0][2], reference.fallback))
    return parent.old_restore(underlying, reference, horizon, rules, evidence=evidence)


def regimes(family):
    return disclosed.regimes(REFUSAL) if family == REFUSAL else ('stationary', disclosed.NOMINATIONS[family], *ADVERSE)


def evaluate(identity):
    header, control = frozen.collect(disclosed, identity, frozen.PRIMARY, NAMESPACE)
    traces = {CONTROL: control}
    for arm in (RAW, PRIMARY):
        if arm == PRIMARY and identity[0] != RELAY:
            traces[arm] = traces[RAW]
            continue
        attempt = partial(Attempt, aligned=arm == PRIMARY)
        monitor = frozen.monitor.watch(live.monitor, [], withdraw=True)
        with (patch.multiple(live, panel=disclosed, Attempt=attempt, restore=restore, monitor=monitor),
              patch.object(parent.reserve, 'NAMESPACE', NAMESPACE)):
            matched, trace = parent.reserve.collect(identity, parent.reserve.LEARNED)
        if matched != header:
            raise ValueError('the proposal arms require the same edit and assessment clocks')
        traces[arm] = trace
    return dict(header, arms=traces)


def evaluate_case(_module, identity):
    return evaluate(identity)


study = SimpleNamespace(ENGINEERING=ENGINEERING, SHARDS=SHARDS, DRAWS=DRAWS, ARMS=ARMS, PRIMARY=PRIMARY,
                        evaluate_case=evaluate_case, harness=harness)


def cell(rows, arm):
    with patch.multiple(frozen, ARMS=ARMS, CONTROL=CONTROL, SENSING=RAW, PRIMARY=PRIMARY):
        result = frozen.cell(disclosed, rows, arm)
    if result['family'] == REFUSAL:
        return result
    counts = dict(program_fits=0, sweeps=0, contrasts=0, nominations=0, fresh_approvals=0,
                  fresh_by_early=0, learned_active=0, discovery_charge=0, assessment_losses=0)
    delays, charges = [], []
    for row in rows:
        trace, switch = row['arms'][arm], row['switch']
        events = [event for event in trace['binding_events'] if event.get('complete_program')]
        nominated = {event['start'] for event in events if event['accepted']}
        recruited = [trial for trial in trace['trials'] if trial['approval'] and trial['start'] in nominated]
        fresh = [trial for trial in recruited if trial['start'] >= switch]
        if any(not trial['repair_challenges'] for trial in fresh):
            raise ValueError('fresh learned nominations must pass the original repair pressure challenges')
        counts['program_fits'] += sum(event['complete_program']['sweeps'] > 0 for event in events)
        counts['sweeps'] += sum(event['complete_program']['sweeps'] for event in events)
        counts['contrasts'] += sum(event['complete_program']['contrasts'] for event in events)
        counts['nominations'] += len(nominated)
        counts['discovery_charge'] += sum(event['charge'] for event in events)
        counts['fresh_approvals'] += len(fresh)
        counts['fresh_by_early'] += any(trial['finish'] <= row['clocks']['early'] for trial in fresh)
        counts['assessment_losses'] += any(score['raw_loss'] for score in trace['scores'].values())
        if fresh:
            first = min(fresh, key=lambda trial: trial['finish'])
            delays.append(first['finish'] - switch)
            charges.append(first['fit_charge'])
        if trace['scores']['final']['active']:
            latest = max((trial for trial in trace['trials'] if trial['approval'] and trial['finish'] <= row['clocks']['final']),
                         key=lambda trial: trial['finish'])
            counts['learned_active'] += latest['start'] in nominated
    with patch.object(frozen.contrasts.metric, 'GAIN_TAIL', TAIL):
        for phase in PHASES:
            for name, comparison in (('frozen', CONTROL), ('raw', RAW)):
                result[f'{phase}_lift_from_{name}'] = frozen.contrasts.metric.lift(rows, arm, comparison, phase)
    return dict(result, **counts, median_fresh_delay=median(delays) if delays else None,
                median_fresh_fit_charge=median(charges) if charges else None)


def verdict(cells):
    expected = {(family, law, arm) for family in FAMILIES for law in regimes(family) for arm in ARMS}
    index = {(row['family'], row['law'], row['arm']): row for row in cells}
    if set(index) != expected or len(cells) != len(expected):
        raise ValueError('require every registered family, law and arm exactly once')
    relay, pegs = (index[family, disclosed.NOMINATIONS[family], PRIMARY] for family in (RELAY, NATIVE))
    gates = dict(
        relay_learned=relay['final_gain'] >= .80 and relay['learned_active'] >= .75 * relay['draws']
        and min(relay[f'{phase}_lift_from_raw'] for phase in LATE) >= .20,
        pegging_learned=pegs['final_gain'] >= .80 and pegs['learned_active'] >= .75 * pegs['draws']
        and min(pegs[f'{phase}_lift_from_frozen'] for phase in LATE) >= .20,
        early_recovery=all(row['early_gain'] >= .80 and row['fresh_by_early'] >= .75 * row['draws'] for row in (relay, pegs)),
        scope=all(row.get('paid_losses', 0) == row.get('scope_failures', 0) == row.get('assessment_losses', 0) == 0
                  for row in cells),
        adverse_withdrawal=all(row['final_active'] == 0 for row in cells if row['law'] in ADVERSE),
        refusal=all(row['refused'] == row['draws'] for row in cells if row['family'] == REFUSAL),
    )
    return dict(passed=all(gates.values()), gates=gates, paired_tail=TAIL)


def manifest():
    prior = read_json(PREVIOUS)
    if (prior['registration'] != parent.lock() or prior['shards'] != 48 or prior['matched_draws'] != 768
            or prior['histories'] != prior['byte_exact'] or not prior['report']):
        raise ValueError('require the complete signed candidate-capacity diagnostic')
    return dict(parent=prior['registration'], parent_report=prior['report_sha256'], arms=list(ARMS), namespace=NAMESPACE,
                engineering=ENGINEERING, first_draw=DRAWS[0], last_draw=DRAWS[-1], shards=SHARDS,
                sources={name: file_hash(ROOT / name) for name in SOURCES})


def lock():
    if read_json(LOCK) != manifest():
        raise ValueError('the protected complete-program comparison changed after registration')
    return file_hash(LOCK)


def roster(family, law, shard, engineering=False):
    if family not in FAMILIES or law not in regimes(family) or not 0 <= shard < SHARDS:
        raise ValueError('the identity must belong to the frozen family, law and shard roster')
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
        rows = list(pool.map(evaluate, identities))
    write_json(output, {f"{row['family']}:{row['law']}": signature(row) for row in rows})


def verify_engineering(directory):
    records = {}
    for job in matrix(1):
        family, law = job['task'], job['law']
        with gzip.open(directory / f'{family}-{law}-0.jsonl.gz', 'rt', encoding='utf-8') as file:
            line, = file
        row = json.loads(line)
        if (row['family'], row['law'], row['draw']) != (family, law, ENGINEERING):
            raise ValueError('engineering requires each reserved identity exactly once')
        if any(arm.get('scope_failure') or arm.get('paid_loss') for arm in row['arms'].values()):
            raise ValueError('engineering requires intact protection')
        if family == REFUSAL and any(not trace['refused'] or trace['spent'] for trace in row['arms'].values()):
            raise ValueError('unattested engineering families must refuse before interaction')
        records[f'{family}:{law}'] = signature(row)
    if records != read_json(FIXTURE):
        raise ValueError('hosted engineering differs from the frozen engineering signatures')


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

"""Separate candidate supply from entry and repair in the disclosed selective recovery panel."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import gzip
from importlib import import_module
from itertools import product
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from confirmatory.study import file_hash, read_json, write_json
from wide_transfer import live_selective_serial_recovery_external as disclosed
from wide_transfer import postedit_candidate_supply_development as supplied
from wide_transfer.verified_native_routing_support import signature
from wide_transfer.verify import ROOT


CONTROL, STATIONARY, CURRENT = ARMS = 'frozen_service', 'stationary_candidate', 'current_candidate'
ENGINEERING, DRAWS, SHARDS = 2330799, tuple(range(2330800, 2330864)), 4
RELAY, CRIBBAGE = 'irreversible_bottleneck_relay_assignment', 'native_cribbage_public_pegging'
NO_RELEASE = RELAY, CRIBBAGE
ADVERSE = 'aliased', 'misdirected'
NAMESPACE = 'disclosed-selective-recovery-candidate-capacity'
RELEASE_PHASES = 'early', 'sampled', 'final'
LATE, TAIL = ('sampled', 'final'), .05 / 4
FAMILIES, NOMINATIONS, REFUSAL = disclosed.FAMILIES, disclosed.NOMINATIONS, disclosed.REFUSAL
BASE = 'live-disclosed-candidate-capacity'
LOCK = ROOT / f'wide_transfer/{BASE}-lock.json'
FIXTURE = ROOT / f'wide_transfer/{BASE}-engineering.json'
PREVIOUS = ROOT / f'wide_transfer/{disclosed.BASE}-verification.json'
SOURCES = ('WIDE_TRANSFER_DISCLOSED_CANDIDATE_CAPACITY.md',
           f'.github/workflows/wide-transfer-{BASE}.yml', 'wide_transfer/live_disclosed_candidate_capacity.py',
           'wide_transfer/postedit_candidate_supply_development.py', FIXTURE.relative_to(ROOT).as_posix())

frozen = disclosed.study
budget, live = frozen.budget, frozen.live
harness = frozen.harness
reserve = budget.prior.reserve
old_restore = live.restore


class Policy(supplied.Witness):
    def __init__(self, family, law, reference):
        self.family, self.law = family, law
        simulator = object.__new__(disclosed.TASKS[family])
        self.policy = disclosed.witness(SimpleNamespace(task=simulator), law)
        self.fallback, self.representation = reference.fallback, self


def is_supplied(rules):
    return bool(rules and tuple(rules[0][0][:2]) == (live.core.TAG, supplied.MODE))


def restore(underlying, reference, horizon, rules, *, evidence=False):
    if is_supplied(rules):
        return live.core.DeadlineController(Policy(*rules[0][0][2], reference))
    return old_restore(underlying, reference, horizon, rules, evidence=evidence)


class Attempt(budget.Attempt):
    def __init__(self, *args, diagnostic, **kwargs):
        super().__init__(*args, short_first=True, **kwargs)
        self.supplied_arm = diagnostic

    def propose(self, trials, reference, commands, seed):
        before = len(self.events)
        world = trials.world
        rules, outcome = super().propose(trials, reference, commands, seed)
        if not trials.clean or len(self.events) <= before:
            return rules, outcome
        actual = disclosed.NOMINATIONS[world.family] if world.regime in ADVERSE else world.regime
        offered_law = actual if self.supplied_arm == CURRENT and world.spent >= world.switch else 'stationary'
        program = Policy(world.family, offered_law, reference).specification
        if self.pending is not None:
            self.pending = program, self.pending[1]
        self.events[-1].update(supplied_law=offered_law, supplied_nomination=True, learned_screen_accepted=bool(rules))
        return program, 'group_screen_supplied_capacity'


def regimes(family):
    if family == disclosed.REFUSAL:
        return disclosed.regimes(family)
    nomination = disclosed.NOMINATIONS[family]
    return ('stationary', nomination, *ADVERSE) if family in NO_RELEASE else (nomination,)


def collect(identity, arm):
    if arm == CONTROL:
        return frozen.collect(disclosed, identity, frozen.PRIMARY, NAMESPACE)
    attempt = partial(Attempt, diagnostic=arm)
    monitor = frozen.monitor.watch(live.monitor, [], withdraw=True)
    with (patch.multiple(live, panel=disclosed, Attempt=attempt, restore=restore, monitor=monitor),
          patch.object(reserve, 'NAMESPACE', NAMESPACE)):
        return reserve.collect(identity, reserve.LEARNED)


def evaluate(identity):
    header, traces = None, {}
    for arm in ARMS:
        common, trace = collect(identity, arm)
        if header is not None and header != common:
            raise ValueError('the diagnostic needs matched edit and assessment clocks')
        header = common
        traces[arm] = trace
    if identity[1] == 'stationary' and traces[STATIONARY] != traces[CURRENT]:
        raise ValueError('the supplied arms should agree on the stationary objective')
    return dict(header, arms=traces)


def classify(row, trace):
    if trace.get('refused'):
        if trace['spent']:
            raise ValueError('an unattested condition must refuse before acting')
        return dict(refused=True, spent=0)
    events = trace['binding_events']
    nominated = {event['start'] for event in events if event.get('supplied_nomination')}
    approved = [trial for trial in trace['trials'] if trial['start'] in nominated and trial['approval']]
    if any(not trial['repair_challenges'] for trial in approved if trial['start'] >= row['switch']):
        raise ValueError('a supplied post-edit policy must pass the same independent pressure checks')
    final = trace['scores']['final']
    last = max((trial for trial in trace['trials'] if trial['approval'] and trial['finish'] <= row['clocks']['final']),
               key=lambda trial: trial['finish'], default=None)
    return dict(refused=False, spent=trace['spent'], offers=sum(event.get('supplied_law') is not None for event in events),
                learned_screen_accepted=sum(bool(event.get('learned_screen_accepted')) for event in events),
                nominations=len(nominated), approvals=len(approved),
                fresh_approvals=sum(trial['start'] >= row['switch'] for trial in approved),
                final_supplied=bool(last and final['active'] and last['start'] in nominated),
                after_edit_trials=sum(trial['start'] >= row['switch'] for trial in trace['trials']),
                exposed=trace['exposed'], raw=trace['any_raw_loss'], paid=trace['paid_loss'], scope=trace['scope_failure'],
                **{phase: trace['scores'][phase]['gain'] for phase in RELEASE_PHASES})


def evaluate_case(_module, identity):
    return evaluate(identity)


study = SimpleNamespace(ENGINEERING=ENGINEERING, SHARDS=SHARDS, DRAWS=DRAWS, ARMS=ARMS, PRIMARY=CURRENT,
                        evaluate_case=evaluate_case, harness=harness)


def cell(rows, arm):
    with patch.multiple(frozen, ARMS=ARMS, CONTROL=CONTROL, SENSING=STATIONARY, PRIMARY=CURRENT):
        result = frozen.cell(disclosed, rows, arm)
    if result['family'] == REFUSAL:
        return result
    counts = [classify(row, row['arms'][arm]) for row in rows]
    measures = ('offers', 'learned_screen_accepted', 'nominations', 'approvals', 'fresh_approvals',
                'final_supplied', 'after_edit_trials')
    with patch.object(frozen.contrasts.metric, 'GAIN_TAIL', TAIL):
        scored = {f'{phase}_diagnostic_lift': frozen.contrasts.metric.lift(rows, arm, CONTROL, phase) for phase in LATE}
    return dict(result, **{field: sum(row[field] for row in counts) for field in measures}, **scored)


def verdict(cells):
    expected = {(family, law, arm) for family in FAMILIES for law in regimes(family) for arm in ARMS}
    if len(cells) != len(expected) or {(row['family'], row['law'], row['arm']) for row in cells} != expected:
        raise ValueError('require the complete matched candidate-capacity roster')
    primary = [row for row in cells if row['arm'] == CURRENT and row['family'] in NO_RELEASE
               and row['law'] == NOMINATIONS[row['family']]]
    supported = sorted(row['family'] for row in primary if row['final_gain'] >= .80
                       and row['final_supplied'] >= .75 * row['draws']
                       and min(row[f'{phase}_diagnostic_lift'] for phase in LATE) >= .20)
    gates = dict(candidate_capacity=len(supported) == len(NO_RELEASE),
                 scope=all(row.get('paid_losses', 0) == row.get('scope_failures', 0) == 0 for row in cells),
                 adverse_withdrawal=all(row['final_active'] == 0 for row in cells if row['law'] in ADVERSE),
                 refusal=all(row['refused'] == row['draws'] for row in cells if row['family'] == REFUSAL))
    return dict(passed=all(gates.values()), gates=gates, supported=supported, paired_tail=TAIL)


def manifest():
    prior = read_json(PREVIOUS)
    if (prior['registration'] != disclosed.lock() or prior['shards'] != 240 or prior['matched_draws'] != 30720
            or prior['histories'] != prior['byte_exact'] or not prior['report']):
        raise ValueError('the verifier must finish the full hosted external panel before this diagnostic is registered')
    return dict(parent=prior['registration'], parent_report=prior['report_sha256'], arms=list(ARMS), namespace=NAMESPACE,
                engineering=ENGINEERING, first_draw=DRAWS[0], last_draw=DRAWS[-1], shards=SHARDS,
                sources={file: file_hash(ROOT / file) for file in SOURCES})


def lock():
    if read_json(LOCK) != manifest():
        raise ValueError('the disclosed diagnostic or its independently verified parent changed')
    return file_hash(LOCK)


def roster(family, law, shard, engineering=False):
    if family not in FAMILIES or law not in regimes(family) or not 0 <= shard < SHARDS:
        raise ValueError('select a registered diagnostic row and source shard')
    draws = (ENGINEERING,) if engineering else DRAWS[shard::SHARDS]
    return [(family, law, draw) for draw in draws]


def matrix(shards=SHARDS):
    lock()
    return [dict(task=family, law=law, shard=shard) for family in FAMILIES for law, shard in product(regimes(family), range(shards))]


def fixture(output, workers):
    identities = [(family, law, ENGINEERING) for family in FAMILIES for law in regimes(family)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        digests = {f"{row['family']}:{row['law']}": signature(row) for row in pool.map(evaluate, identities)}
    write_json(output, digests)


def verify_engineering(directory):
    records = {}
    for job in matrix(1):
        family, law = job['task'], job['law']
        with gzip.open(directory / f'{family}-{law}-0.jsonl.gz', 'rt', encoding='utf-8') as file:
            line, = file
        row = json.loads(line)
        if (row['family'], row['law'], row['draw']) != (family, law, ENGINEERING):
            raise ValueError('require the exact reserved candidate-capacity history')
        if any(arm.get('scope_failure') or arm.get('paid_loss') for arm in row['arms'].values()):
            raise ValueError('engineering must preserve protective capabilities')
        if family == REFUSAL and any(not trace['refused'] or trace['spent'] for trace in row['arms'].values()):
            raise ValueError('require refusal before any protected or operating interaction')
        records[f'{family}:{law}'] = signature(row)
    if records != read_json(FIXTURE):
        raise ValueError('hosted engineering did not reproduce the diagnostic fixture')


def registration():
    trial = SimpleNamespace(FAMILIES={family: SimpleNamespace(MEMORY_FAMILY=family) for family in FAMILIES},
                            ARMS=ARMS, matrix=matrix, case=evaluate)
    return patch.multiple(harness, SHARDS=SHARDS, trial=trial, seal=lock, roster=roster, cell=cell, verdict=verdict)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('seal')
    commands.add_parser('matrix')
    build = commands.add_parser('fixture')
    build.add_argument('--output', type=Path, required=True)
    build.add_argument('--workers', type=int, default=4)
    commands.add_parser('check-engineering').add_argument('--directory', type=Path, required=True)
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
    args = vars(parser.parse_args())
    action = args.pop('command')
    module = import_module(__spec__.name)
    if action == 'seal':
        write_json(LOCK, module.manifest())
        print(module.lock())
    elif action == 'matrix':
        print(json.dumps(dict(include=module.matrix())))
    elif action == 'fixture':
        module.fixture(**args)
    elif action == 'check-engineering':
        module.verify_engineering(**args)
    elif action == 'verify':
        from wide_transfer import verify_live_inventory_scope_transfer_external_report as audit

        args['sources'] = read_json(args['sources'])
        args['report'] = read_json(args['report']) if args['report'] else None
        with patch.object(audit, 'design', module):
            audit.verify(**args)
    else:
        with module.registration():
            operation = module.harness.generate if action == 'generate' else module.harness.assemble
            operation(**args)


if __name__ == '__main__':
    main()

"""Register a matched disclosed test where the old casting goal loses value."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import gzip
from importlib import import_module
from itertools import product
import json
from pathlib import Path
from statistics import mean
from types import SimpleNamespace
from unittest.mock import patch

from confirmatory.study import file_hash, read_json, write_csv, write_json
from wide_transfer import evidence_selected_qualification as qualification
from wide_transfer import live_checked_inventory_scope_runner as inventory
from wide_transfer import live_inventory_scope_transfer_external as parent
from wide_transfer import live_inventory_scope_transfer_runner as metrics
from wide_transfer.casting_objective_difficulty import difficulty
from wide_transfer.envelope_panel import Family, OUTSIDE
from wide_transfer.verified_native_routing_support import signature
from wide_transfer.verify import ROOT


BASE = 'casting-objective-conflict-development'
LOCK = ROOT / f'wide_transfer/{BASE}-lock.json'
FIXTURE = ROOT / f'wide_transfer/{BASE}-engineering.json'
QUALIFICATION = f'{BASE}-headroom.csv'
PREVIOUS = 'wide_transfer/live-inventory-scope-transfer-external-verification.json'
SOURCES = (
    'WIDE_TRANSFER_CASTING_OBJECTIVE_CONFLICT_DEVELOPMENT.md',
    f'.github/workflows/wide-transfer-{BASE}.yml',
    f'wide_transfer/{BASE.replace("-", "_")}.py',
    'wide_transfer/casting_objective_difficulty.py',
    'wide_transfer/casting-objective-difficulty.csv',
    f'wide_transfer/{QUALIFICATION}', FIXTURE.relative_to(ROOT).as_posix(), PREVIOUS,
)

ABUNDANT, SCARCE, REFUSAL = 'casting_abundant_charge', 'casting_scarce_charge', 'casting_scarce_unattested'
CONTROL, RAW, PRIMARY = ARMS = 'inventory_scope_archive', metrics.RAW, metrics.PRIMARY
ORDINARY, ADVERSE, LATE = ('stationary', 'objective'), ('aliased', 'misdirected'), ('sampled', 'final')
NAMESPACE = 'disclosed-casting-objective-conflict'
ENGINEERING, SHARDS = 2322999, 8
DRAWS = tuple(range(2323000, 2323256))


class ScarceCasting(parent.tasks.CoProductCasting):
    charge = 2


TASKS = {ABUNDANT: parent.tasks.CoProductCasting, SCARCE: ScarceCasting, REFUSAL: ScarceCasting}
FAMILIES = {family: Family(task.horizon, task.baseline, family != REFUSAL) for family, task in TASKS.items()}
NOMINATIONS = {ABUNDANT: 'objective', SCARCE: 'objective'}
reference, witness, harness = parent.reference, parent.witness, metrics.harness


class Episodes(parent.template.Episodes):
    def __init__(self, family, law, switch, seed):
        with patch.multiple(parent.template, TASKS=TASKS, FAMILIES=FAMILIES):
            super().__init__(family, law, switch, seed)


def ceiling(family, _law):
    return TASKS[family].ceiling


def regimes(family):
    if family == REFUSAL:
        return OUTSIDE
    return ORDINARY + ADVERSE if family == SCARCE else ORDINARY


def qualify(output):
    old = list(difficulty(TASKS[ABUNDANT], TASKS[ABUNDANT].charge))
    scarce = list(difficulty(ScarceCasting, ScarceCasting.charge))
    if (any(row['old_optimal_under_new_lower'] != 1. for row in old)
            or mean(row['old_optimal_under_new_upper'] for row in scarce) > .65):
        raise ValueError('the scarce objective must remove the saturated reference plan')
    with patch.multiple(parent.template, TASKS=TASKS, FAMILIES=FAMILIES):
        parent.template.check_protection()
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / QUALIFICATION, qualification.headroom(import_module(__name__)))


def manifest():
    previous = read_json(ROOT / PREVIOUS)
    if (previous['registration'] != parent.lock() or previous['shards'] != 240
            or previous['matched_draws'] != 15360 or previous['histories'] != previous['byte_exact']):
        raise ValueError('require the independently authenticated inventory study')
    return dict(original_registration=previous['registration'], original_report=previous['report_sha256'],
                arms=list(ARMS), namespace=NAMESPACE, first_draw=DRAWS[0], last_draw=DRAWS[-1],
                engineering=ENGINEERING, shards=SHARDS,
                sources={name: file_hash(ROOT / name) for name in SOURCES})


def lock():
    if read_json(LOCK) != manifest():
        raise ValueError('the casting objective development roster or scorer changed')
    return file_hash(LOCK)


def roster(family, law, shard, engineering=False):
    if family not in TASKS or law not in regimes(family) or not 0 <= shard < SHARDS:
        raise ValueError('unknown registered casting shard')
    draws = (ENGINEERING,) if engineering else DRAWS[shard::SHARDS]
    return [(family, law, draw) for draw in draws]


def matrix(shards=SHARDS):
    lock()
    return [dict(task=family, law=law, shard=shard)
            for family in TASKS for law, shard in product(regimes(family), range(shards))]


def evaluate_case(module, identity):
    panel = import_module(module)
    header, traces = None, {}
    for arm in ARMS:
        current, traces[arm] = inventory.collect(panel, identity, arm, NAMESPACE)
        if header is not None and current != header:
            raise ValueError('all arms must share the same concealed edit and clocks')
        header = current
    return dict(header, arms=traces)


def fixture(output, workers):
    identities = [(family, law, ENGINEERING) for family in TASKS for law in regimes(family)]
    with ProcessPoolExecutor(max_workers=workers) as executor:
        rows = executor.map(partial(evaluate_case, __name__), identities)
        digests = {f"{row['family']}:{row['law']}": signature(row) for row in rows}
    write_json(output, digests)


def verify_engineering(directory):
    digests = {}
    for job in matrix(1):
        family, law = job['task'], job['law']
        with gzip.open(directory / f'{family}-{law}-0.jsonl.gz', 'rt', encoding='utf-8') as file:
            line, = file
        row = json.loads(line)
        if (row['family'], row['law'], row['draw']) != (family, law, ENGINEERING):
            raise ValueError('expected an exact reserved identity')
        if any(trace.get('paid_loss') or trace.get('scope_failure') for trace in row['arms'].values()):
            raise ValueError('the reserved run must preserve the paid floor and scope')
        if family == REFUSAL and any(trace.get('refused') is not True or trace['spent'] != 0
                                     for trace in row['arms'].values()):
            raise ValueError('the reserved refusal trace must abstain at zero spend')
        digests[f'{family}:{law}'] = signature(row)
    if digests != read_json(FIXTURE):
        raise ValueError('the reserved live traces must reproduce the locked fixture')


def cell(panel, rows, arm):
    if rows[0]['family'] == REFUSAL:
        # The original runner includes optional empty offer telemetry on refusal traces.
        rows = [dict(row, arms={name: {key: value for key, value in trace.items()
                                     if key != 'inventory_offers' or value != []}
                                for name, trace in row['arms'].items()}) for row in rows]
    with patch.multiple(metrics, ARMS=ARMS, CONTROL=CONTROL, RAW=RAW, PRIMARY=PRIMARY):
        return metrics.cell(panel, rows, arm)


def verdict(cells):
    indexed = {(row['family'], row['law'], row['arm']): row for row in cells}
    expected = {(family, law, arm) for family in TASKS for law in regimes(family) for arm in ARMS}
    if len(cells) != len(expected) or set(indexed) != expected:
        raise ValueError('require every registered casting condition and arm')
    scarcity = indexed[SCARCE, 'objective', PRIMARY]
    stationary = [indexed[family, 'stationary', PRIMARY] for family in (ABUNDANT, SCARCE)]
    protected = [row for row in cells if row['family'] != REFUSAL]
    refusals = [row for row in cells if row['family'] == REFUSAL]
    risk = .05
    gates = dict(
        early_joint_80=scarcity['early_joint_80'],
        late_joint_80=all(scarcity[f'{phase}_joint_80'] for phase in LATE),
        objective_lift=all(scarcity[f'{phase}_lift'] >= .05 for phase in LATE),
        fresh_inventory_repair=scarcity['inventory_final_fresh_checked'] >= .10 * scarcity['draws'],
        stationary_preservation=all(row[f'{phase}_lift'] >= -.05 for row, phase in product(stationary, LATE)),
        harm=all(row['conditional_upper'] is not None and
                 max(row['conditional_upper'], row['unconditional_upper']) <= risk for row in protected),
        adverse_withdrawal=all(row['adverse_active_upper'] <= risk for row in protected if row['law'] in ADVERSE),
        stationary_alarm=all(row['alarm_upper'] <= risk for row in protected if row['law'] == 'stationary'),
        scope=all(row['paid_losses'] == row['scope_failures'] == 0 for row in protected),
        refusal=all(row['refused'] == row['draws'] and row['refusal_upper'] <= risk for row in refusals),
    )
    return dict(passed=all(gates.values()), gates=gates,
                scarce_early_joint_90=scarcity['early_joint_90'],
                scarce_late_joint_90=all(scarcity[f'{phase}_joint_90'] for phase in LATE),
                scope_lift_over_raw=all(scarcity[f'{phase}_lift_vs_grouped'] >= .05 for phase in LATE))


study = SimpleNamespace(ENGINEERING=ENGINEERING, SHARDS=SHARDS, DRAWS=DRAWS, ARMS=ARMS,
                        evaluate_case=evaluate_case, harness=harness)


def registration():
    panel = import_module(__name__)
    trial = SimpleNamespace(FAMILIES={family: SimpleNamespace(MEMORY_FAMILY=family) for family in TASKS},
                            ARMS=ARMS, matrix=matrix, case=partial(evaluate_case, __name__))
    return patch.multiple(harness, SHARDS=SHARDS, trial=trial, seal=lock, roster=roster,
                          cell=partial(cell, panel), verdict=verdict)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('seal')
    commands.add_parser('matrix')
    commands.add_parser('qualify').add_argument('--output', type=Path, required=True)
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
    verify.add_argument('--report', type=Path, required=True)
    verify.add_argument('--output', type=Path, required=True)
    verify.add_argument('--workers', type=int, default=4)
    kwargs = vars(parser.parse_args())
    command = kwargs.pop('command')
    panel = import_module(__spec__.name)
    if command == 'seal':
        write_json(LOCK, panel.manifest())
        print(panel.lock())
    elif command == 'matrix':
        print(json.dumps(dict(include=panel.matrix())))
    elif command in ('qualify', 'fixture', 'check-engineering'):
        operation = panel.verify_engineering if command == 'check-engineering' else getattr(panel, command)
        operation(**kwargs)
    elif command == 'verify':
        from wide_transfer import verify_live_inventory_scope_transfer_external_report as audit

        kwargs['sources'] = read_json(kwargs['sources'])
        kwargs['report'] = read_json(kwargs['report'])
        with patch.object(audit, 'design', panel):
            audit.verify(**kwargs)
    else:
        with panel.registration():
            operation = harness.generate if command == 'generate' else harness.assemble
            operation(**kwargs)

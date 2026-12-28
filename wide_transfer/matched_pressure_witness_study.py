"""Register the follow-up diagnosis of policy availability and admission costs."""

import argparse
from functools import cache
from itertools import product
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from confirmatory.study import file_hash, read_json, write_json
from wide_transfer import matched_pressure_transfer_external as previous
from wide_transfer import matched_pressure_witness_boundary as test
from wide_transfer import witness_audit_boundary as statistics
from wide_transfer.verify import ROOT


BASE = 'matched-pressure-witness-boundary'
NAMESPACE = 'disclosed-registered-matched-pressure-witness-boundary'
LEARNED, IMMEDIATE, DELAYED = ARMS = test.ARMS
SHARDS, ENGINEERING = 4, 2275799
DRAWS = tuple(range(2275800, 2276056))
FAMILIES, NOMINATIONS, REFUSAL = previous.FAMILIES, previous.NOMINATIONS, previous.REFUSAL
harness, regimes = previous.study.harness, previous.regimes
LOCK = ROOT / f'wide_transfer/{BASE}-lock.json'
PRECEDING = ROOT / 'wide_transfer/matched-pressure-transfer-external-verification.json'
REPORTING_LEDGER = 'wide_transfer/protected_research_ledger.py'
SOURCES = ('WIDE_TRANSFER_MATCHED_PRESSURE_WITNESS_BOUNDARY_PROTOCOL.md',
           'wide_transfer/matched_pressure_witness_study.py',
           'wide_transfer/matched_pressure_witness_boundary.py',
           'wide_transfer/verify_matched_pressure_witness_study.py',
           '.github/workflows/wide-transfer-matched-pressure-witness-boundary.yml',
           PRECEDING.relative_to(ROOT).as_posix())


def compare(identity):
    return test.compare(identity, NAMESPACE)


def evaluate_case(_design_name, identity):
    return compare(identity)


def cell(rows, arm):
    with patch.multiple(statistics, design=previous, FAMILIES=FAMILIES, NOMINATIONS=NOMINATIONS,
                        REFUSAL=REFUSAL, regimes=regimes):
        return statistics.cell(rows, arm)


def verdict(cells):
    with patch.multiple(statistics, design=previous, FAMILIES=FAMILIES, NOMINATIONS=NOMINATIONS,
                        REFUSAL=REFUSAL, regimes=regimes):
        summary = statistics.verdict(cells)
    direct = [row for row in cells if row['arm'] == IMMEDIATE and row['law'] == NOMINATIONS.get(row['family'])]
    gap = sum(row['final_candidate_availability_lift_lower'] >= .10 for row in direct)
    joint = sum(row['sampled_joint_80'] and row['final_joint_80'] for row in direct)
    early = sum(row['early_cost_of_discovery_lower'] >= .10 for row in direct)
    protections = all(arm['protected_scope'] and arm['refusal'] for arm in summary['arms'].values())
    return dict(summary, nominated_final_gap_cells=gap, nominated_joint_80=joint, nominated_discovery_charge_cells=early,
                gates=dict(candidate_availability=gap >= 3, supplied_joint_80=joint >= 3,
                           early_discovery_cost=early >= 2, protected_scope_and_refusal=protections))


def manifest():
    receipt = read_json(PRECEDING)
    registration = file_hash(previous.LOCK)
    if (receipt['registration'] != registration or receipt['shards'] != 240 or receipt['matched_draws'] != 30720
            or receipt['report'] != 16949017175 or receipt['histories'] != receipt['byte_exact']):
        raise ValueError('authenticate the preceding matched-pressure trial before registering this diagnostic')
    registered = read_json(previous.LOCK)
    learner = read_json(previous.frozen.LOCK)
    if registered['learner'] != file_hash(previous.frozen.LOCK):
        raise ValueError('the preceding learner seal changed')
    # The reporting-only ledger acquired the preceding assessment after the workflow finished.
    runtime = {path: digest for path, digest in learner['sources'].items() if path != REPORTING_LEDGER}
    frozen = {**runtime, **registered['sources']}
    if any(file_hash(ROOT / name) != digest for name, digest in frozen.items()):
        raise ValueError('the preceding learner or assessment implementation changed')
    return dict(preceding=registration, sources={name: file_hash(ROOT / name) for name in SOURCES})


@cache
def lock():
    if read_json(LOCK) != manifest():
        raise ValueError('the witness diagnostic no longer matches its registration')
    return file_hash(LOCK)


def matrix(shards=SHARDS):
    lock()
    return [dict(task=family, law=law, shard=shard) for family in FAMILIES
            for law, shard in product(regimes(family), range(shards))]


def roster(family, law, shard, engineering=False):
    if family not in FAMILIES or law not in regimes(family) or not 0 <= shard < SHARDS:
        raise ValueError('use the registered diagnostic family, law, and shard')
    selected = (ENGINEERING,) if engineering else DRAWS[shard::SHARDS]
    return [(family, law, draw) for draw in selected]


def registration(_design=None):
    trial = SimpleNamespace(FAMILIES={name: SimpleNamespace(MEMORY_FAMILY=name) for name in FAMILIES},
                            ARMS=ARMS, matrix=matrix, case=compare)
    return patch.multiple(harness, SHARDS=SHARDS, trial=trial, seal=lock, roster=roster, cell=cell, verdict=verdict)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest='command', required=True)
    commands.add_parser('seal')
    commands.add_parser('matrix')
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
    options = vars(cli.parse_args())
    operation = options.pop('command')
    if operation == 'seal':
        write_json(LOCK, manifest())
    elif operation == 'matrix':
        print(json.dumps(dict(include=matrix())))
    else:
        with registration():
            handler = harness.generate if operation == 'generate' else harness.assemble
            handler(**options)

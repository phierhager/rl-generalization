"""Register paired assignments for public histories that share a coarse key."""

import argparse
from functools import cache
from itertools import cycle, product
import json
from pathlib import Path
from statistics import mean
from types import SimpleNamespace
from unittest.mock import patch

from confirmatory.study import file_hash, read_json, write_json
from wide_transfer import retained_reading_assignment_development as development
from wide_transfer.panel import REGIMES
from wide_transfer.verify import ROOT


BASE = 'paired-history-assignment'
NAMESPACE = 'disclosed-registered-paired-history-assignment'
SHORT, PAIRED = ARMS = 'current_previous', 'paired_retained_reading'
ENGINEERING, SHARDS = 2278799, 4
DRAWS = tuple(range(2278800, 2279056))
PACKET, LOAD, FORECAST = (development.disclosed.catalogue()[0].PACKET,
                          development.disclosed.catalogue()[0].LOAD,
                          development.model.design.task_catalogue()[0].FORECAST)
FAMILIES = PACKET, LOAD, FORECAST
LOCK = ROOT / f'wide_transfer/{BASE}-lock.json'
PRIOR = ROOT / 'wide_transfer/repeated-history-transfer-external-verification.json'
DIAGNOSTICS = ('wide_transfer/history-return-teacher-diagnostic.csv',
               'wide_transfer/retained-reading-assignment-development.csv')
SOURCES = ('WIDE_TRANSFER_PAIRED_HISTORY_ASSIGNMENT_PROTOCOL.md',
           '.github/workflows/wide-transfer-paired-history-assignment.yml',
           'wide_transfer/paired_history_assignment_study.py', 'wide_transfer/verify_paired_history_assignment.py',
           'wide_transfer/retained_reading_assignment_development.py',
           'wide_transfer/history_return_teacher_diagnostic.py', PRIOR.relative_to(ROOT).as_posix(), *DIAGNOSTICS)
harness, metric = development.live.service.harness, development.live.service.metric


class PairedHistory(development.assignment.Repeated):
    """Keep pooled assignments and force contrast between finer public histories."""

    def start(self, observation):
        if not hasattr(self, 'schedule'):
            first = bool(self.random.getrandbits(1))
            self.schedule = cycle((first, not first))
        self.contrast = next(self.schedule)
        self.assignments, self.orders, self.fine = {}, {}, {}
        return development.model.unwrap(observation), None, None, None

    def advance(self, state, _command, observation):
        current, _, latest, earlier = state
        word = development.model.unwrap(observation)
        if word == current:
            return word, current, latest, earlier
        return word, current, current, latest

    def action(self, state, remaining, abort=False):
        if abort or not self.contrast:
            return super().action(state[:2], remaining, abort)
        coarse, earlier = state[:2], state[3]
        if coarse not in self.orders:
            self.orders[coarse] = self.random.sample(self.commands, len(self.commands))
            self.fine[coarse] = {}
        possible = self.fine[coarse]
        if earlier not in possible:
            possible[earlier] = self.orders[coarse][len(possible) % len(self.commands)]
        return possible[earlier]


def compare(identity):
    family, law, draw = identity
    options = ((SHORT, development.assignment.Repeated), (PAIRED, PairedHistory))
    results = development.fixed(identity, arms=options, namespace=NAMESPACE)
    return dict(task=family, family=family, law=law, draw=draw,
                arms={row['arm']: row for row in results})


def cell(rows, arm):
    case = [row['arms'][arm] for row in rows]
    matched = [row['arms'][SHORT] for row in rows]
    gains = [row['gain'] if row['gain'] is not None else 0. for row in case]
    baseline = [row['gain'] if row['gain'] is not None else 0. for row in matched]
    return dict(family=rows[0]['family'], law=rows[0]['law'], arm=arm, draws=len(rows),
                gain=mean(gains), gain_lower=metric.bounded_lower(gains),
                lift=mean(new - old for new, old in zip(gains, baseline, strict=True)),
                lift_lower=metric.bounded_lower([new - old for new, old in zip(gains, baseline, strict=True)]),
                scope=sum(row['scope'] or row['gain'] is None for row in case),
                matched_fitting_cost=all(row['training_charge'] == paired['training_charge']
                                         for row, paired in zip(case, matched, strict=True)),
                mean_fitting_charge=mean(row['training_charge'] for row in case),
                mean_assessment_charge=mean(row['assessment_charge'] for row in case),
                teacher_energy=mean(row['teacher_direction_energy'] for row in case),
                coverage_energy=mean(row['assignment_energy'] for row in case))


def verdict(cells):
    expected = set(product(FAMILIES, REGIMES, ARMS))
    if len(cells) != len(expected) or {(row['family'], row['law'], row['arm']) for row in cells} != expected:
        raise ValueError('supply all registered assignment, family and ordinary law cells')
    primary = [row for row in cells if row['arm'] == PAIRED]
    packet = [row for row in primary if row['family'] == PACKET]
    improvement = [row['law'] for row in packet if row['lift_lower'] >= .05]
    near_oracle = [row['law'] for row in packet if row['gain_lower'] >= .80]
    gates = dict(packet_transfer=len(improvement) >= 3 and 'objective' in improvement,
                 packet_80=len(near_oracle) >= 2,
                 preservation=all(row['lift_lower'] >= -.05 for row in primary if row['family'] != PACKET),
                 scope_and_matching=all(row['scope'] == 0 and row['matched_fitting_cost'] for row in cells))
    return dict(gates=gates, passed=all(gates.values()), improved_packet_laws=improvement,
                packet_80_laws=near_oracle)


def manifest():
    proof = read_json(PRIOR)
    previous = development.disclosed
    registry = read_json(previous.LOCK)
    frozen = read_json(previous.sealed.LOCK)
    if (proof['registration'] != file_hash(previous.LOCK) or proof['matched_draws'] != 30720
            or proof['report'] != 16954471142 or proof['histories'] != proof['byte_exact']
            or registry['learner'] != file_hash(previous.sealed.LOCK)):
        raise ValueError('authenticate the complete first assessment before the disclosed follow-up')
    sources = {name: digest for name, digest in {**frozen['sources'], **registry['sources']}.items()
               if name != 'wide_transfer/protected_research_ledger.py'}
    if any(file_hash(ROOT / name) != digest for name, digest in sources.items()):
        raise ValueError('require the verified learner and simulator implementation')
    return dict(preceding=proof['registration'], sources={name: file_hash(ROOT / name) for name in SOURCES})


@cache
def lock():
    if read_json(LOCK) != manifest():
        raise ValueError('the prospective paired-assignment comparison changed')
    return file_hash(LOCK)


def matrix(shards=SHARDS):
    lock()
    return [dict(task=family, law=law, shard=shard) for family, law, shard in product(FAMILIES, REGIMES, range(shards))]


def roster(family, law, shard, engineering=False):
    if family not in FAMILIES or law not in REGIMES or not 0 <= shard < SHARDS:
        raise ValueError('select a registered family, law and shard')
    selected = (ENGINEERING,) if engineering else DRAWS[shard::SHARDS]
    return [(family, law, draw) for draw in selected]


def registration():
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
    generate.add_argument('--workers', type=int, default=2)
    assemble = commands.add_parser('assemble')
    assemble.add_argument('--source', type=Path, required=True)
    assemble.add_argument('--output', type=Path, required=True)
    settings = vars(cli.parse_args())
    operation = settings.pop('command')
    if operation == 'seal':
        write_json(LOCK, manifest())
    elif operation == 'matrix':
        print(json.dumps(dict(include=matrix())))
    else:
        with registration():
            (harness.generate if operation == 'generate' else harness.assemble)(**settings)

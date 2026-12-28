"""Register a matched test of additive and joint return credit at two observed events."""

import argparse
from functools import cache
from itertools import product
import json
from pathlib import Path
from statistics import mean
from types import SimpleNamespace
from unittest.mock import patch

from confirmatory.study import file_hash, read_json, write_json
from wide_transfer import paired_event_return_development as development
from wide_transfer import paired_history_assignment_study as precedent
from wide_transfer.panel import REGIMES
from wide_transfer.verify import ROOT


BASE = 'paired-event-return'
NAMESPACE = 'disclosed-registered-paired-event-returns'
FOCUSED, ADDITIVE, JOINT = ARMS = development.ARMS
panel = development.panel
ENGINEERING, SHARDS = 2283699, 4
DRAWS = tuple(range(2283700, 2284212))
TAIL, MARGIN = .00005, .05
FAMILIES = tuple(panel.NOMINATIONS)
GRAPH = panel.catalogue()[0].CUT
LOCK = ROOT / f'wide_transfer/{BASE}-lock.json'
PRIOR = 'wide_transfer/adaptive-evidence-transfer-external-verification.json'
PILOT = 'wide_transfer/omission-localized-return-development.csv'
SOURCES = ('WIDE_TRANSFER_PAIRED_EVENT_RETURN_PROTOCOL.md', 'WIDE_TRANSFER_OMISSION_LOCALIZED_RETURN_DEVELOPMENT.md',
           f'.github/workflows/wide-transfer-{BASE}.yml', PRIOR, PILOT,
           'wide_transfer/paired_event_return_study.py', 'wide_transfer/verify_paired_event_return.py',
           'wide_transfer/paired_event_return_development.py', 'wide_transfer/omission_localized_return_development.py',
           'wide_transfer/event_age_memory_development.py', 'wide_transfer/event_vocabulary_development.py',
           'wide_transfer/reference_through_unknown_development.py', 'wide_transfer/stream_history_development.py')
harness, metric = precedent.harness, precedent.metric


def compare(identity):
    family, law, draw = identity
    outcomes = development.evaluate(identity, NAMESPACE)
    return dict(task=family, family=family, law=law, draw=draw, arms={row['arm']: row for row in outcomes})


def cell(rows, arm):
    items = [row['arms'][arm] for row in rows]
    gains = [item['gain'] if item['gain'] is not None else 0. for item in items]
    comparisons = {}
    with patch.object(metric, 'GAIN_TAIL', TAIL):
        for name, other in (('focus', FOCUSED), ('additive', ADDITIVE)):
            difference = [gain - (row['arms'][other]['gain'] if row['arms'][other]['gain'] is not None else 0.)
                          for gain, row in zip(gains, rows, strict=True)]
            comparisons.update({f'lift_vs_{name}': mean(difference), f'lower_vs_{name}': metric.bounded_lower(difference)})
        lower = metric.bounded_lower(gains)
    return dict(family=rows[0]['family'], law=rows[0]['law'], arm=arm, draws=len(rows),
                gain=mean(gains), gain_lower=lower, paired=sum(item['paired'] for item in items),
                mean_options=mean(item['pair_options'] for item in items),
                supported_resets=mean(item['supported_pairs'] for item in items),
                mean_fit_charge=mean(item['fitting_charge'] for item in items),
                mean_assessment_charge=mean(item['assessment_charge'] for item in items),
                scope=sum(item['scope'] or item['gain'] is None for item in items),
                matched=all(item['fitting_charge'] == row['arms'][FOCUSED]['fitting_charge']
                            for row, item in zip(rows, items, strict=True)), **comparisons)


def verdict(cells):
    expected = set(product(FAMILIES, REGIMES, ARMS))
    if len(cells) != len(expected) or {(row['family'], row['law'], row['arm']) for row in cells} != expected:
        raise ValueError('require every registered condition and arm')
    primary = [row for row in cells if row['arm'] == JOINT]
    graph = [row for row in primary if row['family'] == GRAPH]
    objective, = [row for row in graph if row['law'] == 'objective']
    graph_gain = [row['law'] for row in graph if row['lower_vs_focus'] >= MARGIN]
    graph_pairs = [row['law'] for row in graph if row['paired'] >= .75 * row['draws']]
    graph_80 = [row['law'] for row in graph if row['gain_lower'] >= .80]
    gates = dict(joint_credit=objective['lower_vs_additive'] >= MARGIN,
                 graph_improvement=len(graph_gain) >= 2,
                 pair_identification=len(graph_pairs) >= 3,
                 control_preservation=all(row['lower_vs_focus'] >= -MARGIN for row in primary if row['family'] != GRAPH),
                 graph_80=bool(graph_80), scope_and_cost=all(row['scope'] == 0 and row['matched'] for row in cells))
    return dict(gates=gates, passed=all(gates.values()), matched_pair_laws=graph_pairs,
                improved_graph_laws=graph_gain, graph_80_laws=graph_80)


def manifest():
    registration, receipt = panel.lock(), read_json(ROOT / PRIOR)
    if (receipt['registration'] != registration or receipt['report'] != 16960822363 or receipt['shards'] != 240
            or receipt['matched_draws'] != 30720 or receipt['histories'] != receipt['byte_exact']):
        raise ValueError('authenticate the full first assessment before the disclosed follow-up')
    if file_hash(ROOT / PILOT) != 'f9b9f81465ac83a3388dcdb0d068ad5eaae7e88aac138efcdf241c1157198825':
        raise ValueError('require the independently reproduced omission pilot')
    return dict(preceding=registration, sources={name: file_hash(ROOT / name) for name in SOURCES})


@cache
def lock():
    if read_json(LOCK) != manifest():
        raise ValueError('the prospective paired-event comparison changed')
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
    options = vars(cli.parse_args())
    operation = options.pop('operation')
    if operation == 'seal':
        write_json(LOCK, manifest())
    elif operation == 'matrix':
        print(json.dumps(dict(include=matrix())))
    else:
        with registration():
            (harness.generate if operation == 'generate' else harness.assemble)(**options)

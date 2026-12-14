"""Reproduce the disclosed comparison of graph repair at arbitrary edit clocks."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer import public_cue_spin_external as spin
from wide_transfer import public_cue_transfer_external_panel as other
from wide_transfer import public_graph_transfer_evaluation as study


NAMESPACE = 'disclosed-graph-live-scope'
CASES = (
    *product(('spin',), (spin.NAME,), spin.regimes(spin.NAME), range(2076660, 2076668)),
    *product(('other',), (other.tasks.TELEGRAPH, other.tasks.QUOTA), ('stationary', 'observation', 'misdirected'),
             range(2076670, 2076672)),
    *product(('other',), (other.REFUSAL,), other.regimes(other.REFUSAL), (2076672,)),
)


def compare(row):
    design, family, law, draw = row
    return study.compare(spin if design == 'spin' else other, (family, law, draw), namespace=NAMESPACE)


def summarize(records):
    expected = [(family, law, draw) for _, family, law, draw in CASES]
    if [(row['family'], row['law'], row['draw']) for row in records] != expected:
        raise ValueError('include all disclosed comparison histories in the original roster order')
    groups = defaultdict(list)
    for row in records:
        groups[row['family'], row['law']].append(row)
    cells = []
    for (family, law), rows in groups.items():
        for arm in study.ARMS:
            values = [row['arms'][arm] for row in rows]
            cell = dict(family=family, law=law, arm=arm, draws=len(values))
            if values[0].get('refused'):
                cells.append(dict(cell, refusals=sum(value['refused'] for value in values),
                                  spent=sum(value['spent'] for value in values)))
                continue
            recertified = [trial for value in values for trial in value['trials']
                           if trial['graph_archive'] == 'rebound' and trial['approval']]
            cells.append(dict(cell, early_offered=mean(value['scores']['early']['gain'] for value in values),
                              final_offered=mean(value['scores']['final']['gain'] for value in values),
                              cumulative_offered=mean(value['cumulative_gain'] for value in values),
                              final_active=sum(value['scores']['final']['active'] for value in values),
                              raw_loss_draws=sum(value['raw_loss'] for value in values),
                              paid_loss_draws=sum(value['paid_loss'] for value in values),
                              graph_rebindings=len(recertified),
                              pressure_alarms=sum(cause == 'sequence_pressure_loss' for value in values
                                                  for _, cause in value['alarms'])))
    return cells


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--records', type=Path)
    parser.add_argument('--workers', type=int, default=5)
    args = parser.parse_args()
    if args.records:
        with args.records.open(encoding='utf-8') as stream:
            rows = [json.loads(line) for line in stream]
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            rows = list(pool.map(compare, CASES))
    write_csv(args.output, summarize(rows))


if __name__ == '__main__':
    main()

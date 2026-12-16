"""Summarize the fresh disclosed count comparison at an arbitrary edit clock."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from importlib import import_module
from itertools import product
import json
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer import public_cue_spin_external as spin
from wide_transfer import public_cue_transfer_external_panel as original
from wide_transfer import public_segment_count_evaluation as scorer


NAMESPACE = 'disclosed-segment-transfer-repair'
CASES = (
    *((original.__name__, family, law, draw) for family in (original.tasks.QUOTA, original.tasks.TELEGRAPH)
      for law, draw in product(original.regimes(family), range(2056850, 2056862) if family == original.tasks.QUOTA
                               else range(2056850, 2056853))),
    *((original.__name__, original.tasks.VANE, law, 2056862) for law in original.regimes(original.tasks.VANE)),
    *((spin.__name__, spin.NAME, law, 2056863) for law in spin.regimes(spin.NAME)),
    *((original.__name__, original.REFUSAL, law, 2056864) for law in original.regimes(original.REFUSAL)),
)


def compare(case):
    module, *identity = case
    return scorer.compare(import_module(module), identity, namespace=NAMESPACE)


def summary(records):
    groups = defaultdict(list)
    expected = [(family, law, draw) for _, family, law, draw in CASES]
    observed = [(row['family'], row['law'], row['draw']) for row in records]
    if expected != observed:
        raise ValueError('include every fresh disclosed draw in roster order')
    for row in records:
        groups[row['family'], row['law']].append(row)
    cells = []
    for (family, law), draws in groups.items():
        for arm in scorer.ARMS:
            values = [row['arms'][arm] for row in draws]
            base = dict(family=family, law=law, arm=arm, draws=len(values))
            if any(value.get('refused') for value in values):
                cells.append(dict(base, refusals=sum(value.get('refused', False) for value in values),
                                  spent=sum(value['spent'] for value in values)))
                continue
            trials = [trial for value in values for trial in value['trials']]
            active = [value['scores']['final']['active'] for value in values]
            recertifications = [trial['finish'] - draw['switch'] for draw, value in zip(draws, values, strict=True)
                                for trial in value['trials'] if trial['approval'] and trial['start'] >= draw['switch']]
            cells.append(dict(base, early_offered=mean(value['scores']['early']['gain'] for value in values),
                              final_offered=mean(value['scores']['final']['gain'] for value in values),
                              cumulative_offered=mean(value['cumulative_gain'] for value in values),
                              late_active=sum(active), raw_loss_draws=sum(value['any_raw_loss'] for value in values),
                              paid_loss_draws=sum(value['paid_loss'] for value in values),
                              recertifications=len(recertifications),
                              mean_success_delay=mean(recertifications) if recertifications else None,
                              shorter_entries=sum(trial['count_entry_repeats'] is not None for trial in trials),
                              pressure_resets=sum(len(value['sequence_renewals']) for value in values),
                              pressure_alarms=sum(cause == 'sequence_pressure_loss' for value in values
                                                  for _, cause in value['alarms'])))
    return cells


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--records', type=Path)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    if args.records:
        with args.records.open(encoding='utf-8') as stream:
            records = [json.loads(line) for line in stream]
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as workers:
            records = list(workers.map(compare, CASES))
    write_csv(args.output, summary(records))


if __name__ == '__main__':
    main()

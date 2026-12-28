"""Archive prospectively paired tests of what predicts useful readout decisions."""

import argparse
from pathlib import Path
from statistics import mean
from unittest.mock import patch

from wide_transfer import local_effect_composition_study as intervals
from wide_transfer import ranking_feature_selection_study as previous
from wide_transfer import readout_decision_selection as trial
from wide_transfer.verify import ROOT


SHARDS = 8
LOCK = ROOT/'wide_transfer/readout-decision-selection-lock.json'
SOURCES = (
    'WIDE_TRANSFER_READOUT_DECISION_SELECTION.md',
    '.github/workflows/wide-transfer-readout-decision-selection.yml',
    'wide_transfer/readout_decision_selection.py',
    'wide_transfer/readout_decision_selection_study.py',
    'wide_transfer/ranking-feature-selection-lock.json',
    'wide_transfer/ranking_feature_selection.py',
    'wide_transfer/ranking_feature_selection_study.py',
    'wide_transfer/recurrent_randomized_service.py',
    'wide_transfer/sequential_readout_entry.py',
)
BASE_CELL, BASE_VERDICT = previous.cell, previous.verdict


def cell(rows, arm):
    result = BASE_CELL(rows, arm)
    arms = [row['arms'][arm] for row in rows]
    predictive = [row['arms']['prediction_error']['offered'] for row in rows]
    differences = [record['offered']-other for record, other in zip(arms, predictive, strict=True)]
    sample_losses = sum(any(raw < row['arms'][arm]['floor'] for _, raw, _, _ in row['selection'])
                        for row in rows) if arm == 'decision_return' else 0
    return dict(result, mean_charge=mean(record['charged'] for record in arms),
                mean_screening_charge=mean(record['screening_charge'] for record in arms),
                screening_raw_loss_draws=sample_losses,
                lift_over_prediction_lower=intervals.bounded_lower(differences))


def verdict(cells):
    original = BASE_VERDICT([dict(row, arm='evidence_selected') if row['arm'] == 'decision_return' else row
                             for row in cells])
    primary = [row for row in cells if row['arm'] == 'decision_return']
    predictive_preserved = all(row['lift_over_prediction_lower'] >= -.05 for row in primary)
    protected_screening = all(row['screening_raw_loss_draws'] == 0 for row in primary)
    return dict(original, passed=original['passed'] and predictive_preserved and protected_screening,
                prediction_preservation=predictive_preserved, protected_screening=protected_screening,
                ranking_lift_over_prediction_min=min(row['lift_over_prediction_lower'] for row in primary
                                                     if row['task']=='ranking'))


def registration():
    return patch.multiple(previous, SHARDS=SHARDS, LOCK=LOCK, SOURCES=SOURCES, trial=trial,
                          cell=cell, verdict=verdict)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    operations = parser.add_subparsers(dest='operation', required=True)
    generate = operations.add_parser('generate')
    generate.add_argument('--family', required=True)
    generate.add_argument('--law', required=True)
    generate.add_argument('--shard', type=int, required=True)
    generate.add_argument('--engineering', action='store_true')
    generate.add_argument('--workers', type=int, default=2)
    generate.add_argument('--output', type=Path, required=True)
    assemble = operations.add_parser('assemble')
    assemble.add_argument('--source', type=Path, required=True)
    assemble.add_argument('--output', type=Path, required=True)
    values = vars(parser.parse_args())
    operation = values.pop('operation')
    with registration():
        (previous.generate if operation == 'generate' else previous.assemble)(**values)


if __name__ == '__main__':
    main()

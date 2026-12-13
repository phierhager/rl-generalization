"""Test the same qualified learner on held-out histories with different structure."""

from importlib import import_module
from sys import modules
from unittest.mock import patch

from wide_transfer import persistent_event_external_study as runner
from wide_transfer import repeated_readout_external_evaluation as original
from wide_transfer.monitored_composition_evaluation import live_at
from wide_transfer.panel import REGIMES
from wide_transfer.stochastic_effects import lower_event


NAMESPACE = 'external-readout-structure-boundary'
DRAWS, ENGINEERING = tuple(range(1282000, 1283024)), 1283999
QUALIFICATION_SHARDS, REFUSAL_SHARDS = 64, 8
ARMS, EARLY = original.ARMS, original.EARLY
TAIL, PRIMARY = .005/3, ARMS[-1]
REQUIRED = 2


def early_fresh(row):
    clock, switch = row['early_clock'], row['switch']
    receipt = row['arms'][PRIMARY]['receipt']
    active = live_at(receipt['timeline'], clock)
    if active is None:
        return False
    previous = next(item for item in reversed(receipt['attempts']) if item['approved'] and item['finish'] <= clock)
    return previous['start'] >= switch


class Evaluation(original.Evaluation):
    def case(self, family, law, draw):
        row = super().case(family, law, draw)
        if self.families[family].qualified:
            row['arms'][PRIMARY]['scores'][EARLY]['early_current_law'] = early_fresh(row)
        return row

    def aggregate(self, family, law, rows):
        cells = super().aggregate(family, law, rows)
        if self.families[family].qualified and law == self.nominations.get(family):
            count = sum(row['arms'][PRIMARY]['scores'][EARLY]['early_current_law'] for row in rows)
            cell, = (cell for cell in cells if cell['arm'] == PRIMARY and cell['phase'] == EARLY)
            cell.update(early_current_law_releases=count, early_current_law_lower=lower_event(count, len(rows), TAIL))
        return cells


def verdict(cells, memory_family):
    inherited = original.verdict(cells, memory_family)
    nominations = [cell for cell in cells if cell['arm'] == PRIMARY and cell['phase'] == EARLY
                   and cell['regime'] in REGIMES and 'early_current_law_lower' in cell]
    if len(nominations) != 3:
        raise ValueError('each of the three nominated edits requires its early recovery result')
    early = [(cell['family'], cell['regime']) for cell in nominations
             if cell['oracle_80'] and cell['risk_pass'] and cell['early_current_law_lower'] >= .50]
    qualified = inherited['qualified_repeated_readouts'] and len(early) >= REQUIRED
    return dict(inherited, early_recovery_nominations=early, qualified_readout_boundary=qualified,
                boundary_gates=dict(unchanged_qualification=inherited['qualified_repeated_readouts'],
                                    early_current_law_recovery=len(early) >= REQUIRED))


def validate(panel, row, identity):
    original.validate(panel, row, identity)
    if panel.families[identity[0]].qualified and row['arms'][PRIMARY]['scores'][EARLY]['early_current_law'] != early_fresh(row):
        raise ValueError('early current-law activity must reproduce from the authenticated chronology')


def evaluate(identity, registration):
    panel = import_module(registration).PANEL
    row = panel.case(*identity)
    validate(panel, row, identity)
    return row


SETTINGS = dict(NAMESPACE=NAMESPACE, DRAWS=DRAWS, ENGINEERING=ENGINEERING, QUALIFICATION_SHARDS=QUALIFICATION_SHARDS,
                REFUSAL_SHARDS=REFUSAL_SHARDS, ARMS=ARMS, verdict=verdict, evaluate=evaluate)


def matrix(registration):
    with patch.multiple(runner, **SETTINGS):
        return runner.matrix(registration)


if __name__ == '__main__':
    with patch.multiple(runner, **SETTINGS):
        runner.main()

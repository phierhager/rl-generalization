"""Evaluate the fixed public-evidence portfolio on later selected tasks."""

from functools import partial
from unittest.mock import patch

from wide_transfer import combined_evidence_feedback as combined
from wide_transfer import observable_cycle_feedback as cycles
from wide_transfer import observable_cycle_study as cyclic
from wide_transfer import persistent_event_external_evaluation as criteria
from wide_transfer import persistent_event_recovery_development as original
from wide_transfer.panel import REGIMES
from wide_transfer.recurrent_replication_evaluation import check_incumbent
from wide_transfer.reset_role_evaluation import paired_lower


ARMS = 'original_portfolio', 'focused_acquisition', 'observed_cycle', 'combined_evidence'
BUILDERS = dict(zip(ARMS, (original.recovery.build, cycles.fallback_builder.focused,
                          partial(cycles.fit, observe=True), combined.build), strict=True))
LATE, EARLY, PHASES = criteria.LATE, criteria.EARLY, criteria.PHASES
CONFIG = dict(ARMS=ARMS, BUILDERS=BUILDERS, LIFT_TAIL=cyclic.previous.LIFT_TAIL)


def retry_scope(ledger, clock, active):
    attempts = [item for item in ledger['receipt']['attempts'] if item['finish'] <= clock]
    releases = [item for item in attempts if item['approved']]
    live = active and releases[-1]['fitted'].get('acquisition_retry', False)
    return dict(acquisition_retries=sum(item['fitted'].get('acquisition_retry', False) for item in attempts),
                retried_feedback_active=bool(live and cyclic.base.event.event_policy(releases[-1]['rules'])))


class Evaluation(cyclic.Evaluation):
    def __init__(self, *args, memory_family, nominations):
        super().__init__(*args, nominations=nominations)
        self.memory_family = memory_family

    def case(self, family, law, draw):
        with patch.multiple(cyclic, ARMS=ARMS, BUILDERS=BUILDERS, CONFIG=CONFIG):
            row = super().case(family, law, draw)
        if not self.families[family].qualified:
            return row
        for ledger in row['arms'].values():
            for phase, clock in zip(PHASES, (*row['clocks'], row['early_clock']), strict=True):
                score = ledger['scores'][phase]
                score.update(retry_scope(ledger, clock, score['active']))
        return row

    def aggregate(self, family, law, rows):
        with patch.multiple(cyclic, ARMS=ARMS, BUILDERS=BUILDERS, CONFIG=CONFIG):
            cells = super().aggregate(family, law, rows)
        if not self.families[family].qualified:
            return cells
        width = self.ceiling(family, law)-self.enforced_floor(family, law)
        for cell in cells:
            arm, phase = cell['arm'], cell['phase']
            scores = [row['arms'][arm]['scores'][phase] for row in rows]
            cell['acquisition_retries'] = sum(score['acquisition_retries'] for score in scores)
            cell['retried_feedback_active'] = sum(score['retried_feedback_active'] for score in scores)
            if arm == ARMS[-1] and phase in LATE and law in REGIMES:
                difference = [score['offered_value']-row['arms'][ARMS[0]]['scores'][phase]['offered_value']
                              for row, score in zip(rows, scores, strict=True)]
                cell['external_preservation_lower'] = paired_lower(difference, criteria.PRESERVATION_TAIL)/width
        return cells


def validate(panel, row, identity):
    with (patch.object(cyclic.base.reports, 'ARMS', ARMS),
          patch.object(cyclic.base.shared, 'verify', original.verify_receipt)):
        cyclic.base.reports.validate(panel, row, identity)
    if not panel.families[identity[0]].qualified:
        return
    if panel.nominations.get(identity[0]) == identity[1]:
        check_incumbent(row)
    for ledger in row['arms'].values():
        if not ledger['receipt']['cumulative_watch']:
            raise ValueError('all external arms require the original cumulative monitor')
        for phase, clock in zip(PHASES, (*row['clocks'], row['early_clock']), strict=True):
            score = ledger['scores'][phase]
            expected = dict(cyclic.cycle_scope(ledger, clock, row['switch'], score['active']),
                            **retry_scope(ledger, clock, score['active']))
            if any(score[key] != value for key, value in expected.items()):
                raise ValueError('external phase and acquisition counts must reproduce from the signed ledger')
    first = [row['arms'][arm]['receipt']['attempts'][0]['fitted'] for arm in ARMS[-2:]]
    if first[0].get('cyclic_fit_sha256') != first[1].get('cyclic_fit_sha256'):
        raise ValueError('the two cycle arms must use the same initial phase representation when supported')


def verdict(cells, memory_family):
    with patch.object(criteria, 'ARMS', ARMS):
        return criteria.verdict(cells, memory_family)

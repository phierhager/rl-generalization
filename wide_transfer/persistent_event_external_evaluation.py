"""Score the protected feedback portfolio on independently selected families."""

from unittest.mock import patch

from wide_transfer import persistent_event_feedback_development as history
from wide_transfer import persistent_event_recovery_development as portfolio
from wide_transfer import recurrent_replication_evaluation as replication
from wide_transfer import recurrent_screen_evaluation as screening
from wide_transfer.panel import REGIMES
from wide_transfer.reset_role_evaluation import paired_lower


ARMS, LATE, PHASES = portfolio.ARMS, portfolio.LATE, portfolio.PHASES
EARLY = history.EARLY
PRESERVATION = -.025
PRESERVATION_TAIL = .005 / (3 * len(REGIMES) * len(LATE))


class Evaluation(portfolio.Evaluation):
    def __init__(self, *args, memory_family, nominations):
        super().__init__(*args, nominations=nominations)
        self.memory_family = memory_family

    def aggregate(self, family, law, rows):
        with (patch.object(portfolio, 'MEMORY_FAMILY', self.memory_family),
              patch.object(history, 'MEMORY_FAMILY', self.memory_family)):
            cells = super().aggregate(family, law, rows)
        if not self.families[family].qualified or law not in REGIMES:
            return cells
        width = self.ceiling(family, law)-self.enforced_floor(family, law)
        assessed = [row['arms'] for row in rows]
        for cell in cells:
            if cell['arm'] != ARMS[-1] or cell['phase'] not in LATE:
                continue
            phase = cell['phase']
            contrasts = [arms[ARMS[-1]]['scores'][phase]['offered_value']-arms[ARMS[0]]['scores'][phase]['offered_value']
                         for arms in assessed]
            cell['external_preservation_lower'] = paired_lower(contrasts, PRESERVATION_TAIL)/width
        return cells


def validate(panel, row, identity):
    with patch.object(portfolio, 'PANEL', panel):
        portfolio.validate(row, identity)
    if panel.nominations.get(identity[0]) == identity[1]:
        replication.check_incumbent(row)


def verdict(cells, _memory_family):
    late = [cell for cell in cells if cell.get('phase') != EARLY]
    with patch.object(replication, 'ARMS', ARMS), patch.object(screening, 'ARMS', ARMS):
        result = replication.verdict(late)
    primary = [cell for cell in cells if cell.get('arm') == ARMS[-1] and cell['qualified'] and cell['regime'] in REGIMES]
    ordinary = [cell for cell in primary if cell['phase'] in LATE]
    early = [cell for cell in primary if cell['phase'] == EARLY]
    if len(ordinary) != 30 or len(early) != 15:
        raise ValueError('the external comparison requires all fifteen ordinary conditions at three clocks')
    failures = sorted((cell['family'], cell['regime'], cell['phase']) for cell in ordinary
                      if cell['external_preservation_lower'] < PRESERVATION)
    harm = sorted((cell['family'], cell['regime'], cell['phase']) for cell in ordinary if not cell['risk_pass'])
    attainment = {target: sum(cell['risk_pass'] and cell[f'oracle_{target}'] for cell in early) for target in (80, 90)}
    return dict(result, early_joint_80=attainment[80], early_joint_90=attainment[90],
                preservation_misses=failures, late_harm_misses=harm,
                passed=result['replication_with_adaptation'] and not (failures or harm))

"""Measure transfer of the frozen shorter phase repair on new families."""

from unittest.mock import patch

from wide_transfer import cyclic_archive_study as development


ARMS, EARLY, LATE = development.ARMS, development.EARLY, development.LATE
TAIL = .005 / (2 * 3 * len(development.EDITS))
DEADLINE_TAIL = .005 / (3 * len(development.EDITS))


class Evaluation(development.Evaluation):
    def aggregate(self, family, law, rows):
        with patch.multiple(development, CYCLIC=tuple(self.nominations), TAIL=TAIL, DEADLINE_TAIL=DEADLINE_TAIL):
            return super().aggregate(family, law, rows)


def validate(panel, row, identity):
    with patch.multiple(development, PANEL=panel, FAMILIES=panel.families):
        development.validate(row, identity)


def verdict(cells, memory_family):
    with patch.object(development.previous, 'ARMS', ARMS):
        inherited = development.previous.verdict(cells, memory_family)
    nominated = {(cell['family'], cell['regime']) for cell in cells
                 if cell['qualified'] and cell.get('nominated')}
    early = {(cell['family'], cell['regime']): cell for cell in cells
             if cell['qualified'] and cell['arm'] == ARMS[-1] and cell['phase'] == EARLY
             and (cell['family'], cell['regime']) in nominated}
    if len(nominated) != 3 or early.keys() != nominated:
        raise ValueError('every preregistered adaptation needs its frozen early assessment')
    fast = [key for key, cell in early.items() if cell['early_lift_full_refit_lower'] >= .10
            and cell['early_limit_cycle_lower'] >= .60]
    specific = [key for key, cell in early.items() if cell['early_lift_matched_shortlist_lower'] >= .05]
    early_safe = all(cell['unconditional_pass'] for cell in early.values())
    return dict(inherited, fast_repair=sorted(fast), archival_lift=sorted(specific), early_safety=early_safe,
                earlier_repair_transfers=early_safe and len(fast) >= 2,
                archival_benefit_transfers=early_safe and len(specific) >= 2,
                qualified_with_early_repair=inherited['passed'] and early_safe and len(fast) >= 2)

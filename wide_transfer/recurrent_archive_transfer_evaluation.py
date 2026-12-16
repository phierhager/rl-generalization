"""Assess the frozen archive-repair comparison on new qualifying environments."""

from functools import partial
from itertools import product
from statistics import mean
from unittest.mock import patch

from wide_transfer import recurrent_archive_transforms as archive
from wide_transfer import recurrent_archive_transforms_development as development
from wide_transfer import recurrent_context_transfer_evaluation as context
from wide_transfer import recurrent_context_transfer_study as checks
from wide_transfer import recurrent_failure_budget_development as lifecycle
from wide_transfer import recurrent_randomized_service as service
from wide_transfer.monitored_composition_evaluation import live_at
from wide_transfer.panel import REGIMES
from wide_transfer.reset_role_evaluation import paired_lower


ARMS = development.ARMS
PHASES = (*context.PHASES, context.EARLY_CLOCK)
EARLY = context.EARLY_CLOCK
EARLY_TAIL = .005 / (8 * len(ARMS) * 3 * len(context.LAWS))
EARLY_LIFT_TAIL = .005 / (3 * 3)
PRESERVATION_TAIL = .005 / (15 * len(context.PHASES))
TELEMETRY = ('archive_attempts', 'archive_charge', 'archive_selected', 'archive_released',
             'transformed_active_after_edit')


def reuse_at(row, ledger, moment):
    attempts = [entry for entry in ledger['receipt']['attempts'] if entry['finish'] <= moment]
    fitted = [entry['fitted'] for entry in attempts]
    ticket = live_at(ledger['timeline'], moment)
    live = next((entry for entry in reversed(attempts) if entry['approved']), None)
    return dict(archive_attempts=sum(bool(item.get('archive_candidates')) for item in fitted),
                archive_charge=sum(item.get('archive_charge', 0) for item in fitted),
                archive_selected=sum(item.get('archive_selected', False) for item in fitted),
                archive_released=sum(entry['approved'] and entry['fitted'].get('archive_selected', False)
                                      for entry in attempts),
                transformed_active_after_edit=bool(ticket is not None and live is not None and
                                                   live['start'] >= row['switch'] and
                                                   live['fitted'].get('archive_changed', False)))


class Evaluation(context.Evaluation):
    def case(self, family, law, draw):
        replay = archive.Replay(lifecycle.short_admission)
        builders = dict(zip(ARMS, (service.build, partial(replay.build, transform=False),
                                   partial(replay.build, transform=True)), strict=True))
        with (patch.object(context, 'ARMS', ARMS), patch.object(context, 'BUILDERS', builders),
              patch.object(context, 'control', service.control), patch.object(lifecycle, 'short_admission', replay.remember)):
            row = super().case(family, law, draw)
        if self.families[family].qualified:
            for ledger in row['arms'].values():
                for phase, moment in zip(PHASES, (*row['clocks'], row['early_clock']), strict=True):
                    ledger['scores'][phase].update(reuse_at(row, ledger, moment))
        return row

    def aggregate(self, family, law, rows):
        with patch.object(context, 'ARMS', ARMS), patch.object(context, 'EARLY_TAIL', EARLY_TAIL):
            cells = super().aggregate(family, law, rows)
        for cell in cells:
            if not cell['qualified']:
                continue
            arm, phase = cell['arm'], cell['phase']
            scores = [row['arms'][arm]['scores'][phase] for row in rows]
            cell.update({key: sum(score[key] for score in scores) for key in TELEMETRY})
            if arm != ARMS[-1] or law not in REGIMES:
                continue
            offers = [score['offered_value'] for score in scores]
            width = mean(row['ceiling']-row['baseline']['value'] for row in rows)
            if width <= 0.:
                raise ValueError('a qualifying family must offer positive oracle headroom')

            def difference(comparator):
                control = [row['arms'][comparator]['scores'][phase]['offered_value'] for row in rows]
                return [candidate-reference for candidate, reference in zip(offers, control, strict=True)]

            if phase == EARLY and self.nominations.get(family) == law:
                gain = [offer-row['baseline']['value'] for offer, row in zip(offers, rows, strict=True)]
                cell['early_gain_fraction_lower'] = paired_lower(gain, EARLY_LIFT_TAIL)/width
                for comparator in ARMS[:-1]:
                    diffs = difference(comparator)
                    cell[f'early_lift_over_{comparator}'] = mean(diffs)/width
                    cell[f'early_lift_over_{comparator}_lower'] = paired_lower(diffs, EARLY_LIFT_TAIL)/width
            elif phase in context.PHASES:
                cell['preservation_fraction_lower'] = paired_lower(difference(ARMS[0]), PRESERVATION_TAIL)/width
        return cells


def validate(panel, row, identity):
    if not panel.families[identity[0]].qualified:
        with patch.object(checks, 'ARMS', ARMS):
            checks.validate(panel, row, identity)
        return
    development.validate(panel, row, identity)
    for ledger in row['arms'].values():
        for phase, moment in zip(PHASES, (*row['clocks'], row['early_clock']), strict=True):
            if any(ledger['scores'][phase][key] != value for key, value in reuse_at(row, ledger, moment).items()):
                raise ValueError('archive charges and releases must reproduce from the chronological ledger')


def verdict(cells):
    late = [cell for cell in cells if cell.get('phase') != EARLY]
    with patch.object(context.screening, 'ARMS', ARMS), patch.object(context.replication, 'ARMS', ARMS):
        result = context.replication.verdict(late)
    early = [cell for cell in cells if cell.get('phase') == EARLY and cell['arm'] == ARMS[-1] and cell['regime'] in REGIMES]
    nominated = [cell for cell in early if 'early_gain_fraction_lower' in cell]
    if len(early) != 15 or len(nominated) != 3:
        raise ValueError('the external report must cover all ordinary cells and the three nominations')
    transferred = sorted((cell['family'], cell['regime']) for cell in nominated if (
        cell['risk_pass'] and cell['transformed_active_after_edit'] > 0 and cell['early_gain_fraction_lower'] >= .35
        and cell['early_lift_over_fresh_history_lower'] >= .20 and cell['early_lift_over_archive_recheck_lower'] >= .15))
    late_misses = sorted((cell['family'], cell['regime'], cell['phase']) for cell in late if (
        cell['qualified'] and cell['arm'] == ARMS[-1] and cell['regime'] in REGIMES and cell['preservation_fraction_lower'] < -.025))
    count = {target: sum(cell['risk_pass'] and cell[f'oracle_{target}'] for cell in early) for target in (80, 90)}
    return dict(result, archive_early_transfer=transferred, late_preservation_misses=late_misses,
                early_joint_80=count[80], early_joint_90=count[90],
                passed=result['replication_with_adaptation'] and len(transferred) >= 2 and not late_misses)

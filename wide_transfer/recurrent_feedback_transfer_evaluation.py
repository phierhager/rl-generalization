"""Qualify the frozen reached-observation feedback proposer on external tasks."""

from functools import partial
from unittest.mock import patch

from wide_transfer import recurrent_context_transfer_evaluation as context
from wide_transfer import recurrent_context_transfer_study as prior
from wide_transfer import recurrent_feedback_expansion as feedback
from wide_transfer.history_repair_study import tuples
from wide_transfer.monitored_composition_evaluation import live_at
from wide_transfer.panel import REGIMES


ARMS = 'supported_memory', 'reached_feedback'
PHASES = (*context.PHASES, context.EARLY_CLOCK)
BUILDERS = dict(zip(ARMS, (context.balanced, partial(feedback.proposal, reachable=True)), strict=True))


def feedback_at(ledger, moment):
    attempts = [attempt for attempt in ledger['receipt']['attempts'] if attempt['finish'] <= moment]
    fits = [attempt['fitted'] for attempt in attempts]
    ticket = live_at(ledger['timeline'], moment)
    approved = next((attempt for attempt in reversed(attempts) if attempt['approved']), None)
    active = (ticket is not None and approved is not None and tuples(ticket[1]) == tuples(approved['rules'])
              and approved['fitted'].get('feedback_revisions', 0) > 0
              and any(key[0] == 0 for key, _ in ticket[1]))
    return dict(feedback_charge=sum(fit.get('feedback_charge', 0) for fit in fits),
                feedback_revisions=sum(fit.get('feedback_revisions', 0) for fit in fits), feedback_active=active)


class Evaluation(context.Evaluation):
    def case(self, family, law, draw):
        with patch.object(context, 'ARMS', ARMS), patch.object(context, 'BUILDERS', BUILDERS):
            row = super().case(family, law, draw)
        if self.families[family].qualified:
            for ledger in row['arms'].values():
                for phase, moment in zip(PHASES, (*row['clocks'], row['early_clock']), strict=True):
                    ledger['scores'][phase].update(feedback_at(ledger, moment))
        return row

    def aggregate(self, family, law, rows):
        with patch.object(context, 'ARMS', ARMS):
            cells = super().aggregate(family, law, rows)
        for cell in cells:
            if cell['qualified']:
                scores = [row['arms'][cell['arm']]['scores'][cell['phase']] for row in rows]
                cell.update(feedback_charge=sum(score['feedback_charge'] for score in scores),
                            feedback_revisions=sum(score['feedback_revisions'] for score in scores),
                            feedback_active=sum(score['feedback_active'] for score in scores))
        return cells


def validate(panel, row, identity):
    with patch.object(prior, 'ARMS', ARMS):
        prior.validate(panel, row, identity)
    if panel.families[identity[0]].qualified:
        for ledger in row['arms'].values():
            for phase, moment in zip(PHASES, (*row['clocks'], row['early_clock']), strict=True):
                fields = feedback_at(ledger, moment)
                if any(ledger['scores'][phase][key] != value for key, value in fields.items()):
                    raise ValueError('feedback proposals must preserve their original chronological fitting charges')


def verdict(cells):
    late = [cell for cell in cells if cell.get('phase') != context.EARLY_CLOCK]
    with patch.object(context.screening, 'ARMS', ARMS), patch.object(context.replication, 'ARMS', ARMS):
        result = context.replication.verdict(late)
    early = [cell for cell in cells if cell.get('phase') == context.EARLY_CLOCK and cell['arm'] == ARMS[-1]
             and cell['regime'] in REGIMES]
    if len(early) != 15:
        raise ValueError('the independent early clock must include every ordinary condition')
    active = {(cell['family'], cell['regime'], cell['phase']) for cell in late
              if cell['qualified'] and cell['arm']==ARMS[-1] and cell['feedback_active'] > 0}
    feedback_families = {family for family, regime in result['improved']
                         if all((family, regime, phase) in active for phase in context.PHASES)}
    early_count = {target: sum(cell['risk_pass'] and cell[f'oracle_{target}'] for cell in early) for target in (80, 90)}
    separate = len(feedback_families) >= 2
    return dict(result, feedback_lift_families=sorted(feedback_families), feedback_transfer=separate,
                early_joint_80=early_count[80], early_joint_90=early_count[90],
                passed=result['replication_with_adaptation'] and separate and result['final_preservation']==15)

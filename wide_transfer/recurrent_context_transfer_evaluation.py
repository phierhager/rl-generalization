"""Assess the frozen balanced context learner under the original protected lifecycle."""

from functools import partial
from random import Random
from statistics import mean
from unittest.mock import patch

from wide_transfer import recurrent_option_evaluation as option
from wide_transfer import recurrent_pressure_admission_development as admission
from wide_transfer import recurrent_replication_evaluation as replication
from wide_transfer import recurrent_screen_evaluation as screening
from wide_transfer.history_repair_study import tuples
from wide_transfer.monitored_composition_evaluation import live_at
from wide_transfer.panel import REGIMES
from wide_transfer.recurrent_context_support import propose
from wide_transfer.recurrent_global_screen import surveyed_proposal
from wide_transfer.recurrent_memory_recovery import EARLY_CONTEXT, control as memory_control, memory_rules
from wide_transfer.reset_role_evaluation import paired_lower
from wide_transfer.scope_monitor_evaluation import LAWS
from wide_transfer.study import upper_binomial
from wide_transfer.triggered_audit_transfer import PHASES


ARMS = 'survey', 'supported_balanced'
EARLY_WINDOW = 16_384
EARLY_CLOCK = 'early_recovery'
EARLY_TAIL = .005/(8 * len(ARMS) * 3 * len(LAWS))


def encode(rules):
    if not memory_rules(rules):
        return rules
    header, otherwise, when = rules
    return ((*header, False), otherwise), ((*header, True), when)


def decode(encoded):
    rules = tuples(encoded)
    if not rules or not isinstance(rules[0][0], tuple) or rules[0][0][0] != EARLY_CONTEXT:
        return rules
    (left, otherwise), (right, when) = rules
    if left[:-1] != right[:-1] or left[-1] is not False or right[-1] is not True or left[1] not in (0, 1):
        raise ValueError('a memory option requires two complementary programs on the first two readings')
    return left[:-1], otherwise, when


def control(reference, horizon, rules, *, evidence=False):
    return memory_control(reference, horizon, decode(rules), evidence=evidence)


def balanced(world, *args):
    choices, status, receipt = propose(world, *args, balanced=True)
    # The common receipt verifier needs exhaustive fitting charges. The original
    # memory log separates its pressure screen and groups remaining fit costs.
    scope = receipt['memory_screen']
    fit = world.spent - receipt['start'] - receipt['global_charge'] - scope
    if fit < receipt['memory_source']:
        raise ValueError('all memory source interactions must be charged to fitting')
    return tuple((gain, name, encode(rules)) for gain, name, rules in choices), status, dict(
        receipt, fit_charge=fit, scope_charge=scope)


BUILDERS = dict(zip(ARMS, (surveyed_proposal, balanced), strict=True))


def early_clock(seed, switch):
    return switch + Random(f'early-context-recovery:{seed}').randrange(EARLY_WINDOW)


def scope_at(ledger, time):
    ticket = live_at(ledger['timeline'], time)
    attempts = [attempt for attempt in ledger['receipt']['attempts'] if attempt['finish'] <= time]
    return dict(memory_active=ticket is not None and memory_rules(decode(ticket[1])),
                context_eligible=any(attempt['fitted'].get('context_eligible', False) for attempt in attempts),
                context_charge=sum(attempt['fitted'].get('memory_source', 0) for attempt in attempts))


class Evaluation(replication.Evaluation):
    def case(self, family, law, draw):
        with (patch.object(screening, 'ARMS', ARMS), patch.object(screening, 'BUILDERS', BUILDERS),
              patch.object(admission, 'control', control), patch.object(option, 'control', control)):
            row = super().case(family, law, draw)
            if not self.families[family].qualified:
                return row
            seed = f'{self.namespace}:{family}:{draw}'
            clock = early_clock(seed, row['switch'])
            row['early_clock'] = clock
            baseline = row['baseline']
            available = {None: baseline}
            for ledger in row['arms'].values():
                for phase, moment in zip(PHASES, row['clocks'], strict=True):
                    ledger['scores'][phase].update(scope_at(ledger, moment))
                ticket = live_at(ledger['timeline'], clock)
                share = live_at(ledger['receipt']['release_probability'], clock)
                if ticket not in available:
                    available[ticket] = self.assess_ticket(family, law, f'{seed}:early', ticket)
                measured = available[ticket]
                offered = ticket is not None and Random(f'fresh-guarded-role:{seed}:{EARLY_CLOCK}').random() < share
                ledger['scores'][EARLY_CLOCK] = dict(active=ticket is not None, operation=share, guarded=measured,
                    offered_value=baseline['value']+share*(measured['value']-baseline['value']),
                    offered_harm=offered and measured['harm'], offered_disagreement=offered and measured['exposed'],
                    early_losses=any(loss <= clock for loss in ledger['live_losses']), **scope_at(ledger, clock))
            return row

    def aggregate(self, family, law, rows):
        with patch.object(screening, 'ARMS', ARMS), patch.object(replication, 'ARMS', ARMS):
            cells = super().aggregate(family, law, rows)
        if not self.families[family].qualified:
            return cells
        for cell in cells:
            scores = [row['arms'][cell['arm']]['scores'][cell['phase']] for row in rows]
            cell.update(scope_summary(scores))
        cells.extend(self.early_cells(family, law, rows))
        return cells

    def early_cells(self, family, law, rows):
        total = len(rows)
        baseline = [row['baseline']['value'] for row in rows]
        width = [row['ceiling']-base for row, base in zip(rows, baseline, strict=True)]
        witness = [row['witness']['value']-base for row, base in zip(rows, baseline, strict=True)]
        cells = []
        for arm in ARMS:
            scores = [row['arms'][arm]['scores'][EARLY_CLOCK] for row in rows]
            gains = [score['offered_value']-base for score, base in zip(scores, baseline, strict=True)]
            harm = sum(score['offered_harm'] for score in scores)
            exposure = sum(score['offered_disagreement'] for score in scores)
            joint = sum(score['offered_harm'] and score['offered_disagreement'] for score in scores)
            unconditional = upper_binomial(harm, total, EARLY_TAIL)
            direct = sum(score['early_losses'] for score in scores)
            direct_upper = upper_binomial(direct, total, EARLY_TAIL)
            paid = upper_binomial(sum(row['arms'][arm]['paid'] for row in rows), total, EARLY_TAIL)
            conditional = upper_binomial(joint, exposure, EARLY_TAIL) if exposure else None
            risk = max(unconditional, direct_upper, paid) <= screening.RISK
            cell = dict(family=family, regime=law, arm=arm, phase=EARLY_CLOCK, draws=total, qualified=True,
                        oracle_gain_fraction=mean(gains)/mean(width) if mean(width) > 0. else None,
                        offered_gain=mean(gains), gain_lower=paired_lower(gains, EARLY_TAIL),
                        feasible_lower=paired_lower(witness, EARLY_TAIL), active=sum(score['active'] for score in scores),
                        fresh_harm=harm, fresh_exposed=exposure, fresh_harm_upper=unconditional,
                        direct_loss_draws=direct, direct_loss_upper=direct_upper, paid_upper=paid,
                        conditional_upper=conditional, unconditional_pass=risk,
                        risk_pass=risk and conditional is not None and conditional <= screening.RISK, **scope_summary(scores))
            for target in (80, 90):
                margin = paired_lower([gain-target/100*bound for gain, bound in zip(gains, width, strict=True)], EARLY_TAIL)
                cell[f'oracle_{target}'] = cell['feasible_lower'] > 0. and margin >= 0.
            cells.append(cell)
        return cells


def scope_summary(scores):
    return dict(memory_active=sum(score['memory_active'] for score in scores),
                context_eligible=sum(score['context_eligible'] for score in scores),
                context_charge=sum(score['context_charge'] for score in scores))


def verdict(cells, memory_family):
    late = [cell for cell in cells if cell.get('phase') != EARLY_CLOCK]
    with patch.object(screening, 'ARMS', ARMS), patch.object(replication, 'ARMS', ARMS):
        outcome = replication.verdict(late)
    memory_test = [cell for cell in late if cell['qualified'] and cell['arm'] == ARMS[-1]
                   and cell['family'] == memory_family and cell.get('nominated')]
    if len(memory_test) != len(PHASES):
        raise ValueError('the supported memory family must supply its nominated edit at both registered clocks')
    lift = all(cell['paired_gain_lower'] >= screening.LIFT and cell['risk_pass'] and cell['memory_active'] > 0
               for cell in memory_test)
    early = [cell for cell in cells if cell.get('phase') == EARLY_CLOCK and cell['arm'] == ARMS[-1]
             and cell['regime'] in REGIMES]
    if len(early) != 15:
        raise ValueError('the early recovery report must preserve all fifteen ordinary conditions')
    return dict(outcome, memory_family=memory_family, memory_transfer=lift,
                early_joint_80=sum(cell['risk_pass'] and cell['oracle_80'] for cell in early),
                early_joint_90=sum(cell['risk_pass'] and cell['oracle_90'] for cell in early),
                passed=outcome['replication_with_adaptation'] and lift and outcome['inherited']['final_preservation'] == 15)

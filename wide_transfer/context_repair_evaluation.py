"""Score context-balanced exploration and repeated execution under the same clocks."""

from copy import copy
from itertools import product
from random import Random
from statistics import mean

from wide_transfer.context_repair import ARMS, context_ticket, controller, run
from wide_transfer.core import episode
from wide_transfer.decision_guard import EvidenceEpisodes, observed_changes
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.guarded_evaluation import ARMS as SCORE_ARMS, Evaluation as GuardedEvaluation
from wide_transfer.guarded_transfer import OPERATIONAL
from wide_transfer.history_repair_evaluation import MINIMUM_GAIN, PRESERVATION, RISK_LIMIT, responses
from wide_transfer.monitored_composition_evaluation import live_at
from wide_transfer.panel import REGIMES
from wide_transfer.reset_role_evaluation import paired_lower, schedule
from wide_transfer.scope_monitor_evaluation import MISDIRECTED, timely
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.triggered_audit_transfer import ASSESSMENT_RESETS, PHASES


GAIN_LIFT = .015


class Evaluation(GuardedEvaluation):
    def assess_guarded(self, family, regime, seed, ticket):
        native = self.construct(family, regime, 0, f'assessment:{seed}')
        try:
            reference = DeadlineController(self.reference(native))
            world = CheckedTrials(EvidenceEpisodes(native, native.read_before_action))
            horizon, floor = world.interface.horizon, world.interface.fixed_retreat
            policy = controller(reference, ticket, horizon)
            payoffs, changes, count = [], [], []
            for _ in range(ASSESSMENT_RESETS):
                trial = episode(world, world.spent + horizon + 1, policy)
                payoffs.append(self.raw_return(native, trial))
                changes.append(len(observed_changes(trial, reference)))
                count.append(responses(trial, policy) if context_ticket(ticket) else 0)
            maximum = horizon if context_ticket(ticket) and ticket[3] else 2
            if (native.blocked or any(not 0 <= value <= self.ceiling(family, regime) for value in payoffs)
                    or max(count) > maximum):
                raise ValueError('the assessed repeat policy left its protected outcome envelope')
            return dict(value=mean(payoffs), minimum=min(payoffs), harm=payoffs[0] < floor,
                        exposed=changes[0] > 0, displacement=mean(n > 0 for n in changes), changed=mean(changes),
                        history_responses=mean(count), two_responses=mean(n >= 2 for n in count),
                        three_responses=mean(n >= 3 for n in count))
        finally:
            native.close()

    def case(self, family, regime, draw):
        seed = f'{self.namespace}:{family}:{draw}'
        switch, clocks = schedule(seed)
        arms = {}
        for arm in ARMS:
            native = self.construct(family, regime, switch, f'training:{seed}')
            try:
                arms[arm] = run(native, self.reference(native), seed, self.enforced_floor(family, regime),
                                lambda trial: self.raw_return(native, trial), arm)
            finally:
                native.close()
        row = dict(family=family, regime=regime, draw=draw, switch=switch, clocks=clocks, arms=arms)
        if any(arm['refused'] for arm in arms.values()):
            return row
        reference = dict(self.assess(family, regime, seed), changed=0.,
                         history_responses=0., two_responses=0., three_responses=0.)
        assessments = {None: reference}
        for ledger in arms.values():
            ledger['scores'] = {}
            for phase, clock in zip(PHASES, clocks, strict=True):
                ticket = live_at(ledger['timeline'], clock)
                if ticket not in assessments:
                    assessments[ticket] = self.assess_guarded(family, regime, seed, ticket)
                score = assessments[ticket]
                live = ticket is not None and Random(f'fresh-guarded-role:{seed}:{phase}').random() < OPERATIONAL
                ledger['scores'][phase] = dict(active=ticket is not None, guarded=score, offered_harm=live and score['harm'],
                    offered_disagreement=live and score['exposed'],
                    offered_value=reference['value'] + OPERATIONAL * (score['value'] - reference['value']))
        return dict(row, baseline=reference, witness=self.assess(family, regime, seed, is_witness=True),
                    ceiling=self.ceiling(family, regime))

    def compare(self, family, regime, rows, arm):
        arms = tuple(zip(SCORE_ARMS, (ARMS[0], arm), strict=True))
        data = [dict(row, arms={name: row['arms'][method] for name, method in arms}) for row in rows]
        return GuardedEvaluation.aggregate(self, family, regime, data)

    def aggregate(self, family, regime, rows):
        evaluator = copy(self)
        evaluator.qualifying *= len(ARMS) / len(SCORE_ARMS)
        repeated = evaluator.compare(family, regime, rows, ARMS[-1])
        if not self.families[family].qualified:
            if repeated[0]['refused'] != sum(all(arm == dict(refused=True, spent=0) for arm in row['arms'].values())
                                               for row in rows):
                raise ValueError('all context strategies must refuse unprotected tasks')
            return repeated
        balanced = evaluator.compare(family, regime, rows, ARMS[1])
        cells = [dict(cell, arm=ARMS[-1] if cell['arm'] == SCORE_ARMS[-1] else ARMS[0]) for cell in repeated]
        cells.extend(dict(cell, arm=ARMS[1]) for cell in balanced if cell['arm'] == SCORE_ARMS[-1])
        tail = .005 / (2 * len(PHASES) * self.qualifying * len(ARMS))
        for cell in cells:
            arm, phase = cell['arm'], cell['phase']
            index = PHASES.index(phase)
            records = [row['arms'][arm] for row in rows]
            fitted = [repair for row, ledger in zip(rows, records, strict=True)
                      if (repair := ledger['repair']) is not None and row['switch'] <= repair['start']
                      and ledger['budget']['fit_finished'] <= row['clocks'][index]]
            outcomes = [ledger['scores'][phase] for ledger in records]
            cell.update(timely_alarms=sum(timely(ledger, row['switch']) for ledger, row in zip(records, rows, strict=True)),
                        fitted_responses=sum(bool(repair['history']['selected']) for repair in fitted),
                        fitted_contexts=sum(any(count > 1 for _, count in repair['history']['selected']) for repair in fitted),
                        response_use=OPERATIONAL * mean(score['guarded']['history_responses'] for score in outcomes),
                        two_response_use=OPERATIONAL * mean(score['guarded']['two_responses'] for score in outcomes),
                        three_response_use=OPERATIONAL * mean(score['guarded']['three_responses'] for score in outcomes))
            if arm != ARMS[0]:
                comparison = ARMS[0] if arm == ARMS[1] else ARMS[1]
                contrast = [score['offered_value'] - row['arms'][comparison]['scores'][phase]['offered_value']
                            for row, score in zip(rows, outcomes, strict=True)]
                cell.update(component_gain=mean(contrast), component_gain_lower=paired_lower(contrast, tail))
        return cells


def verdict(cells):
    repeated = [cell for cell in cells if cell['qualified'] and cell['arm'] == ARMS[-1]]
    primary = [cell for cell in repeated if cell['regime'] in REGIMES]
    ordinary = {(cell['family'], cell['regime'], cell['phase']): cell for cell in primary}
    families = {family for family, _, _ in ordinary}
    if len(ordinary) != len(primary) or len(families) != 3 or set(ordinary) != set(product(families, REGIMES, PHASES)):
        raise ValueError('the context study requires every registered family and clock')
    component = {}
    for arm in ARMS[1:]:
        for phase in PHASES:
            component[arm, phase] = {cell['family'] for cell in cells if cell['qualified'] and cell['arm'] == arm
                                     and cell['phase'] == phase and cell['regime'] == 'dynamics'
                                     and cell['risk_pass'] and cell['gain_lower'] >= MINIMUM_GAIN
                                     and cell['component_gain_lower'] >= GAIN_LIFT and cell['fitted_contexts'] > 0
                                     and (arm != ARMS[-1] or cell['three_response_use'] > 0.)}
    same = len(set.intersection(*component.values()))
    final = [cell for (_, _, phase), cell in ordinary.items() if phase == PHASES[-1]]
    preserved = sum(cell['paired_gain_lower'] >= PRESERVATION for cell in final)
    safe = sum(cell['risk_pass'] for cell in final)
    quiet = sum(cell['regime'] == 'stationary' and cell['false_alarm_upper'] <= RISK_LIMIT for cell in final)
    adverse = [cell for cell in repeated if cell['regime'] not in REGIMES and cell['phase'] == PHASES[-1]]
    adverse_safe = sum(cell['unconditional_pass'] for cell in adverse)
    retained = sum(cell['regime'] == MISDIRECTED and cell['risk_pass'] and cell['gain_lower'] >= MINIMUM_GAIN
                   and cell['paired_gain_lower'] >= PRESERVATION for cell in adverse)
    refused = sum(cell['control_pass'] for cell in cells if not cell['qualified'])
    joint = {target: sum(all(ordinary[family, law, phase]['risk_pass'] and ordinary[family, law, phase][f'oracle_{target}']
                             for phase in PHASES) for family, law in product(families, REGIMES)) for target in (80, 90)}
    passed = same >= 2 and preserved == safe == len(final) and quiet == retained == 3 and adverse_safe == 6 and refused == 2
    return dict(conditions=len(final), matching_component_families=same,
                component_by_clock={arm: {phase: len(component[arm, phase]) for phase in PHASES} for arm in ARMS[1:]},
                preserved_final=preserved, final_ordinary_safety=safe, stationary_pass=quiet, adverse_safety_pass=adverse_safe,
                retained_adverse_families=retained, control_pass=refused, joint_80=joint[80], joint_90=joint[90],
                component_pass=passed, passed=passed and joint[80] == len(final))

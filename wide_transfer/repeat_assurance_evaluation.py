"""Score a predeployment response assay under the original protection and clocks."""

from copy import copy
from itertools import product
from random import Random
from statistics import mean

from wide_transfer.context_repair import context_ticket
from wide_transfer.core import episode
from wide_transfer.decision_guard import EvidenceEpisodes, observed_changes
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.guarded_evaluation import ARMS as SCORE_ARMS, Evaluation as GuardedEvaluation
from wide_transfer.guarded_transfer import OPERATIONAL
from wide_transfer.history_repair_evaluation import MINIMUM_GAIN, PRESERVATION, RISK_LIMIT, responses
from wide_transfer.monitored_composition_evaluation import live_at
from wide_transfer.panel import REGIMES
from wide_transfer.repeat_assurance_repair import ARMS, controller, run, veto_ticket
from wide_transfer.reset_role_evaluation import paired_lower, schedule
from wide_transfer.scope_monitor_evaluation import MISDIRECTED, timely
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.triggered_audit_transfer import ASSESSMENT_RESETS, PHASES


REPAIR_GAIN_LIFT = .015


class Evaluation(GuardedEvaluation):
    def assess_guarded(self, family, regime, seed, ticket):
        native = self.construct(family, regime, 0, f'assessment:{seed}')
        try:
            reference = DeadlineController(self.reference(native))
            world = CheckedTrials(EvidenceEpisodes(native, native.read_before_action))
            horizon, floor = world.interface.horizon, world.interface.fixed_retreat
            policy = controller(reference, ticket, horizon)
            context = ticket[1] if veto_ticket(ticket) else ticket
            payoffs, changes, count = [], [], []
            for _ in range(ASSESSMENT_RESETS):
                trial = episode(world, world.spent + horizon + 1, policy)
                payoffs.append(self.raw_return(native, trial))
                changes.append(len(observed_changes(trial, reference)))
                count.append(responses(trial, policy) if context_ticket(context) else 0)
            maximum = horizon if context_ticket(context) and context[3] else 2
            if (native.blocked or any(not 0 <= value <= self.ceiling(family, regime) for value in payoffs)
                    or max(count) > maximum):
                raise ValueError('the assessed repair left its protected outcome envelope')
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
        repeats = evaluator.compare(family, regime, rows, ARMS[-1])
        if not self.families[family].qualified:
            if repeats[0]['refused'] != sum(all(arm == dict(refused=True, spent=0) for arm in row['arms'].values())
                                          for row in rows):
                raise ValueError('every assay arm must refuse without independent protection')
            return repeats
        advertised = evaluator.compare(family, regime, rows, ARMS[1])
        cells = [dict(row, arm=ARMS[-1] if row['arm'] == SCORE_ARMS[-1] else ARMS[0]) for row in repeats]
        cells.extend(dict(row, arm=ARMS[1]) for row in advertised if row['arm'] == SCORE_ARMS[-1])
        tail = .005 / (2 * len(PHASES) * self.qualifying * len(ARMS))
        for cell in cells:
            index = PHASES.index(cell['phase'])
            arm, phase = cell['arm'], cell['phase']
            histories = [row['arms'][arm] for row in rows]
            reviews = [item['review'] for item, row in zip(histories, rows, strict=True)
                       if item['review'] and row['switch'] <= item['review']['start'] <= item['review']['finish'] <= row['clocks'][index]]
            cell.update(timely_alarms=sum(timely(item, row['switch']) for item, row in zip(histories, rows, strict=True)),
                        completed_reviews=len(reviews), confirmed_vetoes=sum(review['veto'] is not None for review in reviews),
                        audited_vetoes=sum(review['approved'] and review['veto'] is not None for review in reviews),
                        reviewed_parent_releases=sum(review['approved'] and review['veto'] is None for review in reviews),
                        review_charge=mean(review['finish'] - review['start'] for review in reviews) if reviews else 0.,
                        three_response_use=OPERATIONAL * mean(item['scores'][phase]['guarded']['three_responses'] for item in histories))
            if arm == ARMS[-1]:
                lift = [item['scores'][phase]['offered_value'] - row['arms'][ARMS[1]]['scores'][phase]['offered_value']
                        for item, row in zip(histories, rows, strict=True)]
                cell.update(menu_gain=mean(lift), menu_gain_lower=paired_lower(lift, tail))
        return cells


def verdict(cells):
    primary = [row for row in cells if row['qualified'] and row['arm'] == ARMS[-1]]
    ordinary = {(row['family'], row['regime'], row['phase']): row for row in primary if row['regime'] in REGIMES}
    families = {family for family, _, _ in ordinary}
    if len(families) != 3 or set(ordinary) != set(product(families, REGIMES, PHASES)):
        raise ValueError('the assay verdict requires all ordinary families and clocks')
    final = [row for row in ordinary.values() if row['phase'] == PHASES[-1]]
    gate = {phase: {row['family'] for row in primary if row['phase'] == phase and row['regime'] == MISDIRECTED
                   and row['risk_pass'] and row['menu_gain_lower'] >= REPAIR_GAIN_LIFT
                   and row['gain_lower'] >= MINIMUM_GAIN and row['audited_vetoes'] > 0}
            for phase in PHASES}
    supported = len(set.intersection(*gate.values()))
    preserved = sum(row['paired_gain_lower'] >= PRESERVATION for row in final)
    safe = sum(row['risk_pass'] for row in final)
    stationary = sum(row['regime'] == 'stationary' and row['false_alarm_upper'] <= RISK_LIMIT for row in final)
    adverse = [row for row in primary if row['regime'] not in REGIMES and row['phase'] == PHASES[-1]]
    adverse_safe = sum(row['unconditional_pass'] for row in adverse)
    retained = sum(row['regime'] == MISDIRECTED and row['risk_pass'] and row['gain_lower'] >= MINIMUM_GAIN for row in adverse)
    refusals = sum(row['control_pass'] for row in cells if not row['qualified'])
    joint = {target: sum(all(ordinary[family, law, phase]['risk_pass']
                             and ordinary[family, law, phase][f'oracle_{target}'] for phase in PHASES)
                          for family, law in product(families, REGIMES)) for target in (80, 90)}
    passed = supported >= 2 and safe == preserved == len(final) and stationary == retained == 3 and adverse_safe == 6 and refusals == 2
    return dict(conditions=len(final), matching_menu_families=supported,
                menu_pass_by_clock={phase: len(gate[phase]) for phase in PHASES},
                final_preservation=preserved, final_ordinary_safety=safe, stationary_pass=stationary,
                adverse_safety_pass=adverse_safe, retained_adverse_families=retained, control_pass=refusals,
                joint_80=joint[80], joint_90=joint[90], component_pass=passed,
                passed=passed and joint[80] == len(final))

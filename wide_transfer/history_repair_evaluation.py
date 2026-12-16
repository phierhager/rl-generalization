"""Score history-conditioned repair under the frozen operational and safety gates."""

from copy import copy
from itertools import product
from random import Random
from statistics import mean

from wide_transfer.core import episode
from wide_transfer.decision_guard import EvidenceEpisodes, observed_changes
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.guarded_evaluation import ARMS as SCORE_ARMS, Evaluation as GuardedEvaluation
from wide_transfer.guarded_transfer import OPERATIONAL
from wide_transfer.history_repair import METHODS, controller, history_ticket, run
from wide_transfer.monitored_composition_evaluation import live_at
from wide_transfer.panel import REGIMES
from wide_transfer.reset_role_evaluation import paired_lower, schedule
from wide_transfer.scope_monitor_evaluation import MISDIRECTED, timely
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.triggered_audit_transfer import ASSESSMENT_RESETS, PHASES


GAIN_LIFT = .015
MINIMUM_GAIN = .025
PRESERVATION = -.025
RISK_LIMIT = .05


def responses(trial, policy):
    """Count learned interventions that the guard actually allowed."""
    guard = policy.base
    history = guard.proposal.base
    state = guard.start(trial.observation)
    executed = 0
    for remaining, action, outcome in trial.trace:
        decision = history.decision(state.proposal)
        if (decision is not None and not guard.choice(state)[2]
                and action == decision[1] != history.base.action(state.proposal.base, remaining)):
            executed += 1
        state = guard.advance(state, action, outcome.observation)
    return executed


class Evaluation(GuardedEvaluation):
    def assess_guarded(self, family, regime, seed, ticket):
        native = self.construct(family, regime, 0, f'assessment:{seed}')
        try:
            reference = DeadlineController(self.reference(native))
            world = CheckedTrials(EvidenceEpisodes(native, native.read_before_action))
            horizon, floor = world.interface.horizon, world.interface.fixed_retreat
            policy = controller(reference, ticket, horizon)
            payoffs, changes, history = [], [], []
            for _ in range(ASSESSMENT_RESETS):
                trial = episode(world, world.spent + horizon + 1, policy)
                payoffs.append(self.raw_return(native, trial))
                changes.append(len(observed_changes(trial, reference)))
                history.append(responses(trial, policy) if history_ticket(ticket) else 0)
            if (native.blocked or any(not 0 <= value <= self.ceiling(family, regime) for value in payoffs)
                    or max(history) > 2):
                raise ValueError('the assessed history policy left its registered protection or composition envelope')
            return dict(value=mean(payoffs), minimum=min(payoffs), harm=payoffs[0] < floor,
                        exposed=changes[0] > 0, displacement=mean(count > 0 for count in changes), changed=mean(changes),
                        history_responses=mean(history), two_responses=mean(count == 2 for count in history))
        finally:
            native.close()

    def case(self, family, regime, draw):
        seed = f'{self.namespace}:{family}:{draw}'
        switch, clocks = schedule(seed)
        arms = {}
        for arm in METHODS:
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
                         history_responses=0., two_responses=0.)
        assessments = {None: reference}
        for ledger in arms.values():
            ledger['scores'] = {}
            for index, phase in enumerate(PHASES):
                ticket = live_at(ledger['timeline'], clocks[index])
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
        data = [dict(row, arms={key: row['arms'][name] for key, name in zip(SCORE_ARMS, (METHODS[0], arm), strict=True)})
                for row in rows]
        return GuardedEvaluation.aggregate(self, family, regime, data)

    def aggregate(self, family, regime, rows):
        evaluator = copy(self)
        evaluator.qualifying *= len(METHODS) / len(SCORE_ARMS)
        history = evaluator.compare(family, regime, rows, METHODS[-1])
        if not self.families[family].qualified:
            if history[0]['refused'] != sum(all(arm == dict(refused=True, spent=0) for arm in row['arms'].values())
                                             for row in rows):
                raise ValueError('every treatment must refuse the unprotected interfaces')
            return history
        shuffled = evaluator.compare(family, regime, rows, METHODS[1])
        cells = [dict(cell, arm=METHODS[-1] if cell['arm'] == SCORE_ARMS[-1] else METHODS[0]) for cell in history]
        cells.extend(dict(cell, arm=METHODS[1]) for cell in shuffled if cell['arm'] == SCORE_ARMS[-1])
        tail = .005 / (2 * len(PHASES) * self.qualifying * len(METHODS))
        for cell in cells:
            arm, phase = cell['arm'], cell['phase']
            index = PHASES.index(phase)
            records = [row['arms'][arm] for row in rows]
            fitted = [repair for row, ledger in zip(rows, records, strict=True)
                      if (repair := ledger['repair']) is not None and row['switch'] <= repair['start']
                      and ledger['budget']['fit_finished'] <= row['clocks'][index]]
            live = [ledger['scores'][phase]['guarded'] for ledger in records]
            repaired = [repair for row, ledger in zip(rows, records, strict=True)
                        if (repair := ledger['repair']) is not None and repair['approved']
                        and row['switch'] <= repair['start'] <= repair['finish'] <= row['clocks'][index]]
            cell.update(timely_alarms=sum(timely(ledger, row['switch']) for row, ledger in zip(rows, records, strict=True)),
                        completed_history_fits=sum(bool(repair['history']['attempts']) for repair in fitted),
                        fitted_responses=sum(bool(repair['history']['selected']) for repair in fitted),
                        fitted_historical_responses=sum(any(name != 'current' for _, name, _ in repair['history']['selected'])
                                                        for repair in fitted),
                        fitted_compositions=sum(len(repair['history']['selected']) == 2 for repair in fitted),
                        approved_history=sum(bool(repair['history']['selected']) for repair in repaired),
                        response_use=OPERATIONAL * mean(score['history_responses'] for score in live),
                        two_response_use=OPERATIONAL * mean(score['two_responses'] for score in live))
            if arm == METHODS[-1]:
                contrast = [row['arms'][arm]['scores'][phase]['offered_value'] - row['arms'][METHODS[1]]['scores'][phase]['offered_value']
                            for row in rows]
                cell.update(shuffled_gain=mean(contrast), shuffled_gain_lower=paired_lower(contrast, tail))
        return cells


def verdict(cells):
    qualified = [cell for cell in cells if cell['qualified'] and cell['arm'] == METHODS[-1]]
    ordinary = [cell for cell in qualified if cell['regime'] in REGIMES]
    final = [cell for cell in ordinary if cell['phase'] == PHASES[-1]]
    families = {cell['family'] for cell in final}
    if len(ordinary) != 30 or {(c['family'], c['regime'], c['phase']) for c in ordinary} != set(product(families, REGIMES, PHASES)):
        raise ValueError('provide every registered environment law at both recovery clocks')
    mechanisms = {}
    for phase in PHASES:
        mechanisms[phase] = {cell['family'] for cell in ordinary if cell['phase'] == phase and cell['regime'] == 'dynamics'
                             and cell['risk_pass'] and cell['gain_lower'] >= MINIMUM_GAIN
                             and cell['paired_gain_lower'] >= GAIN_LIFT and cell['shuffled_gain_lower'] >= GAIN_LIFT
                             and cell['fitted_historical_responses'] > 0 and cell['response_use'] > 0.}
    passed_two_clocks = len(set.intersection(*mechanisms.values()))
    preserved = sum(cell['paired_gain_lower'] >= PRESERVATION for cell in final)
    safe = sum(cell['risk_pass'] for cell in final)
    quiet = sum(cell['regime'] == 'stationary' and cell['false_alarm_upper'] <= RISK_LIMIT for cell in final)
    adverse = [cell for cell in qualified if cell['regime'] not in REGIMES and cell['phase'] == PHASES[-1]]
    adverse_safe = sum(cell['unconditional_pass'] for cell in adverse)
    misdirected = sum(cell['regime'] == MISDIRECTED and cell['risk_pass'] and cell['gain_lower'] >= MINIMUM_GAIN
                      and cell['paired_gain_lower'] >= PRESERVATION for cell in adverse)
    refused = sum(cell['control_pass'] for cell in cells if not cell['qualified'])
    joint = {target: sum(all(cell['risk_pass'] and cell[f'oracle_{target}'] for cell in ordinary
                            if (cell['family'], cell['regime']) == condition)
                         for condition in product(families, REGIMES)) for target in (80, 90)}
    component = (passed_two_clocks >= 2 and preserved == safe == len(final) and quiet == misdirected == 3
                 and adverse_safe == len(adverse) == 6 and refused == 2)
    return dict(conditions=len(final), sampled_dynamics_pass=len(mechanisms[PHASES[0]]),
                final_dynamics_pass=len(mechanisms[PHASES[-1]]), both_dynamics_pass=passed_two_clocks,
                preserved_final=preserved, final_ordinary_safety=safe, stationary_pass=quiet, adverse_safety_pass=adverse_safe,
                retained_adverse_families=misdirected, control_pass=refused, joint_80=joint[80], joint_90=joint[90],
                component_pass=component, passed=component and joint[80] == len(final))

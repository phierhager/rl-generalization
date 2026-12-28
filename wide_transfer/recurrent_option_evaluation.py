"""Evaluate recurrent options and the full-menu comparator at blind recovery clocks."""

from itertools import product
from random import Random
from statistics import mean

from wide_transfer import repeat_assurance_repair as previous
from wide_transfer.core import episode
from wide_transfer.decision_guard import EvidenceEpisodes, observed_changes
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.guarded_evaluation import ARMS as SCORE_ARMS, Evaluation as GuardedEvaluation
from wide_transfer.guarded_transfer import OPERATIONAL
from wide_transfer.monitored_composition_evaluation import live_at
from wide_transfer.panel import REGIMES
from wide_transfer.recurrent_option_learning import control
from wide_transfer.recurrent_option_online import run
from wide_transfer.reset_role_evaluation import schedule
from wide_transfer.scope_monitor_evaluation import MISDIRECTED
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.triggered_audit_transfer import ASSESSMENT_RESETS, PHASES


ARMS = (previous.ARMS[-1], 'recurrent_options')
MINIMUM_GAIN, LIFT, PRESERVATION = .025, .05, -.025
RISK = .05


def standardize(outcome):
    if outcome['refused']:
        return outcome
    attempts = outcome['attempts']
    first = attempts[0] if attempts else None
    initial = dict(approved=first['approved']) if first else None
    repairs = [item for item in attempts if item['kind'] == 'repair']
    return dict(refused=False, spent=outcome['spent'], paid=bool(outcome['paid_losses']), initial_proof=initial,
                timeline=[(time, ('recurrent', policy) if policy is not None else None)
                          for time, policy in outcome['timeline']],
                raw_losses=outcome['raw_losses'], live_losses=outcome['operational_losses'],
                repair=repairs[-1] if repairs else None, scope_exits=[],
                alarms=[dict(time=time, cause=cause) for time, cause in outcome['alarms']], receipt=outcome)


class Evaluation(GuardedEvaluation):
    def assess_ticket(self, family, law, seed, ticket):
        world = self.construct(family, law, 0, f'assessment:{seed}')
        try:
            reference = DeadlineController(self.reference(world))
            protected = CheckedTrials(EvidenceEpisodes(world, world.read_before_action))
            horizon, floor = world.interface.horizon, world.interface.fixed_retreat
            active = (control(reference, horizon, ticket[1], evidence=True) if ticket[0] == 'recurrent'
                      else previous.controller(reference, ticket, horizon))
            raw, changed = [], []
            for _ in range(ASSESSMENT_RESETS):
                trial = episode(protected, protected.spent + horizon + 1, active)
                raw.append(self.raw_return(world, trial))
                changed.append(len(observed_changes(trial, reference)))
            if world.blocked or not all(0 <= payout <= self.ceiling(family, law) for payout in raw):
                raise ValueError('assessed policies must remain within the declared action and outcome envelope')
            return dict(value=mean(raw), minimum=min(raw), harm=raw[0] < floor, exposed=changed[0] > 0,
                        displacement=mean(count > 0 for count in changed), changed=mean(changed))
        finally:
            world.close()

    def case(self, family, law, draw):
        seed = f'{self.namespace}:{family}:{draw}'
        switch, clocks = schedule(seed)
        ledgers = {}
        for arm in ARMS:
            world = self.construct(family, law, switch, f'training:{seed}')
            try:
                reference = self.reference(world)
                floor = self.enforced_floor(family, law)
                if arm == ARMS[0]:
                    outcome = previous.run(world, reference, seed, floor, lambda trial: self.raw_return(world, trial), arm)
                else:
                    outcome = standardize(run(world, reference, seed, floor, lambda trial: self.raw_return(world, trial),
                                              late_renewal=True, overlap=True))
                ledgers[arm] = outcome
            finally:
                world.close()
        row = dict(family=family, regime=law, draw=draw, switch=switch, clocks=clocks, arms=ledgers)
        if any(outcome['refused'] for outcome in ledgers.values()):
            return row
        baseline = dict(self.assess(family, law, seed), changed=0.)
        cache = {None: baseline}
        for ledger in ledgers.values():
            ledger['scores'] = {}
            for phase, clock in zip(PHASES, clocks, strict=True):
                ticket = live_at(ledger['timeline'], clock)
                if ticket not in cache:
                    cache[ticket] = self.assess_ticket(family, law, seed, ticket)
                value = cache[ticket]
                offered = ticket is not None and Random(f'fresh-guarded-role:{seed}:{phase}').random() < OPERATIONAL
                ledger['scores'][phase] = dict(active=ticket is not None, guarded=value, offered_harm=offered and value['harm'],
                                               offered_disagreement=offered and value['exposed'],
                                               offered_value=baseline['value'] + OPERATIONAL * (value['value'] - baseline['value']))
        return dict(row, baseline=baseline, ceiling=self.ceiling(family, law), witness=self.assess(family, law, seed, is_witness=True))

    def aggregate(self, family, law, rows):
        map_arms = tuple(zip(SCORE_ARMS, ARMS, strict=True))
        score_rows = [dict(row, arms={name: row['arms'][arm] for name, arm in map_arms}) for row in rows]
        result = super().aggregate(family, law, score_rows)
        if not self.families[family].qualified:
            return result
        names = dict(map_arms)
        for cell in result:
            cell['arm'] = names[cell['arm']]
            if cell['arm'] == ARMS[-1]:
                clock_index = PHASES.index(cell['phase'])
                fits = []
                for row in rows:
                    for attempt in row['arms'][ARMS[-1]]['receipt']['attempts']:
                        if attempt['finish'] <= row['clocks'][clock_index]:
                            fits.append(attempt)
                cell.update(approved_global=sum(item['approved'] and (item['proposed'] or '').startswith('global') for item in fits),
                            approved_contextual=sum(item['approved'] and (item['proposed'] or '').startswith('contextual') for item in fits),
                            approvals_after_withdrawal=sum(item['approved'] and item['kind']=='repair' for item in fits),
                            overlapping_renewals=sum(item['approved'] and item['kind']=='overlapping_renewal' for item in fits),
                            spent_for_fit=sum(item['audit']['start']-item['start'] for item in fits),
                            spent_for_audit=sum(item['finish']-item['audit']['start'] for item in fits))
        return result


def verdict(cells):
    primary = [cell for cell in cells if cell['qualified'] and cell['arm'] == ARMS[-1]]
    ordinary = {(cell['family'], cell['regime'], cell['phase']): cell for cell in primary if cell['regime'] in REGIMES}
    families = {key[0] for key in ordinary}
    if len(families) != 3 or set(ordinary) != set(product(families, REGIMES, PHASES)):
        raise ValueError('the assessment requires every family and ordinary law at both clocks')
    improved = {family for family in families if all(
        ordinary[family, 'dynamics', phase]['paired_gain_lower'] >= LIFT
        and ordinary[family, 'dynamics', phase]['gain_lower'] >= MINIMUM_GAIN
        and ordinary[family, 'dynamics', phase]['risk_pass'] for phase in PHASES)}
    final = [cell for cell in ordinary.values() if cell['phase'] == PHASES[-1]]
    safe = sum(cell['risk_pass'] for cell in final)
    preserved = sum(cell['paired_gain_lower'] >= PRESERVATION for cell in final)
    stationary = sum(cell['regime'] == 'stationary' and cell['false_alarm_upper'] <= RISK for cell in final)
    adverse = [cell for cell in primary if cell['regime'] not in REGIMES and cell['phase'] == PHASES[-1]]
    protected = sum(cell['unconditional_pass'] for cell in adverse)
    useful = sum(cell['regime'] == MISDIRECTED and cell['risk_pass'] and cell['gain_lower'] >= MINIMUM_GAIN for cell in adverse)
    refusals = sum(cell['control_pass'] for cell in cells if not cell['qualified'])
    joint = {rate: sum(all(ordinary[family, law, phase]['risk_pass'] and ordinary[family, law, phase][f'oracle_{rate}']
                          for phase in PHASES) for family, law in product(families, REGIMES)) for rate in (80, 90)}
    component = len(improved) >= 2 and safe == preserved == len(final) and stationary == useful == 3 and protected == 6 and refusals == 2
    return dict(conditions=len(final), dynamics_gain_lift_families=sorted(improved), final_ordinary_safety=safe,
                final_preservation=preserved, stationary_pass=stationary, adverse_safety_pass=protected,
                safe_misdirected=useful, control_pass=refusals, joint_80=joint[80], joint_90=joint[90],
                component_pass=component, passed=component and joint[80] == len(final))

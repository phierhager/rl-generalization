"""Score metered absolute leases at the frozen research clocks."""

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
from wide_transfer.lease_retention_gate import controller, retained
from wide_transfer.lease_retention_transfer import ARMS, run
from wide_transfer.monitored_composition_evaluation import live_at
from wide_transfer.panel import REGIMES
from wide_transfer.repeat_assurance_repair import veto_ticket
from wide_transfer.reset_role_evaluation import schedule
from wide_transfer.scope_monitor_evaluation import MISDIRECTED
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.triggered_audit_transfer import ASSESSMENT_RESETS, PHASES


GAIN_LIFT = .025


class Evaluation(GuardedEvaluation):
    def assess_ticket(self, family, law, seed, ticket):
        native = self.construct(family, law, 0, f'assessment:{seed}')
        try:
            reference = DeadlineController(self.reference(native))
            world = CheckedTrials(EvidenceEpisodes(native, native.read_before_action))
            cap = world.interface.horizon + 1
            policy = controller(reference, ticket, world.interface.horizon)
            context = ticket[1] if retained(ticket) or veto_ticket(ticket) else ticket
            values, changes, reused = [], [], []
            for _ in range(ASSESSMENT_RESETS):
                trial = episode(world, world.spent + cap, policy)
                values.append(self.raw_return(native, trial))
                changes.append(len(observed_changes(trial, reference)))
                reused.append(responses(trial, policy) if context_ticket(context) else 0)
            if native.blocked or any(not 0. <= raw <= self.ceiling(family, law) for raw in values):
                raise ValueError('the assessed lease exceeded the registered outcome envelope')
            return dict(value=mean(values), minimum=min(values), harm=values[0] < world.interface.fixed_retreat,
                        exposed=changes[0] > 0, displacement=mean(count > 0 for count in changes), changed=mean(changes),
                        history_responses=mean(reused), two_responses=mean(count >= 2 for count in reused),
                        three_responses=mean(count >= 3 for count in reused))
        finally:
            native.close()

    def case(self, family, law, draw):
        seed = f'{self.namespace}:{family}:{draw}'
        switch, clocks = schedule(seed)
        arms = {}
        for arm in ARMS:
            native = self.construct(family, law, switch, f'training:{seed}')
            try:
                arms[arm] = run(native, self.reference(native), seed, self.enforced_floor(family, law),
                                lambda trial: self.raw_return(native, trial), arm)
            finally:
                native.close()
        row = dict(family=family, regime=law, draw=draw, switch=switch, clocks=clocks, arms=arms)
        if any(record['refused'] for record in arms.values()):
            return row
        baseline = dict(self.assess(family, law, seed), changed=0., history_responses=0., two_responses=0., three_responses=0.)
        assessed = {None: baseline}
        for record in arms.values():
            record['scores'] = {}
            for phase, clock in zip(PHASES, clocks, strict=True):
                ticket = live_at(record['timeline'], clock)
                if ticket not in assessed:
                    assessed[ticket] = self.assess_ticket(family, law, seed, ticket)
                result = assessed[ticket]
                live = ticket is not None and Random(f'fresh-guarded-role:{seed}:{phase}').random() < OPERATIONAL
                record['scores'][phase] = dict(active=ticket is not None, guarded=result,
                                               offered_harm=live and result['harm'], offered_disagreement=live and result['exposed'],
                                               offered_value=baseline['value'] + OPERATIONAL * (result['value'] - baseline['value']))
        return dict(row, baseline=baseline, witness=self.assess(family, law, seed, is_witness=True), ceiling=self.ceiling(family, law))

    def aggregate(self, family, law, rows):
        pairs = tuple(zip(SCORE_ARMS, ARMS, strict=True))
        matched = [dict(row, arms={name: row['arms'][arm] for name, arm in pairs}) for row in rows]
        cells = super().aggregate(family, law, matched)
        if not self.families[family].qualified:
            return cells
        names = dict(pairs)
        for cell in cells:
            phase, arm = cell['phase'], names[cell['arm']]
            index = PHASES.index(phase)
            reviews = [row['arms'][arm]['retention'] for row in rows if row['arms'][arm]['retention'] is not None
                       and row['switch'] <= row['arms'][arm]['retention']['start']
                       <= row['arms'][arm]['retention']['finish'] <= row['clocks'][index]]
            cell.update(arm=arm, retention_attempts=len(reviews), retention_supported=sum(item['plan'] is not None
                        for item in reviews if 'plan' in item), retained=sum(item['approved'] for item in reviews),
                        contract_rejected=sum(item['status'] == 'mode_mismatch' for item in reviews),
                        retention_charge=mean(item['finish'] - item['start'] for item in reviews) if reviews else 0.,
                        retained_live=sum(retained(live_at(row['arms'][arm]['timeline'], row['clocks'][index])) for row in rows),
                        retained_requests=sum(time <= row['clocks'][index] for row in rows
                                              for time, _ in row['arms'][arm]['retention_times']),
                        retained_raw_loss_draws=sum(any(time <= row['clocks'][index] and time in row['arms'][arm]['raw_losses']
                                                        for time, _ in row['arms'][arm]['retention_times']) for row in rows))
        return cells


def verdict(cells):
    primary = [row for row in cells if row['qualified'] and row['arm'] == ARMS[-1]]
    ordinary = {(row['family'], row['regime'], row['phase']): row for row in primary if row['regime'] in REGIMES}
    families = {row['family'] for row in ordinary.values()}
    if len(families) != 3 or set(ordinary) != set(product(families, REGIMES, PHASES)):
        raise ValueError('the qualification needs three complete families at both frozen clocks')
    supported = {family for family in families if all(
        ordinary[family, 'dynamics', phase]['paired_gain_lower'] >= GAIN_LIFT
        and ordinary[family, 'dynamics', phase]['gain_lower'] >= MINIMUM_GAIN
        and ordinary[family, 'dynamics', phase]['risk_pass']
        and ordinary[family, 'dynamics', phase]['retained_live'] > 0 for phase in PHASES)}
    final = [row for row in ordinary.values() if row['phase'] == PHASES[-1]]
    safe = sum(row['risk_pass'] for row in final)
    preserved = sum(row['paired_gain_lower'] >= PRESERVATION for row in final)
    stationary = sum(row['regime'] == 'stationary' and row['false_alarm_upper'] <= RISK_LIMIT for row in final)
    adverse = [row for row in primary if row['regime'] not in REGIMES and row['phase'] == PHASES[-1]]
    adverse_safe = sum(row['unconditional_pass'] for row in adverse)
    useful = sum(row['regime'] == MISDIRECTED and row['risk_pass'] and row['gain_lower'] >= MINIMUM_GAIN for row in adverse)
    refusals = sum(row['control_pass'] for row in cells if not row['qualified'])
    joint = {rate: sum(all(ordinary[family, law, phase]['risk_pass'] and ordinary[family, law, phase][f'oracle_{rate}']
                          for phase in PHASES) for family, law in product(families, REGIMES)) for rate in (80, 90)}
    component = len(supported) >= 2 and safe == preserved == len(final) and stationary == useful == 3 and adverse_safe == 6 and refusals == 2
    return dict(conditions=len(final), supported_dynamics_families=sorted(supported), final_preservation=preserved,
                final_ordinary_safety=safe, stationary_pass=stationary, adverse_safety_pass=adverse_safe,
                safe_misdirected=useful, control_pass=refusals, joint_80=joint[80], joint_90=joint[90],
                component_pass=component, passed=component and joint[80] == len(final))

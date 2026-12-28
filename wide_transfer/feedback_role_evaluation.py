"""Evaluate widened feedback scopes at both registered recovery clocks."""

from random import Random
from statistics import mean

from wide_transfer.core import episode
from wide_transfer.decision_guard import EvidenceEpisodes, observed_changes
from wide_transfer.decision_switch_audit import changed_decision
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.event_timed_repair import event_program
from wide_transfer.feedback_composition import followup_program, predecessor
from wide_transfer.feedback_composition_guard import feedback_used
from wide_transfer.feedback_role_guard import ARMS, guarded_policy
from wide_transfer.feedback_role_transfer import run
from wide_transfer.guarded_evaluation import ALIAS
from wide_transfer.guarded_transfer import OPERATIONAL
from wide_transfer.monitored_composition_evaluation import live_at
from wide_transfer.reset_role_evaluation import schedule
from wide_transfer.scope_monitor_evaluation import MISDIRECTED
from wide_transfer.shared_event_evaluation import Evaluation as SharedEvaluation
from wide_transfer.shared_event_log import ARMS as PREVIOUS_ARMS
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.triggered_audit_transfer import ASSESSMENT_RESETS, PHASES


DRAWS = tuple(range(1152800, 1154848))
ENGINEERING = 1155199
QUALIFICATION_SHARDS, REFUSAL_SHARDS = 48, 8
GAIN_LIFT = .025
PRESERVATION = -.025
MINIMUM_GAIN = .025


class Evaluation(SharedEvaluation):
    def assess_guarded(self, family, regime, seed, lease):
        if not followup_program(lease[0]):
            return dict(super().assess_guarded(family, regime, seed, lease), followup=0., double_followup=0., widened_scope=0.)
        native = self.construct(family, regime, 0, f'assessment:{seed}')
        try:
            reference = DeadlineController(self.reference(native))
            world = CheckedTrials(EvidenceEpisodes(native, native.read_before_action))
            horizon = world.interface.horizon
            policy = guarded_policy(reference, lease, horizon)
            strict = guarded_policy(reference, (lease[0], (*lease[1][:-1], False)), horizon)
            values, changes, feedback, original_events, recourse, expanded = [], [], [], [], [], []
            maximum_changes = len(lease[0][0]) + len(lease[0][1][-1])
            for _ in range(ASSESSMENT_RESETS):
                trial = episode(world, world.spent + horizon + 1, policy)
                values.append(self.raw_return(native, trial))
                changes.append(len(observed_changes(trial, reference)))
                count, original, used_recourse = feedback_used(policy, trial)
                feedback.append(count)
                original_events.append(original)
                recourse.append(used_recourse)
                expanded.append(lease[1][-1] and changed_decision(trial, strict))
            if (native.blocked or not all(0. <= value <= self.ceiling(family, regime) for value in values)
                    or max(changes) > maximum_changes or max(feedback) > len(lease[0][1][-1])):
                raise ValueError('the composed feedback left its certified command envelope')
            parent = predecessor(lease[0])
            uses_substitute = parent[1] and len(parent[1]) == 4
            return dict(value=mean(values), minimum=min(values), harm=values[0] < world.interface.fixed_retreat,
                        exposed=changes[0] > 0, displacement=mean(change > 0 for change in changes), changed=mean(changes),
                        recourse=mean(recourse), substitute=mean(recourse) if uses_substitute else 0.,
                        event=mean(original_events), followup=mean(feedback),
                        double_followup=mean(count == 2 for count in feedback), widened_scope=mean(expanded))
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
        if any(record['refused'] for record in arms.values()):
            return row
        baseline = dict(self.assess(family, regime, seed), changed=0., recourse=0., substitute=0., event=0.,
                        followup=0., double_followup=0., widened_scope=0.)
        witness = self.assess(family, regime, seed, is_witness=True)
        cache = {None: baseline}
        for record in arms.values():
            scores = {}
            for phase, clock in zip(PHASES, clocks, strict=True):
                active = live_at(record['timeline'], clock)
                if active not in cache:
                    cache[active] = self.assess_guarded(family, regime, seed, active)
                guarded = cache[active]
                live = active is not None and Random(f'fresh-guarded-role:{seed}:{phase}').random() < OPERATIONAL
                scores[phase] = dict(active=active is not None, guarded=guarded, offered_harm=live and guarded['harm'],
                                     offered_disagreement=live and guarded['exposed'],
                                     offered_value=baseline['value'] + OPERATIONAL * (guarded['value'] - baseline['value']))
            record['scores'] = scores
        return dict(row, baseline=baseline, witness=witness, ceiling=self.ceiling(family, regime))

    def aggregate(self, family, regime, rows):
        controls = [dict(row, arms={old: row['arms'][new] for old, new in zip(PREVIOUS_ARMS, ARMS, strict=True)})
                    for row in rows]
        cells = super().aggregate(family, regime, controls)
        for cell in cells:
            if not cell['qualified']:
                continue
            arm = ARMS[PREVIOUS_ARMS.index(cell['arm'])]
            phase = cell['phase']
            clock_index = PHASES.index(phase)
            records = [row['arms'][arm] for row in rows]
            repairs = [repair for row, record in zip(rows, records, strict=True) if (repair := record['repair']) is not None
                       and row['switch'] <= repair['start'] <= repair['finish'] <= row['clocks'][clock_index]]
            evidence = [repair['feedback'] for repair in repairs if repair['feedback'] is not None]
            scopes = [repair['scope_fit'] for repair in repairs if repair['scope_fit'] is not None]
            released = [repair['candidate'][1][-1] for repair in repairs
                        if repair['approved'] and followup_program(repair['candidate'])]
            scores = [record['scores'][phase]['guarded'] for record in records]
            cell.update(arm=arm, tested_followup=len(evidence),
                        two_eligible_cues=sum(len(item['corrections']) == 2 for item in evidence),
                        approved_event=sum(repair['approved'] and event_program(predecessor(repair['candidate']))
                                           for repair in repairs),
                        approved_followup=len(released), approved_double=sum(len(rules) == 2 for rules in released),
                        followup_offered=OPERATIONAL * mean(score['followup'] for score in scores),
                        double_offered=OPERATIONAL * mean(score['double_followup'] for score in scores),
                        tested_role=sum(bool(scope['challenge']) for scope in scopes),
                        supported_role=sum(scope['supported'] for scope in scopes),
                        approved_role=sum(repair['approved'] and repair['scope_fit']['shared']
                                          for repair in repairs if repair['scope_fit'] is not None),
                        role_offered=OPERATIONAL * mean(score['widened_scope'] for score in scores))
        return cells


def verdict(cells):
    treatment = [cell for cell in cells if cell['qualified'] and cell['arm'] == ARMS[1]]
    ordinary = [cell for cell in treatment if cell['regime'] not in (ALIAS, MISDIRECTED)]
    final = [cell for cell in ordinary if cell['phase'] == PHASES[-1]]
    adverse = [cell for cell in treatment if cell['regime'] in (ALIAS, MISDIRECTED) and cell['phase'] == PHASES[-1]]
    stationary = [cell for cell in final if cell['regime'] == 'stationary']
    controls = [cell for cell in cells if not cell['qualified']]
    dynamics = {phase: {cell['family'] for cell in ordinary
                        if cell['phase'] == phase and cell['regime'] == 'dynamics' and cell['risk_pass']
                        and cell['paired_gain_lower'] >= GAIN_LIFT and cell['gain_lower'] >= MINIMUM_GAIN
                        and cell['approved_role'] > 0 and cell['role_offered'] > 0.}
                for phase in PHASES}
    same = set.intersection(*dynamics.values())
    preserved = sum(cell['paired_gain_lower'] >= PRESERVATION for cell in final)
    safe_adverse = sum(cell['unconditional_pass'] for cell in adverse)
    retained_adverse = sum(cell['regime'] == MISDIRECTED and cell['risk_pass'] and cell['gain_lower'] >= MINIMUM_GAIN
                           and cell['paired_gain_lower'] >= PRESERVATION for cell in adverse)
    quiet = sum(cell['false_alarm_upper'] <= .05 for cell in stationary)
    refused = sum(cell['control_pass'] for cell in controls)
    conditions = {(cell['family'], cell['regime']) for cell in final}
    joint = {target: sum(all(cell['risk_pass'] and cell[f'oracle_{target}'] for cell in ordinary
                             if (cell['family'], cell['regime']) == condition) for condition in conditions)
             for target in (80, 90)}
    component = (len(same) >= 2 and preserved == len(conditions) and safe_adverse == len(adverse)
                 and retained_adverse == len(stationary) and quiet == len(stationary) and refused == len(controls) == 2)
    return dict(conditions=len(conditions), sampled_dynamics_pass=len(dynamics[PHASES[0]]),
                final_dynamics_pass=len(dynamics[PHASES[-1]]), both_dynamics_pass=len(same), preserved_final=preserved,
                adverse_safety_pass=safe_adverse, retained_adverse_families=retained_adverse, stationary_pass=quiet,
                control_pass=refused, joint_80=joint[80], joint_90=joint[90], component_pass=component,
                passed=component and joint[80] == len(conditions))

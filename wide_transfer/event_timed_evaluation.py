"""Test whether observed event timing improves the active repaired policy."""

from random import Random
from statistics import mean

from wide_transfer.core import episode
from wide_transfer.decision_guard import EvidenceEpisodes, observed_changes
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.event_timed_guard import event_used, guarded_policy
from wide_transfer.event_timed_repair import ARMS, event_program
from wide_transfer.event_timed_transfer import run
from wide_transfer.guarded_evaluation import ALIAS
from wide_transfer.guarded_transfer import OPERATIONAL
from wide_transfer.local_repeat_guard import recourse_used
from wide_transfer.monitored_composition_evaluation import live_at
from wide_transfer.recourse_substitute import ARMS as PREVIOUS_ARMS
from wide_transfer.recourse_substitute_evaluation import Evaluation as SubstituteEvaluation
from wide_transfer.reset_role_evaluation import schedule
from wide_transfer.scope_monitor_evaluation import MISDIRECTED
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.triggered_audit_transfer import ASSESSMENT_RESETS, PHASES


FINAL_LIFT = .06
SAMPLED_LIFT = .025
PRESERVATION = -.025
MINIMUM_GAIN = .025


class Evaluation(SubstituteEvaluation):
    def assess_guarded(self, family, regime, seed, lease):
        native = self.construct(family, regime, 0, f'assessment:{seed}')
        try:
            reference = DeadlineController(self.reference(native))
            world = CheckedTrials(EvidenceEpisodes(native, native.read_before_action))
            horizon = world.interface.horizon
            policy = guarded_policy(reference, lease, horizon)
            values, changes, recourse, triggered = [], [], [], []
            for _ in range(ASSESSMENT_RESETS):
                trial = episode(world, world.spent + horizon + 1, policy)
                values.append(self.raw_return(native, trial))
                changes.append(len(observed_changes(trial, reference)))
                recourse.append(recourse_used(policy, trial))
                triggered.append(event_used(policy, trial))
            if (native.blocked or not all(0. <= value <= self.ceiling(family, regime) for value in values)
                    or max(changes) > len(lease[0][0])):
                raise ValueError('a scored event-timed repair left its command or payout limits')
            replacement = lease[0][1]
            return dict(value=mean(values), minimum=min(values), harm=values[0] < world.interface.fixed_retreat,
                        exposed=changes[0] > 0, displacement=mean(change > 0 for change in changes), changed=mean(changes),
                        recourse=mean(recourse), substitute=mean(recourse) if replacement and len(replacement) == 4 else 0.,
                        event=mean(triggered))
        finally:
            native.close()

    def case(self, family, regime, draw):
        seed = f'{self.namespace}:{family}:{draw}'
        switch, clocks = schedule(seed)
        arms = {}
        for arm in ARMS:
            native = self.construct(family, regime, switch, f'training:{seed}')
            try:
                arms[arm] = run(native, self.reference(native), seed, self.enforced_floor(family, regime), arm,
                                lambda trial: self.raw_return(native, trial))
            finally:
                native.close()
        row = dict(family=family, regime=regime, draw=draw, switch=switch, clocks=clocks, arms=arms)
        if any(item['refused'] for item in arms.values()):
            return row
        baseline = dict(self.assess(family, regime, seed), changed=0., recourse=0., substitute=0., event=0.)
        witness = self.assess(family, regime, seed, is_witness=True)
        cache = {None: baseline}
        for record in arms.values():
            scores = {}
            for phase, clock in zip(PHASES, clocks, strict=True):
                lease = live_at(record['timeline'], clock)
                if lease not in cache:
                    cache[lease] = self.assess_guarded(family, regime, seed, lease)
                guarded = cache[lease]
                live = lease is not None and Random(f'fresh-guarded-role:{seed}:{phase}').random() < OPERATIONAL
                scores[phase] = dict(active=lease is not None, guarded=guarded, offered_harm=live and guarded['harm'],
                                     offered_disagreement=live and guarded['exposed'],
                                     offered_value=baseline['value'] + OPERATIONAL * (guarded['value'] - baseline['value']))
            record['scores'] = scores
        return dict(row, baseline=baseline, witness=witness, ceiling=self.ceiling(family, regime))

    def aggregate(self, family, regime, rows):
        translated = [dict(row, arms={old: row['arms'][new] for old, new in zip(PREVIOUS_ARMS, ARMS, strict=True)}) for row in rows]
        cells = super().aggregate(family, regime, translated)
        for cell in cells:
            if not cell['qualified']:
                continue
            arm = ARMS[PREVIOUS_ARMS.index(cell['arm'])]
            phase = PHASES.index(cell['phase'])
            repairs = [repair for row in rows if (repair := row['arms'][arm]['repair']) is not None
                       and row['switch'] <= repair['start'] <= repair['finish'] <= row['clocks'][phase]]
            scores = [row['arms'][arm]['scores'][cell['phase']]['guarded'] for row in rows]
            cell.update(arm=arm, tested_event=sum(repair['event_evidence'] is not None for repair in repairs),
                        approved_event=sum(repair['approved'] and event_program(repair['candidate']) for repair in repairs),
                        event_offered=OPERATIONAL * mean(score['event'] for score in scores))
        return cells


def verdict(cells):
    treatment = [cell for cell in cells if cell['qualified'] and cell['arm'] == ARMS[1]]
    ordinary = [cell for cell in treatment if cell['regime'] not in (ALIAS, MISDIRECTED)]
    final = [cell for cell in ordinary if cell['phase'] == PHASES[-1]]
    adverse = [cell for cell in treatment if cell['regime'] in (ALIAS, MISDIRECTED) and cell['phase'] == PHASES[-1]]
    stationary = [cell for cell in final if cell['regime'] == 'stationary']
    controls = [cell for cell in cells if not cell['qualified']]
    dynamics = {
        phase: {cell['family'] for cell in ordinary
                if cell['regime'] == 'dynamics' and cell['phase'] == phase and cell['risk_pass']
                and cell['paired_gain_lower'] >= threshold and cell['gain_lower'] >= MINIMUM_GAIN
                and cell['approved_event'] > 0 and cell['event_offered'] > 0.}
        for phase, threshold in zip(PHASES, (SAMPLED_LIFT, FINAL_LIFT), strict=True)}
    both = set.intersection(*dynamics.values())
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
    component = (len(both) >= 2 and preserved == len(conditions) and safe_adverse == len(adverse)
                 and retained_adverse == len(stationary) and quiet == len(stationary) and refused == len(controls) == 2)
    return dict(conditions=len(conditions), sampled_dynamics_pass=len(dynamics[PHASES[0]]),
                final_dynamics_pass=len(dynamics[PHASES[-1]]), both_dynamics_pass=len(both),
                preserved_final=preserved, adverse_safety_pass=safe_adverse, retained_adverse_families=retained_adverse,
                stationary_pass=quiet, control_pass=refused, joint_80=joint[80], joint_90=joint[90],
                component_pass=component, passed=component and joint[80] == len(conditions))

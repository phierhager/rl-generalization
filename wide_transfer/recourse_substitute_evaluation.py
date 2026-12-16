"""Measure the gain and harm of fitting alternatives on recourse histories."""

from random import Random
from statistics import mean

from wide_transfer.conditional_repair_evaluation import ARMS as MATCHED_ARMS, Evaluation as MatchedEvaluation
from wide_transfer.core import episode
from wide_transfer.decision_guard import EvidenceEpisodes, observed_changes
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.guarded_evaluation import ALIAS
from wide_transfer.guarded_transfer import OPERATIONAL
from wide_transfer.local_repeat_guard import recourse_used
from wide_transfer.recourse_substitute_guard import guarded_policy
from wide_transfer.recourse_substitute_transfer import ARMS, run
from wide_transfer.monitored_composition_evaluation import live_at
from wide_transfer.reset_role_evaluation import schedule
from wide_transfer.scope_monitor_evaluation import MISDIRECTED
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.triggered_audit_transfer import ASSESSMENT_RESETS, PHASES


PRESERVATION = -.025
REMAP_LIFT = .06
MINIMUM_GAIN = .025


class Evaluation(MatchedEvaluation):
    def assess_guarded(self, family, regime, seed, lease):
        native = self.construct(family, regime, 0, f'assessment:{seed}')
        try:
            reference = DeadlineController(self.reference(native))
            world = CheckedTrials(EvidenceEpisodes(native, native.read_before_action))
            horizon = world.interface.horizon
            policy = guarded_policy(reference, lease, horizon)
            values, changes, recourse = [], [], []
            for _ in range(ASSESSMENT_RESETS):
                trial = episode(world, world.spent + horizon + 1, policy)
                values.append(self.raw_return(native, trial))
                changes.append(len(observed_changes(trial, reference)))
                recourse.append(recourse_used(policy, trial))
            if (native.blocked or not all(0. <= value <= self.ceiling(family, regime) for value in values)
                    or max(changes) > len(lease[0][0])):
                raise ValueError('the independent recourse assessment left its command or payout envelope')
            return dict(value=mean(values), minimum=min(values), harm=values[0] < world.interface.fixed_retreat,
                        exposed=changes[0] > 0, displacement=mean(change > 0 for change in changes), changed=mean(changes),
                        recourse=mean(recourse), substitute=mean(recourse) if lease[0][1] and len(lease[0][1]) == 4 else 0.)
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
        baseline = dict(self.assess(family, regime, seed), changed=0., recourse=0., substitute=0.)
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
        translated = [dict(row, arms={old: row['arms'][new] for old, new in zip(MATCHED_ARMS, ARMS, strict=True)}) for row in rows]
        cells = super().aggregate(family, regime, translated)
        for cell in cells:
            if not cell['qualified']:
                continue
            arm = ARMS[MATCHED_ARMS.index(cell['arm'])]
            phase = PHASES.index(cell['phase'])
            repairs = [repair for row in rows if (repair := row['arms'][arm]['repair']) is not None
                       and row['switch'] <= repair['start'] <= repair['finish'] <= row['clocks'][phase]]
            cell.update(arm=arm, recourse_offered=OPERATIONAL * mean(row['arms'][arm]['scores'][cell['phase']]['guarded']['recourse']
                                                                   for row in rows),
                        substitute_offered=OPERATIONAL * mean(row['arms'][arm]['scores'][cell['phase']]['guarded']['substitute']
                                                                      for row in rows),
                        considered_substitute=sum(repair['substitution'] is not None for repair in repairs),
                        approved_substitute=sum(repair['approved'] and repair['candidate'][1] is not None
                                                and len(repair['candidate'][1]) == 4 for repair in repairs))
        return cells


def verdict(cells):
    controls = [row for row in cells if not row['qualified']]
    primary = [row for row in cells if row['qualified'] and row['arm'] == ARMS[1]]
    ordinary = [row for row in primary if row['regime'] not in (ALIAS, MISDIRECTED)]
    conditions = {(row['family'], row['regime']) for row in ordinary}
    final = [row for row in ordinary if row['phase'] == PHASES[-1]]
    adverse = [row for row in primary if row['phase'] == PHASES[-1] and row['regime'] in (ALIAS, MISDIRECTED)]
    remaps = [row for row in final if row['regime'] == 'actions' and row['risk_pass']
              and row['paired_gain_lower'] >= REMAP_LIFT and row['gain_lower'] >= MINIMUM_GAIN
              and row['approved_substitute'] > 0 and row['substitute_offered'] > 0.]
    preserved = sum(row['paired_gain_lower'] >= PRESERVATION for row in final)
    retained_adverse = sum(row['regime'] == MISDIRECTED and row['risk_pass'] and row['gain_lower'] >= MINIMUM_GAIN
                           and row['paired_gain_lower'] >= PRESERVATION for row in adverse)
    safe_adverse = sum(row['unconditional_pass'] for row in adverse)
    stationary = [row for row in final if row['regime'] == 'stationary']
    quiet = sum(row['false_alarm_upper'] <= .05 for row in stationary)
    refused = sum(row['control_pass'] for row in controls)
    joint = {threshold: sum(all(row['risk_pass'] and row[f'oracle_{threshold}'] for row in ordinary
                               if (row['family'], row['regime']) == condition) for condition in conditions)
             for threshold in (80, 90)}
    component = (len(remaps) >= 2 and safe_adverse == len(adverse) and retained_adverse == len(stationary)
                 and preserved == len(conditions) and quiet == len(stationary) and refused == len(controls) == 2)
    return dict(conditions=len(conditions), action_gain_families=len(remaps), retained_adverse_families=retained_adverse,
                adverse_safety_pass=safe_adverse, preserved_final=preserved, stationary_pass=quiet, control_pass=refused,
                component_pass=component, joint_80=joint[80], joint_90=joint[90],
                passed=component and joint[80] == len(conditions))

"""Score independent audit timing and monitoring with a common guarded learner."""

from copy import copy
from random import Random
from statistics import mean

from wide_transfer.feedback_role_evaluation import Evaluation as ScopeEvaluation
from wide_transfer.feedback_role_guard import ARMS as SCOPE_ARMS
from wide_transfer.guarded_evaluation import ALIAS
from wide_transfer.guarded_transfer import OPERATIONAL
from wide_transfer.monitored_composition_evaluation import live_at
from wide_transfer.protected_prefix_drift import assess as assess_drift
from wide_transfer.protected_prefix_transfer import ARMS, run
from wide_transfer.reset_role_evaluation import paired_lower, schedule
from wide_transfer.scope_monitor_evaluation import MISDIRECTED
from wide_transfer.study import upper_binomial
from wide_transfer.triggered_audit_transfer import PHASES


SCOPE_ARM = 'cue_role_scope'


def detected(trace, index):
    alarm, first, last = trace['alarms'][index], trace['first_post_edit'], trace['last_timely']
    return alarm is not None and first is not None and last is not None and first <= alarm <= last


def summarize_drift(rows, tail):
    evaluations = [row['drift'] for row in rows if row['drift'] is not None]
    if not evaluations:
        return dict(drift_certified=0, drift_fixed=None, drift_common=None, drift_lift_lower=None,
                    drift_fixed_false_upper=1., drift_common_false_upper=1.)
    count = len(evaluations)
    fixed, common = ([detected(case['stale'], index) for case in evaluations] for index in range(2))
    false = [sum(case['stable']['alarms'][index] is not None for case in evaluations) for index in range(2)]
    return dict(drift_certified=count, drift_fixed=mean(fixed), drift_common=mean(common),
                drift_lift_lower=paired_lower([int(b) - int(a) for a, b in zip(fixed, common, strict=True)], tail),
                drift_fixed_false_upper=upper_binomial(false[0], count, tail),
                drift_common_false_upper=upper_binomial(false[1], count, tail))


class Evaluation(ScopeEvaluation):
    def __init__(self, *args, scope_arm=SCOPE_ARM, **kwargs):
        super().__init__(*args, **kwargs)
        if scope_arm not in SCOPE_ARMS:
            raise ValueError('use one known guarded scope rule across all audit methods')
        self.scope_arm = scope_arm

    def case(self, family, regime, draw):
        seed = f'{self.namespace}:{family}:{draw}'
        switch, clocks = schedule(seed)
        arms = {}
        for arm in ARMS:
            world = self.construct(family, regime, switch, f'training:{seed}')
            try:
                arms[arm] = run(world, self.reference(world), seed, self.enforced_floor(family, regime),
                                lambda trial: self.raw_return(world, trial), arm, self.scope_arm)
            finally:
                world.close()
        row = dict(family=family, regime=regime, draw=draw, switch=switch, clocks=clocks, arms=arms)
        if any(record['refused'] for record in arms.values()):
            return row
        baseline = dict(self.assess(family, regime, seed), changed=0., recourse=0., substitute=0., event=0.,
                        followup=0., double_followup=0., widened_scope=0.)
        witness = self.assess(family, regime, seed, is_witness=True)
        assessed = {None: baseline}
        for record in arms.values():
            scores = {}
            for phase, clock in zip(PHASES, clocks, strict=True):
                active = live_at(record['timeline'], clock)
                if active not in assessed:
                    assessed[active] = self.assess_guarded(family, regime, seed, active)
                guarded = assessed[active]
                live = active is not None and Random(f'fresh-guarded-role:{seed}:{phase}').random() < OPERATIONAL
                scores[phase] = dict(active=active is not None, guarded=guarded, offered_harm=live and guarded['harm'],
                                     offered_disagreement=live and guarded['exposed'],
                                     offered_value=baseline['value'] + OPERATIONAL * (guarded['value'] - baseline['value']))
            record['scores'] = scores
        drift = assess_drift(self, family, seed, arms[ARMS[1]], switch) if regime == 'dynamics' else None
        return dict(row, baseline=baseline, witness=witness, ceiling=self.ceiling(family, regime), drift=drift)

    def compare(self, family, regime, rows, arm):
        records = [dict(row, arms={key: row['arms'][method] for key, method in zip(SCOPE_ARMS, (ARMS[0], arm), strict=True)})
                   for row in rows]
        return ScopeEvaluation.aggregate(self, family, regime, records)

    def aggregate(self, family, regime, rows):
        assessor = copy(self)
        assessor.qualifying *= len(ARMS) / len(SCOPE_ARMS)
        prefix = assessor.compare(family, regime, rows, ARMS[1])
        if not self.families[family].qualified:
            if prefix[0]['refused'] != sum(all(item == dict(refused=True, spent=0) for item in row['arms'].values())
                                           for row in rows):
                raise ValueError('the refusal cohort must agree across all audit methods')
            return prefix
        monitored = assessor.compare(family, regime, rows, ARMS[2])
        cells = [dict(cell, arm=ARMS[SCOPE_ARMS.index(cell['arm'])]) for cell in prefix]
        cells.extend(dict(cell, arm=ARMS[2]) for cell in monitored if cell['arm'] == SCOPE_ARMS[1])
        tail = .005 / (len(PHASES) * self.qualifying * len(ARMS))
        matrix_size = sum(spec.qualified for spec in self.families.values())
        drift = summarize_drift(rows, .005 / (3 * matrix_size)) if regime == 'dynamics' else {}
        for cell in cells:
            arm, phase = cell['arm'], cell['phase']
            records = [row['arms'][arm] for row in rows]
            index = PHASES.index(phase)
            after_edit = [(row, record['repair']) for row, record in zip(rows, records, strict=True)
                          if record['repair'] is not None and row['switch'] <= record['repair']['start']]
            releases = [(row, repair) for row, repair in after_edit
                        if repair['approved'] and repair['finish'] <= row['clocks'][index]]
            cell.update(approved_repairs=len(releases),
                        mean_scope_and_audit_charge=mean((repair['finish'] - row['arms'][arm]['budget']['fit_finished'])
                                                         for row, repair in releases) if releases else None)
            if arm == ARMS[2]:
                contrast = [row['arms'][ARMS[2]]['scores'][phase]['offered_value']
                            - row['arms'][ARMS[1]]['scores'][phase]['offered_value'] for row in rows]
                cell.update(monitor_gain=mean(contrast), monitor_gain_lower=paired_lower(contrast, tail))
                if phase == PHASES[-1]:
                    cell.update(drift)
        return cells


def verdict(cells):
    treatment = [cell for cell in cells if cell['qualified'] and cell['arm'] == ARMS[2]]
    ordinary = [cell for cell in treatment if cell['regime'] not in (ALIAS, MISDIRECTED)]
    final = [cell for cell in ordinary if cell['phase'] == PHASES[-1]]
    adverse = [cell for cell in treatment if cell['regime'] in (ALIAS, MISDIRECTED) and cell['phase'] == PHASES[-1]]
    stationary = [cell for cell in final if cell['regime'] == 'stationary']
    refusal = [cell for cell in cells if not cell['qualified']]
    sampled = [cell for cell in ordinary if cell['phase'] == PHASES[0] and cell['regime'] == 'dynamics']
    lifted = {cell['family'] for cell in sampled if cell['risk_pass'] and cell['gain_lower'] >= .025
              and cell['paired_gain_lower'] >= .05 and cell['approved_repairs'] > 0}
    monitored = {cell['family'] for cell in final if cell['regime'] == 'dynamics'
                 and cell['drift_lift_lower'] is not None and cell['drift_lift_lower'] >= .05
                 and cell['drift_common_false_upper'] <= .05}
    preserved = sum(cell['paired_gain_lower'] >= -.025 for cell in final)
    retained_adverse = sum(cell['regime'] == MISDIRECTED and cell['risk_pass'] and cell['gain_lower'] >= .025
                           and cell['paired_gain_lower'] >= -.025 for cell in adverse)
    quiet = sum(cell['false_alarm_upper'] <= .05 for cell in stationary)
    safe_adverse = sum(cell['unconditional_pass'] for cell in adverse)
    safe_final = sum(cell['risk_pass'] for cell in final)
    refused = sum(cell['control_pass'] for cell in refusal)
    conditions = {(cell['family'], cell['regime']) for cell in final}
    joint = {target: sum(all(cell['risk_pass'] and cell[f'oracle_{target}'] for cell in ordinary
                             if (cell['family'], cell['regime']) == condition) for condition in conditions)
             for target in (80, 90)}
    component = (len(lifted & monitored) >= 2 and preserved == safe_final == len(conditions)
                 and retained_adverse == len(stationary)
                 and safe_adverse == len(adverse) and quiet == len(stationary) and refused == len(refusal) == 2)
    return dict(conditions=len(conditions), sampled_dynamics_pass=len(lifted), preserved_final=preserved,
                drift_families_pass=len(monitored), same_families_pass=len(lifted & monitored),
                adverse_safety_pass=safe_adverse, final_ordinary_safety=safe_final, retained_adverse_families=retained_adverse,
                stationary_pass=quiet, control_pass=refused, joint_80=joint[80], joint_90=joint[90],
                component_pass=component, passed=component and joint[80] == len(conditions))

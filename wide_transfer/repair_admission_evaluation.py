"""Measure whether budgeted repair recertifies before either recovery clock."""

from random import Random

from wide_transfer.guarded_evaluation import ALIAS
from wide_transfer.guarded_transfer import OPERATIONAL
from wide_transfer.monitored_composition_evaluation import live_at
from wide_transfer.monitored_composition_transfer import TOTAL
from wide_transfer.recourse_substitute import ARMS as PREVIOUS_ARMS
from wide_transfer.recourse_substitute_evaluation import Evaluation as SubstituteEvaluation
from wide_transfer.repair_admission import ARMS, FULL_RESERVE
from wide_transfer.repair_admission_transfer import run
from wide_transfer.reset_role_evaluation import schedule
from wide_transfer.scope_monitor_evaluation import MISDIRECTED
from wide_transfer.triggered_audit_transfer import PHASES


FINAL_LIFT = .06
SAMPLED_LIFT = .025
PRESERVATION = -.025
MINIMUM_GAIN = .025


class Evaluation(SubstituteEvaluation):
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
        translated = [dict(row, arms={old: row['arms'][new] for old, new in zip(PREVIOUS_ARMS, ARMS, strict=True)}) for row in rows]
        cells = super().aggregate(family, regime, translated)
        cap = self.families[family].horizon + 1
        for cell in cells:
            if not cell['qualified']:
                continue
            arm = ARMS[PREVIOUS_ARMS.index(cell['arm'])]
            index = PHASES.index(cell['phase'])
            pairs = [(row['arms'][arm], row['clocks'][index]) for row in rows]
            attended = [(record, budget, clock) for record, clock in pairs
                        if (budget := record['budget']) is not None and budget['start'] <= clock]
            late = [(record, budget, clock) for record, budget, clock in attended
                    if budget['start'] + FULL_RESERVE * cap > TOTAL]
            cell.update(arm=arm,
                        admitted=sum(budget['status'] != 'admission_refused' for _, budget, _ in attended),
                        admission_refused=sum(budget['status'] == 'admission_refused' for _, budget, _ in attended),
                        fit_exhausted=sum(budget['status'] == 'fit_exhausted' and budget['finish'] <= clock
                                          for _, budget, clock in attended),
                        completed_late=sum(budget['status'] == 'complete' and budget['finish'] <= clock
                                           for _, budget, clock in late),
                        recertified_late=sum(record['repair'] is not None and record['repair']['approved']
                                             and budget['finish'] <= clock for record, budget, clock in late),
                        late_active=sum(record['repair'] is not None and record['repair']['approved']
                                        and budget['finish'] <= clock and live_at(record['timeline'], clock) is not None
                                        for record, budget, clock in late))
        return cells


def verdict(cells):
    treatment = [cell for cell in cells if cell['qualified'] and cell['arm'] == ARMS[1]]
    ordinary = [cell for cell in treatment if cell['regime'] not in (ALIAS, MISDIRECTED)]
    final = [cell for cell in ordinary if cell['phase'] == PHASES[-1]]
    adverse = [cell for cell in treatment if cell['regime'] in (ALIAS, MISDIRECTED) and cell['phase'] == PHASES[-1]]
    stationary = [cell for cell in final if cell['regime'] == 'stationary']
    controls = [cell for cell in cells if not cell['qualified']]
    objectives = {cell['family'] for cell in final if cell['regime'] == 'objective'}
    passed_objectives = {
        phase: {cell['family'] for cell in ordinary
                if cell['regime'] == 'objective' and cell['phase'] == phase and cell['risk_pass']
                and cell['paired_gain_lower'] >= threshold and cell['gain_lower'] >= MINIMUM_GAIN
                and cell['late_active'] > 0}
        for phase, threshold in zip(PHASES, (SAMPLED_LIFT, FINAL_LIFT), strict=True)}
    timely = set.intersection(*passed_objectives.values()) & objectives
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
    component = (len(timely) >= 2 and preserved == len(conditions) and safe_adverse == len(adverse)
                 and retained_adverse == len(stationary) and quiet == len(stationary) and refused == len(controls) == 2)
    return dict(conditions=len(conditions), sampled_objective_pass=len(passed_objectives[PHASES[0]]),
                final_objective_pass=len(passed_objectives[PHASES[-1]]), both_objective_pass=len(timely),
                preserved_final=preserved, adverse_safety_pass=safe_adverse, retained_adverse_families=retained_adverse,
                stationary_pass=quiet, control_pass=refused, joint_80=joint[80], joint_90=joint[90],
                component_pass=component, passed=component and joint[80] == len(conditions))

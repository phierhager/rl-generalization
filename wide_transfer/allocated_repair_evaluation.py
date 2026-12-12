"""Measure audit budget and feedback fit under matched recovery assessments."""

from copy import copy
from itertools import product
from random import Random
from statistics import mean

from wide_transfer.allocated_repair import ARMS, MONITORS, run
from wide_transfer.feedback_role_evaluation import Evaluation as ScopeEvaluation
from wide_transfer.feedback_role_guard import ARMS as SCOPE_ARMS
from wide_transfer.guarded_transfer import OPERATIONAL
from wide_transfer.monitored_composition_evaluation import live_at
from wide_transfer.panel import REGIMES
from wide_transfer.protected_prefix_drift import assess as assess_drift
from wide_transfer.protected_prefix_evaluation import summarize_drift
from wide_transfer.reset_role_evaluation import paired_lower, schedule
from wide_transfer.scope_monitor_evaluation import MISDIRECTED
from wide_transfer.triggered_audit_transfer import CLOCK, PHASES


AUDIT_SAVINGS = 1024
GAIN_LIFT = .015
MINIMUM_GAIN = .025
PRESERVATION = -.025
RISK_LIMIT = .05


def after_edit(row, outcome):
    repair = outcome['repair']
    return repair if repair is not None and row['switch'] <= repair['start'] else None


class Evaluation(ScopeEvaluation):
    def __init__(self, *args, monitor, **kwargs):
        super().__init__(*args, **kwargs)
        if monitor not in MONITORS:
            raise ValueError('select one frozen withdrawal monitor for all comparisons')
        self.monitor = monitor
        self.scope_arm = SCOPE_ARMS[1]

    def case(self, family, regime, draw):
        seed = f'{self.namespace}:{family}:{draw}'
        switch, clocks = schedule(seed)
        arms = {}
        for arm in ARMS:
            world = self.construct(family, regime, switch, f'training:{seed}')
            try:
                arms[arm] = run(world, self.reference(world), seed, self.enforced_floor(family, regime),
                                lambda result: self.raw_return(world, result), arm, self.monitor)
            finally:
                world.close()
        row = dict(family=family, regime=regime, draw=draw, switch=switch, clocks=clocks, arms=arms)
        if any(item['refused'] for item in arms.values()):
            return row
        baseline = dict(self.assess(family, regime, seed), changed=0., recourse=0., substitute=0., event=0.,
                        followup=0., double_followup=0., widened_scope=0.)
        assessed = {None: baseline}
        for outcome in arms.values():
            scores = {}
            for phase, clock in zip(PHASES, clocks, strict=True):
                active = live_at(outcome['timeline'], clock)
                if active not in assessed:
                    assessed[active] = self.assess_guarded(family, regime, seed, active)
                result = assessed[active]
                offered = active is not None and Random(f'fresh-guarded-role:{seed}:{phase}').random() < OPERATIONAL
                scores[phase] = dict(active=active is not None, guarded=result, offered_harm=offered and result['harm'],
                                     offered_disagreement=offered and result['exposed'],
                                     offered_value=baseline['value'] + OPERATIONAL * (result['value'] - baseline['value']))
            outcome['scores'] = scores
        drift = assess_drift(self, family, seed, arms[ARMS[2]], switch) if regime == 'dynamics' else None
        return dict(row, baseline=baseline, witness=self.assess(family, regime, seed, is_witness=True),
                    ceiling=self.ceiling(family, regime), drift=drift)

    def compare(self, family, regime, rows, challenger):
        mapped = [dict(row, arms={key: row['arms'][arm] for key, arm in zip(SCOPE_ARMS, (ARMS[0], challenger), strict=True)})
                  for row in rows]
        return ScopeEvaluation.aggregate(self, family, regime, mapped)

    def aggregate(self, family, regime, rows):
        evaluator = copy(self)
        evaluator.qualifying *= len(ARMS) / len(SCOPE_ARMS)
        audit = evaluator.compare(family, regime, rows, ARMS[1])
        if not self.families[family].qualified:
            refused = sum(all(result == dict(refused=True, spent=0) for result in row['arms'].values()) for row in rows)
            if audit[0]['refused'] != refused:
                raise ValueError('all methods must refuse the same unprotected interfaces')
            return audit
        wider = evaluator.compare(family, regime, rows, ARMS[2])
        cells = [dict(cell, arm=ARMS[SCOPE_ARMS.index(cell['arm'])]) for cell in audit]
        cells.extend(dict(cell, arm=ARMS[2]) for cell in wider if cell['arm'] == SCOPE_ARMS[1])
        tail = .005 / (2 * len(PHASES) * self.qualifying * len(ARMS))
        audit_ceiling = CLOCK[1] * (self.families[family].horizon + 1)
        family_count = sum(spec.qualified for spec in self.families.values())
        drift = summarize_drift(rows, .005 / (3 * family_count)) if regime == 'dynamics' else {}
        for cell in cells:
            arm, phase = cell['arm'], cell['phase']
            index = PHASES.index(phase)
            gain, charge, audit_complete, repairs = [], [], [], 0
            for row in rows:
                current, control = (row['arms'][name] for name in (arm, ARMS[0]))
                actual, fixed = (after_edit(row, outcome) for outcome in (current, control))
                repairs += bool(actual and actual['approved'] and actual['finish'] <= row['clocks'][index])
                if actual and actual['audit_log']:
                    audit_complete.append(actual['finish'] - actual['audit_log']['start'])
                if actual and fixed and actual['audit_log'] and fixed['audit_log']:
                    measured = actual['finish'] - actual['audit_log']['start']
                    baseline = fixed['finish'] - fixed['audit_log']['start']
                    charge.append((baseline - measured) / audit_ceiling)
                if arm == ARMS[2]:
                    gain.append(current['scores'][phase]['offered_value'] - row['arms'][ARMS[1]]['scores'][phase]['offered_value'])
            cell.update(approved_repairs=repairs, compared_audits=len(charge),
                        mean_audit_interactions=mean(audit_complete) if audit_complete else None,
                        paired_audit_savings_lower=audit_ceiling * paired_lower(charge, tail) if charge else None,
                        paired_feedback_gain_lower=paired_lower(gain, tail) if gain else None)
            if arm == ARMS[2] and phase == PHASES[-1]:
                cell.update(drift)
        return cells


def verdict(cells):
    eligible = [cell for cell in cells if cell['qualified']]
    improved_audits = {cell['family'] for cell in eligible if cell['arm'] == ARMS[1]
                       and cell['phase'] == PHASES[0] and cell['regime'] == 'dynamics' and cell['risk_pass']
                       and cell['gain_lower'] >= MINIMUM_GAIN and cell['paired_gain_lower'] >= GAIN_LIFT
                       and cell['approved_repairs'] > 0 and cell['paired_audit_savings_lower'] is not None
                       and cell['paired_audit_savings_lower'] >= AUDIT_SAVINGS}
    combined = [cell for cell in eligible if cell['arm'] == ARMS[2]]
    ordinary = [cell for cell in combined if cell['regime'] in REGIMES]
    final = [cell for cell in ordinary if cell['phase'] == PHASES[1]]
    improved_fit = {cell['family'] for cell in final if cell['regime'] == 'dynamics' and cell['risk_pass']
                    and cell['gain_lower'] >= MINIMUM_GAIN and cell['paired_feedback_gain_lower'] >= GAIN_LIFT}
    stationary = [cell for cell in final if cell['regime'] == 'stationary']
    dynamics = [cell for cell in final if cell['regime'] == 'dynamics']
    adverse = [cell for cell in combined if cell['regime'] not in REGIMES and cell['phase'] == PHASES[1]]
    refusal = [cell for cell in cells if not cell['qualified']]
    preserved = sum(cell['paired_gain_lower'] >= PRESERVATION for cell in final)
    passed_harm = sum(cell['risk_pass'] for cell in final)
    quiet = sum(cell['false_alarm_upper'] <= RISK_LIMIT for cell in stationary)
    safe_adverse = sum(cell['unconditional_pass'] for cell in adverse)
    retained_adverse = sum(cell['regime'] == MISDIRECTED and cell['risk_pass'] and cell['gain_lower'] >= MINIMUM_GAIN
                           and cell['paired_gain_lower'] >= PRESERVATION for cell in adverse)
    refused = sum(cell['control_pass'] for cell in refusal)
    conditions = {(cell['family'], cell['regime']) for cell in final}
    families = {cell['family'] for cell in final}
    roster = {(cell['family'], cell['regime'], cell['phase']) for cell in ordinary}
    if len(families) != 3 or len(ordinary) != len(roster) or roster != set(product(families, REGIMES, PHASES)):
        raise ValueError('every ordinary condition must have one assessment at both recovery clocks')
    joint = {target: sum(all(cell['risk_pass'] and cell[f'oracle_{target}'] for cell in ordinary
                             if (cell['family'], cell['regime']) == condition) for condition in conditions)
             for target in (80, 90)}
    same = len(improved_audits & improved_fit)
    drift_cells = [cell for cell in dynamics if cell.get('drift_lift_lower') is not None]
    drift_pass = sum(cell['drift_lift_lower'] >= RISK_LIMIT and cell['drift_common_false_upper'] <= RISK_LIMIT
                     for cell in drift_cells)
    component = (same >= 2 and preserved == passed_harm == len(conditions) and safe_adverse == len(adverse) == 6
                 and quiet == retained_adverse == len(stationary) == 3 and refused == len(refusal) == 2)
    return dict(conditions=len(conditions), audit_families_pass=len(improved_audits), fit_families_pass=len(improved_fit),
                same_families_pass=same, preserved_final=preserved, final_ordinary_safety=passed_harm,
                adverse_safety_pass=safe_adverse, retained_adverse_families=retained_adverse, stationary_pass=quiet,
                drift_families_pass=drift_pass,
                control_pass=refused, joint_80=joint[80], joint_90=joint[90], component_pass=component,
                passed=component and joint[80] == len(conditions))

"""Measure audit budget and feedback fit under matched recovery assessments."""

from copy import copy
from random import Random
from statistics import mean

from wide_transfer.allocated_repair import ARMS, MONITORS, run
from wide_transfer.feedback_role_evaluation import Evaluation as ScopeEvaluation
from wide_transfer.feedback_role_guard import ARMS as SCOPE_ARMS
from wide_transfer.guarded_transfer import OPERATIONAL
from wide_transfer.monitored_composition_evaluation import live_at
from wide_transfer.monitored_composition_transfer import TOTAL
from wide_transfer.reset_role_evaluation import paired_lower, schedule
from wide_transfer.triggered_audit_transfer import PHASES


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
        return dict(row, baseline=baseline, witness=self.assess(family, regime, seed, is_witness=True),
                    ceiling=self.ceiling(family, regime))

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
                    charge.append((baseline - measured) / TOTAL)
                if arm == ARMS[2]:
                    gain.append(current['scores'][phase]['offered_value'] - row['arms'][ARMS[1]]['scores'][phase]['offered_value'])
            cell.update(approved_repairs=repairs, compared_audits=len(charge),
                        mean_audit_interactions=mean(audit_complete) if audit_complete else None,
                        paired_audit_savings_lower=TOTAL * paired_lower(charge, tail) if charge else None,
                        paired_feedback_gain_lower=paired_lower(gain, tail) if gain else None)
        return cells

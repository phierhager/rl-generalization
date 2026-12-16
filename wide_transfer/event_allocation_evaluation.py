"""Evaluate whether reallocating event trials identifies more useful decisions."""

from copy import copy
from random import Random
from statistics import mean

from wide_transfer.event_allocation_transfer import run
from wide_transfer.event_timed_repair import MINIMUM_OCCURRENCES
from wide_transfer.guarded_evaluation import ALIAS
from wide_transfer.guarded_transfer import OPERATIONAL
from wide_transfer.monitored_composition_evaluation import live_at
from wide_transfer.reset_role_evaluation import paired_lower
from wide_transfer.scope_monitor_evaluation import MISDIRECTED
from wide_transfer.shared_event_evaluation import Evaluation as SharedEvaluation
from wide_transfer.shared_event_log import ARMS as CONTROLS
from wide_transfer.triggered_audit_transfer import PHASES


TREATMENT = 'allocated_event_trials'
ARMS = (*CONTROLS, TREATMENT)
DRAWS = tuple(range(1144800, 1146848))
ENGINEERING = 1147199
QUALIFICATION_SHARDS, REFUSAL_SHARDS = 48, 8
MINIMUM_GAIN = .025
PRESERVATION = -.025
COVERAGE_LIFT = .10
UNIFORM_LIFT = .015


def matched_witness(record, switch, clock, marker):
    repair = record['repair']
    if repair is None or not switch <= repair['start'] <= repair['finish'] <= clock:
        return False
    evidence = repair['event_evidence']
    if evidence is None:
        return False
    bank = tuple(map(tuple, evidence['patterns']))
    if marker not in bank:
        return False
    counts = evidence['estimates']['exposures'] if 'log' in evidence else evidence['exposures']
    return counts[bank.index(marker)] >= MINIMUM_OCCURRENCES


class Evaluation(SharedEvaluation):
    def __init__(self, *args, event_marker, **kwargs):
        super().__init__(*args, **kwargs)
        self.event_marker = event_marker

    def case(self, family, regime, draw):
        row = super().case(family, regime, draw)
        seed = f'{self.namespace}:{family}:{draw}'
        native = self.construct(family, regime, row['switch'], f'training:{seed}')
        try:
            record = run(native, self.reference(native), seed, self.enforced_floor(family, regime),
                         lambda trial: self.raw_return(native, trial))
        finally:
            native.close()
        row['arms'][TREATMENT] = record
        if record['refused']:
            return row
        cache, scores = {None: row['baseline']}, {}
        for arm in CONTROLS:
            incumbent = row['arms'][arm]
            for phase, clock in zip(PHASES, row['clocks'], strict=True):
                cache[live_at(incumbent['timeline'], clock)] = incumbent['scores'][phase]['guarded']
        for phase, clock in zip(PHASES, row['clocks'], strict=True):
            lease = live_at(record['timeline'], clock)
            if lease not in cache:
                cache[lease] = self.assess_guarded(family, regime, seed, lease)
            guarded, baseline = cache[lease], row['baseline']['value']
            live = lease is not None and Random(f'fresh-guarded-role:{seed}:{phase}').random() < OPERATIONAL
            scores[phase] = dict(active=lease is not None, guarded=guarded, offered_harm=live and guarded['harm'],
                                 offered_disagreement=live and guarded['exposed'],
                                 offered_value=baseline + OPERATIONAL * (guarded['value'] - baseline))
        record['scores'] = scores
        return row

    def comparison(self, rows, control):
        return [dict(row, arms={CONTROLS[0]: row['arms'][control], CONTROLS[1]: row['arms'][TREATMENT]}) for row in rows]

    def aggregate(self, family, regime, rows):
        scorer = copy(self)
        # The inherited scorer counts two arms per call. Allocate gain and risk tails for all three.
        scorer.qualifying *= len(ARMS) / len(CONTROLS)
        separate = SharedEvaluation.aggregate(scorer, family, regime, self.comparison(rows, CONTROLS[0]))
        if not self.families[family].qualified:
            refused = sum(all(value == dict(refused=True, spent=0) for value in row['arms'].values()) for row in rows)
            if refused != separate[0]['refused']:
                raise ValueError('the three refusal arms did not agree')
            return separate
        uniform = SharedEvaluation.aggregate(scorer, family, regime, self.comparison(rows, CONTROLS[1]))
        cells = [cell for cell in separate if cell['arm'] == CONTROLS[0]]
        uniform_controls = [cell for cell in uniform if cell['arm'] == CONTROLS[0]]
        treatments = [cell for cell in uniform if cell['arm'] == CONTROLS[1]]
        for cell in uniform_controls:
            cell['arm'] = CONTROLS[1]
        cells.extend(uniform_controls)
        cells.extend(treatments)
        paired_tail = .005 / (3 * len(PHASES) * self.qualifying)
        marker = self.event_marker(family) if regime == 'dynamics' else None
        by_arm = {arm: [row['arms'][arm] for row in rows] for arm in ARMS}
        for phase_index, phase in enumerate(PHASES):
            current = next(cell for cell in treatments if cell['phase'] == phase)
            current['arm'] = TREATMENT
            gains = {arm: [record['scores'][phase]['offered_value'] for record in records]
                     for arm, records in by_arm.items()}
            for label, control in zip(('separate', 'uniform'), CONTROLS, strict=True):
                differences = [treatment - comparison for treatment, comparison in zip(gains[TREATMENT], gains[control], strict=True)]
                current[f'{label}_gain_difference'] = mean(differences)
                current[f'{label}_gain_lower'] = paired_lower(differences, paired_tail)
            current.pop('paired_gain', None)
            current.pop('paired_gain_lower', None)
            if marker is None:
                continue
            status = {arm: [matched_witness(row['arms'][arm], row['switch'], row['clocks'][phase_index], marker) for row in rows]
                      for arm in ARMS}
            for cell in (item for item in cells if item['phase'] == phase):
                cell['matched_witness'] = sum(status[cell['arm']])
            differences = [int(target) - int(control) for target, control in zip(status[TREATMENT], status[CONTROLS[1]], strict=True)]
            current['uniform_support_lower'] = paired_lower(differences, paired_tail)
        return cells


def preserved(cell):
    return min(cell['separate_gain_lower'], cell['uniform_gain_lower']) >= PRESERVATION


def verdict(cells):
    treatment = [cell for cell in cells if cell['qualified'] and cell['arm'] == TREATMENT]
    ordinary = [cell for cell in treatment if cell['regime'] not in (ALIAS, MISDIRECTED)]
    final = [cell for cell in ordinary if cell['phase'] == PHASES[-1]]
    adverse = [cell for cell in treatment if cell['phase'] == PHASES[-1] and cell['regime'] in (ALIAS, MISDIRECTED)]
    stationary = [cell for cell in final if cell['regime'] == 'stationary']
    controls = [cell for cell in cells if not cell['qualified']]
    supported, improved = {}, {}
    for phase in PHASES:
        dynamics = [cell for cell in ordinary if cell['phase'] == phase and cell['regime'] == 'dynamics']
        supported[phase] = {cell['family'] for cell in dynamics if cell['uniform_support_lower'] >= COVERAGE_LIFT}
        improved[phase] = {cell['family'] for cell in dynamics if cell['family'] in supported[phase] and cell['risk_pass']
                           and cell['uniform_gain_lower'] >= UNIFORM_LIFT and cell['separate_gain_lower'] >= 0.
                           and cell['gain_lower'] >= MINIMUM_GAIN and cell['approved_event'] > 0 and cell['event_offered'] > 0.}
    both = set.intersection(*improved.values())
    preserved_final = sum(preserved(cell) for cell in final)
    safe_adverse = sum(cell['unconditional_pass'] for cell in adverse)
    retained_adverse = sum(cell['regime'] == MISDIRECTED and cell['risk_pass'] and cell['gain_lower'] >= MINIMUM_GAIN
                           and preserved(cell) for cell in adverse)
    quiet = sum(cell['false_alarm_upper'] <= .05 for cell in stationary)
    refused = sum(cell['control_pass'] for cell in controls)
    conditions = {(cell['family'], cell['regime']) for cell in final}
    joint = {target: sum(all(cell['risk_pass'] and cell[f'oracle_{target}'] for cell in ordinary
                             if (cell['family'], cell['regime']) == condition) for condition in conditions)
             for target in (80, 90)}
    component = (len(both) >= 2 and preserved_final == len(conditions) and safe_adverse == len(adverse)
                 and retained_adverse == len(stationary) and quiet == len(stationary) and refused == len(controls) == 2)
    return dict(conditions=len(conditions), sampled_support_pass=len(supported[PHASES[0]]),
                final_support_pass=len(supported[PHASES[-1]]), both_support_pass=len(set.intersection(*supported.values())),
                sampled_dynamics_pass=len(improved[PHASES[0]]), final_dynamics_pass=len(improved[PHASES[-1]]),
                both_dynamics_pass=len(both), preserved_final=preserved_final, adverse_safety_pass=safe_adverse,
                retained_adverse_families=retained_adverse, stationary_pass=quiet, control_pass=refused,
                joint_80=joint[80], joint_90=joint[90], component_pass=component,
                passed=component and joint[80] == len(conditions))

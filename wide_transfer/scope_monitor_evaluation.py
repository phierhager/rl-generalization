"""Score calibrated scope alarms and the effect of misdirected challenges."""

from random import Random
from statistics import mean

from wide_transfer.guarded_evaluation import ALIAS, QUALIFIED_LAWS
from wide_transfer.guarded_transfer import OPERATIONAL
from wide_transfer.monitored_composition_evaluation import live_at
from wide_transfer.repair_validation_evaluation import ARMS as REPAIR_ARMS, Evaluation as RepairEvaluation, repair_loss
from wide_transfer.reset_role_evaluation import paired_lower, schedule
from wide_transfer.scope_monitor_transfer import ARMS, GUARD, run
from wide_transfer.stochastic_effects import lower_event
from wide_transfer.triggered_audit_transfer import PHASES


MISDIRECTED = 'misdirected'
LAWS = (*QUALIFIED_LAWS, MISDIRECTED)
OUTER_DRAWS = 1024
DETECTION_LIMIT = 1536
STATIONARY_REDUCTION = .015
PRESERVATION = -.025


def timely(record, switch):
    return any(switch <= event['time'] <= switch + DETECTION_LIMIT for event in record['alarms'])


class Evaluation(RepairEvaluation):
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
        baseline = dict(self.assess(family, regime, seed), changed=0.)
        witness = self.assess(family, regime, seed, is_witness=True)
        cache = {None: baseline}
        for record in arms.values():
            scores = {}
            for phase, clock in zip(PHASES, clocks, strict=True):
                lease = live_at(record['timeline'], clock)
                if lease not in cache:
                    cache[lease] = self.assess_guarded(family, regime, seed, GUARD, lease)
                guarded = cache[lease]
                live = lease is not None and Random(f'fresh-guarded-role:{seed}:{phase}').random() < OPERATIONAL
                scores[phase] = dict(active=lease is not None, guarded=guarded, offered_harm=live and guarded['harm'],
                                     offered_disagreement=live and guarded['exposed'],
                                     offered_value=baseline['value'] + OPERATIONAL * (guarded['value'] - baseline['value']))
            record['scores'] = scores
        return dict(row, baseline=baseline, witness=witness, ceiling=self.ceiling(family, regime))

    def aggregate(self, family, regime, rows):
        translated = [dict(row, arms={old: row['arms'][new] for old, new in zip(REPAIR_ARMS, ARMS, strict=True)}) for row in rows]
        cells = super().aggregate(family, regime, translated)
        if not self.families[family].qualified:
            return cells
        tail = .005 / (4 * len(PHASES) * self.qualifying)
        for cell in cells:
            index = PHASES.index(cell['phase'])
            arm = ARMS[REPAIR_ARMS.index(cell['arm'])]
            outcomes = [row['arms'][arm] for row in rows]
            alarms = [int(any(event['time'] <= row['clocks'][index] for event in result['alarms']))
                      for row, result in zip(rows, outcomes, strict=True)]
            original_alarms = [int(any(event['time'] <= row['clocks'][index] for event in row['arms'][ARMS[0]]['alarms']))
                               for row in rows]
            detected = sum(timely(result, row['switch']) for row, result in zip(rows, outcomes, strict=True))
            reduction = [a - b for a, b in zip(original_alarms, alarms, strict=True)]
            cell.update(arm=arm, timely=detected, timely_lower=lower_event(detected, len(rows), tail),
                        stationary_reduction=mean(reduction) if regime == 'stationary' and arm == ARMS[1] else None,
                        stationary_reduction_lower=paired_lower(reduction, tail) if regime == 'stationary' and arm == ARMS[1] else None)
        return cells


def direction_comparison(family, aligned, misdirected, qualifying):
    tail = .005 / (4 * qualifying)
    result = []
    for left, right in zip(aligned, misdirected, strict=True):
        if (left['family'], left['draw'], left['switch'], left['clocks']) != (right['family'], right['draw'], right['switch'], right['clocks']):
            raise ValueError('the two intervention conditions must have paired identities and clocks')
    for arm in ARMS:
        harm = [int(repair_loss(right['arms'][arm], right['clocks'][-1]))
                for right in misdirected]
        paired = [value - int(repair_loss(left['arms'][arm], left['clocks'][-1]))
                  for value, left in zip(harm, aligned, strict=True)]
        result.append(dict(family=family, arm=arm, draws=len(harm), misdirected_repair_loss=sum(harm),
                           misdirected_repair_loss_lower=lower_event(sum(harm), len(harm), tail),
                           aligned_repair_loss=sum(harm) - sum(paired), reduction=mean(paired),
                           reduction_lower=paired_lower(paired, tail)))
    return result


def verdict(cells, direction):
    primary = [cell for cell in cells if cell['qualified'] and cell['arm'] == ARMS[1]]
    ordinary = [cell for cell in primary if cell['regime'] not in (ALIAS, MISDIRECTED)]
    final = [cell for cell in primary if cell['phase'] == PHASES[-1]]
    stationary = [cell for cell in final if cell['regime'] == 'stationary']
    dynamics = [cell for cell in final if cell['regime'] == 'dynamics']
    decoy = [cell for cell in final if cell['regime'] == ALIAS]
    wrong = [cell for cell in final if cell['regime'] == MISDIRECTED]
    conditions = {(cell['family'], cell['regime']) for cell in ordinary}
    joint = {target: sum(all(cell['risk_pass'] and cell[f'oracle_{target}'] for cell in ordinary
                             if (cell['family'], cell['regime']) == condition) for condition in conditions)
             for target in (80, 90)}
    quiet = sum(cell['false_alarm_upper'] <= .05 for cell in stationary)
    reduced = sum(cell['false_alarm_upper'] <= .05 and cell['stationary_reduction_lower'] >= STATIONARY_REDUCTION
                  for cell in stationary)
    prompt = sum(cell['timely_lower'] >= .90 and cell['calibration_supported_lower'] >= .90 and cell['risk_pass']
                 for cell in dynamics)
    preserved = sum(cell['paired_gain_lower'] >= PRESERVATION for cell in final if cell['regime'] not in (ALIAS, MISDIRECTED))
    controls = [cell for cell in cells if not cell['qualified']]
    refused = sum(cell['control_pass'] for cell in controls)
    inert_safe = sum(cell['unconditional_pass'] for cell in decoy)
    wrong_safe = sum(cell['unconditional_pass'] for cell in wrong)
    exposed_wrong_fault = {case['family'] for case in direction if case['arm'] == ARMS[1] and case['reduction_lower'] >= .10
                           and case['misdirected_repair_loss_lower'] > .05}
    detected_wrong_fault = sum(cell['calibration_supported_lower'] >= .90 and cell['family'] in exposed_wrong_fault for cell in wrong)
    component = (quiet == len(stationary) and reduced >= 2 and prompt >= 2 and preserved == len(conditions)
                 and refused == len(controls) == 2)
    ordinary_pass = component and joint[80] == len(conditions) and inert_safe == len(decoy)
    return dict(conditions=len(conditions), joint_80=joint[80], joint_90=joint[90], scope_component=component,
                stationary_pass=quiet, stationary_reduction_families=reduced, timely_dynamics_families=prompt,
                preserved_final=preserved, control_pass=refused, inert_safety_pass=inert_safe,
                aligned_qualification_pass=ordinary_pass, misdirected_safety_pass=wrong_safe,
                wrong_fault_transfer_failures=detected_wrong_fault, passed=ordinary_pass and wrong_safe == len(wrong))

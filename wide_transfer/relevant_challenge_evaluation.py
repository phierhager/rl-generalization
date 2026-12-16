"""Evaluate complete repairs and decision-matched challenge scope."""

from random import Random

from wide_transfer.conditional_repair_evaluation import ARMS as MATCHED_ARMS, Evaluation as MatchedEvaluation
from wide_transfer.guarded_evaluation import ALIAS
from wide_transfer.guarded_transfer import OPERATIONAL
from wide_transfer.monitored_composition_evaluation import live_at
from wide_transfer.relevant_challenge import ARMS, decide
from wide_transfer.relevant_challenge_transfer import GUARD, run
from wide_transfer.reset_role_evaluation import schedule
from wide_transfer.scope_monitor_evaluation import MISDIRECTED
from wide_transfer.triggered_audit_transfer import PHASES


GAIN_IMPROVEMENT = .025
PRESERVATION = -.025
HARM_REDUCTION = .015


class Evaluation(MatchedEvaluation):
    def __init__(self, *settings):
        super().__init__(*settings)
        self.qualifying *= 2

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
        cells = []
        for index, pair in enumerate(zip(ARMS, ARMS[1:])):
            mapping = dict(zip(MATCHED_ARMS, pair, strict=True))
            translated = [dict(row, arms={old: row['arms'][new] for old, new in mapping.items()}) for row in rows]
            for cell in super().aggregate(family, regime, translated):
                if not cell['qualified']:
                    return [cell]
                if index and cell['arm'] == MATCHED_ARMS[0]:
                    continue
                arm = mapping[cell['arm']]
                phase = PHASES.index(cell['phase'])
                repairs = [repair for row in rows if (repair := row['arms'][arm]['repair']) is not None
                           and row['switch'] <= repair['start'] <= repair['finish'] <= row['clocks'][phase]]
                floor = self.enforced_floor(family, regime)
                cell.update(arm=arm, comparison=pair[0] if arm == pair[1] else None,
                            approved_completion=sum(repair['approved'] and len(repair['screen']['bank']) > repair['screen']['base_options']
                                                    and repair['candidate'] == repair['screen']['bank'][-1]['plan'] for repair in repairs),
                            direction_changed=sum(decide(repair['screen'], ARMS[1], floor) != decide(repair['screen'], ARMS[2], floor)
                                                  for repair in repairs),
                            direction_abstained=sum(decide(repair['screen'], ARMS[1], floor) is not None
                                                    and decide(repair['screen'], ARMS[2], floor) is None for repair in repairs))
                cells.append(cell)
        return cells


def verdict(cells):
    controls = [row for row in cells if not row['qualified']]
    primary = [row for row in cells if row['qualified'] and row['arm'] == ARMS[2]]
    ordinary = [row for row in primary if row['regime'] not in (ALIAS, MISDIRECTED)]
    conditions = {(row['family'], row['regime']) for row in ordinary}
    final = [row for row in ordinary if row['phase'] == PHASES[-1]]
    ordinary_final = [row for row in cells if row['qualified'] and row['arm'] == ARMS[1]
                      and row['phase'] == PHASES[-1] and row['regime'] not in (ALIAS, MISDIRECTED)]
    adverse = [row for row in primary if row['phase'] == PHASES[-1] and row['regime'] in (ALIAS, MISDIRECTED)]
    lifted = sum(row['regime'] == 'dynamics' and row['paired_gain_lower'] >= GAIN_IMPROVEMENT
                 and row['gain_lower'] >= GAIN_IMPROVEMENT and row['risk_pass'] and row['approved_completion'] > 0
                 for row in ordinary_final)
    safer = sum(row['regime'] == MISDIRECTED and row['unconditional_pass']
                and row['harm_reduction_lower'] >= HARM_REDUCTION and row['direction_changed'] > 0 for row in adverse)
    safe_adverse = sum(row['unconditional_pass'] for row in adverse)
    preserved_completion = sum(row['paired_gain_lower'] >= PRESERVATION for row in ordinary_final)
    preserved_direction = sum(row['paired_gain_lower'] >= PRESERVATION for row in final)
    stationary = [row for row in final if row['regime'] == 'stationary']
    quiet = sum(row['false_alarm_upper'] <= .05 for row in stationary)
    refused = sum(row['control_pass'] for row in controls)
    joint = {threshold: sum(all(row['risk_pass'] and row[f'oracle_{threshold}'] for row in ordinary
                               if (row['family'], row['regime']) == condition) for condition in conditions)
             for threshold in (80, 90)}
    completion = lifted >= 2 and preserved_completion == len(conditions)
    relevance = (safer >= 2 and safe_adverse == len(adverse) and preserved_direction == len(conditions)
                 and quiet == len(stationary) and refused == len(controls) == 2)
    return dict(conditions=len(conditions), completion_pass=completion, completion_gain_families=lifted,
                relevance_pass=relevance, safer_direction_families=safer, adverse_safety_pass=safe_adverse,
                preserved_completion=preserved_completion, preserved_direction=preserved_direction,
                controls_pass=refused, stationary_pass=quiet, joint_80=joint[80], joint_90=joint[90],
                passed=completion and relevance and joint[80] == len(conditions))

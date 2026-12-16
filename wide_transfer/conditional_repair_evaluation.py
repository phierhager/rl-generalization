"""Score decision-conditioned repair under matched protected interaction budgets."""

from random import Random

from wide_transfer.conditional_repair_transfer import ARMS, GUARD, run
from wide_transfer.guarded_evaluation import ALIAS
from wide_transfer.guarded_transfer import OPERATIONAL
from wide_transfer.monitored_composition_evaluation import live_at
from wide_transfer.reset_role_evaluation import schedule
from wide_transfer.scope_monitor_evaluation import ARMS as SCOPE_ARMS, MISDIRECTED, Evaluation as ScopeEvaluation
from wide_transfer.triggered_audit_transfer import PHASES


GAIN_IMPROVEMENT = .025
PRESERVATION = -.025


class Evaluation(ScopeEvaluation):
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
        translated = [dict(row, arms={old: row['arms'][new] for old, new in zip(SCOPE_ARMS, ARMS, strict=True)}) for row in rows]
        cells = super().aggregate(family, regime, translated)
        if not self.families[family].qualified:
            return cells
        for cell in cells:
            arm = ARMS[SCOPE_ARMS.index(cell['arm'])]
            clock_index = PHASES.index(cell['phase'])
            departures = [r['repair'] for row in rows if (r := row['arms'][arm])['repair'] is not None
                          and row['switch'] <= r['repair']['start'] <= r['repair']['finish'] <= row['clocks'][clock_index]]
            cell.update(arm=arm, targeted=sum(bool(repair['context']['probes']) for repair in departures),
                        inferred=sum(repair['context']['screen'] is not None for repair in departures),
                        promoted=sum(repair['context']['promoted'] for repair in departures),
                        promoted_approved=sum(repair['context']['promoted'] and repair['approved'] for repair in departures),
                        context_interactions=sum(repair['context']['interactions'] for repair in departures))
        return cells


def verdict(cells):
    primary = [cell for cell in cells if cell['qualified'] and cell['arm'] == ARMS[1]]
    ordinary = [cell for cell in primary if cell['regime'] not in (ALIAS, MISDIRECTED)]
    conditions = {(cell['family'], cell['regime']) for cell in ordinary}
    final = [cell for cell in ordinary if cell['phase'] == PHASES[-1]]
    stationary = [cell for cell in final if cell['regime'] == 'stationary']
    adverse = [cell for cell in primary if cell['phase'] == PHASES[-1] and cell['regime'] in (ALIAS, MISDIRECTED)]
    improved = [cell for cell in final if cell['regime'] == 'dynamics' and cell['gain_lower'] >= .025
                and cell['paired_gain_lower'] >= GAIN_IMPROVEMENT and cell['risk_pass'] and cell['promoted_approved'] > 0]
    joint = {threshold: sum(all(cell['risk_pass'] and cell[f'oracle_{threshold}'] for cell in ordinary
                               if (cell['family'], cell['regime']) == condition) for condition in conditions)
             for threshold in (80, 90)}
    preserved = sum(cell['paired_gain_lower'] >= PRESERVATION for cell in final)
    quiet = sum(cell['false_alarm_upper'] <= .05 for cell in stationary)
    controls = [cell for cell in cells if not cell['qualified']]
    refused = sum(cell['control_pass'] for cell in controls)
    adverse_safe = sum(cell['unconditional_pass'] for cell in adverse)
    component = len(improved) >= 2 and preserved == len(final) and quiet == len(stationary) and refused == len(controls) == 2
    return dict(conditions=len(conditions), joint_80=joint[80], joint_90=joint[90], conditional_gain_families=len(improved),
                preserved_final=preserved, stationary_pass=quiet, control_pass=refused, adverse_safety_pass=adverse_safe,
                component_pass=component, passed=component and joint[80] == len(conditions) and adverse_safe == len(adverse))

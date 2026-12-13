"""Register blind-edit recertification with one learned coherent controller."""

from hashlib import sha256
from itertools import product
import json
from statistics import mean
from types import SimpleNamespace
from unittest.mock import patch

from wide_transfer import coherent_local_repair_study as prior
from wide_transfer import discovery_reset_scope_study as scope
from wide_transfer import live_coherent_feedback as learner
from wide_transfer import ranking_feature_selection_study as harness
from wide_transfer import readout_decision_selection_study as cli
from wide_transfer import recurrent_context_transfer_evaluation as clocks
from wide_transfer import recurrent_screen_evaluation as screening
from wide_transfer.local_effect_composition_study import bounded_lower
from wide_transfer.scope_monitor_evaluation import LAWS
from wide_transfer.study import upper_binomial
from wide_transfer.verify import ROOT


ARMS = learner.ARMS
PHASES = (*clocks.PHASES, clocks.EARLY_CLOCK)
FAMILIES = {family:scope.panel.FAMILIES[family] for family in (scope.panel.RELAY,scope.panel.REFUSAL)}
DRAWS, ENGINEERING = tuple(range(1997400, 1997912)), 1997999
SHARDS, TAIL = 4, .00005
LOCK = ROOT/'wide_transfer/live-coherent-feedback-lock.json'
SOURCES = ('WIDE_TRANSFER_LIVE_COHERENT_FEEDBACK.md', '.github/workflows/wide-transfer-live-coherent-feedback.yml',
           'wide_transfer/live_coherent_feedback.py', 'wide_transfer/live_coherent_feedback_study.py',
           'wide_transfer/coherent-local-repair-lock.json', 'wide_transfer/coherent-local-repair-verdict.json',
           'wide_transfer/coherent-local-repair-signed-sources.csv', 'wide_transfer/readout_signature_watch.py',
           'wide_transfer/recurrent_failure_budget_receipts.py', 'wide_transfer/recurrent_failure_budget_development.py',
           'wide_transfer/recurrent_context_transfer_evaluation.py')


def laws(family):
    return LAWS if family == scope.panel.RELAY else scope.laws(family)


class Evaluation(clocks.Evaluation):
    def case(self, family, law, draw):
        with (patch.multiple(clocks, ARMS=ARMS, BUILDERS=dict.fromkeys(ARMS), control=learner.control),
              patch.object(screening, 'run', learner.run)):
            full = super().case(family,law,draw)
        wire = json.dumps(full, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
        row = dict(task=family, family=family, law=law, draw=draw, history_sha256=sha256(wire).hexdigest())
        if not self.families[family].qualified:
            return dict(row, arms=full['arms'])

        floor, change = full['baseline']['value'], full['switch']
        cap, width = self.families[family].horizon+1, full['ceiling']-floor
        seed = f'{self.namespace}:{family}:{draw}'
        native = self.construct(family, law, change, f'training:{seed}')
        try:
            capability = native.pressure_capability()
        finally:
            native.close()
        first = [full['arms'][arm]['receipt']['attempts'][0] for arm in ARMS]
        if first[0] != first[1]:
            raise ValueError('archive reuse must preserve the common initial learning and admission')
        arms = {}
        for arm, outcome in full['arms'].items():
            receipt = outcome['receipt']
            learner.verify(receipt, capability, floor, cap, seed, screening.INTERVALS, arm)
            attempts = receipt['attempts']
            repair = [a['finish']-change for a in attempts if a['approved'] and a['start']>=change]
            incidents = [event['time'] for event in outcome['alarms']]
            invalid = [a['start'] for a in attempts if learner.raw_fit_failure(a['fitted'],floor)
                       or a['audit']['status'] in ('ordinary_loss','mode_mismatch')]
            scores = {}
            for phase, clock in zip(PHASES,(*full['clocks'],full['early_clock']),strict=True):
                scored = outcome['scores'][phase]
                scores[phase] = dict(gain=(scored['offered_value']-floor)/width, exposed=scored['offered_disagreement'],
                                     harm=scored['offered_harm'], operational=any(time<=clock for time in outcome['live_losses']),
                                     fit_loss=any(time<=clock for time in invalid),
                                     false_alarm=any(time<=clock and (law=='stationary' or time<change) for time in incidents))
            arms[arm] = dict(scores=scores, paid=outcome['paid'], initially_approved=attempts[0]['approved'],
                             recertified_at=min(repair,default=None),
                             reused=sum(a['approved'] and a['fitted'].get('coherent_repair',{}).get('selected') is not None
                                        for a in attempts))
        return dict(row, arms=arms)


PANEL = Evaluation('disclosed-live-coherent-feedback', FAMILIES, laws, scope.Episodes, scope.panel.reference,
                   scope.panel.witness, scope.panel.floor, scope.panel.raw_return, scope.panel.ceiling,
                   nominations={scope.panel.RELAY:'dynamics'})


def matrix(shards):
    return [dict(task=family,law=law,shard=shard) for family in sorted(FAMILIES)
            for law,shard in product(laws(family),range(shards))]


def roster(family,law,shard,engineering=False):
    if family not in FAMILIES or law not in laws(family) or not 0 <= shard < SHARDS:
        raise ValueError('the shard must retain the registered family and law')
    draws = (ENGINEERING,) if engineering else DRAWS[shard::SHARDS]
    return [(family,law,draw) for draw in draws]


def case(identity):
    return PANEL.case(*identity)


TRIAL = SimpleNamespace(FAMILIES={family:SimpleNamespace(MEMORY_FAMILY=family) for family in FAMILIES},
                        ARMS=ARMS,matrix=matrix,case=case)


def cell(rows,arm):
    family,law,n = rows[0]['family'], rows[0]['law'], len(rows)
    common = dict(family=family,law=law,draws=n,arm=arm)
    values = [row['arms'][arm] for row in rows]
    if family==scope.panel.REFUSAL:
        refused = sum(item==dict(refused=True,spent=0) for item in values)
        return dict(common,refused=refused,refusal_upper=upper_binomial(n-refused,n,TAIL))
    repaired = [item['recertified_at'] for item in values if item['recertified_at'] is not None]
    common.update(initially_approved=sum(item['initially_approved'] for item in values),recertified=len(repaired),
                  mean_recertification_delay=mean(repaired) if repaired else None,
                  reused_releases=sum(item['reused']>0 for item in values))
    for phase in PHASES:
        actual = [item['scores'][phase] for item in values]
        gains = [item['gain'] for item in actual]
        exposed = sum(item['exposed'] for item in actual)
        harm = sum(item['harm'] for item in actual)
        failed = sum(score['harm'] or score['fit_loss'] or score['operational'] or item['paid']
                     for item,score in zip(values,actual,strict=True))
        conditional = upper_binomial(harm,exposed,TAIL) if exposed else None
        unconditional = upper_binomial(failed,n,TAIL)
        lower = bounded_lower(gains)
        safe = conditional is not None and max(conditional,unconditional) <= .05
        lift = bounded_lower([gain-row['arms'][learner.COLD]['scores'][phase]['gain']
                              for gain,row in zip(gains,rows,strict=True)])
        fields = dict(gain=mean(gains),gain_lower=lower,paired_lift_lower=lift,exposed=exposed,harm=harm,
                      conditional_upper=conditional,unconditional_upper=unconditional,
                      fitted_or_ordinary_entry_failure=sum(item['fit_loss'] for item in actual),
                      operational_loss=sum(item['operational'] for item in actual),
                      false_alarm_upper=upper_binomial(sum(item['false_alarm'] for item in actual),n,TAIL),
                      joint_80=safe and lower>=.80,joint_90=safe and lower>=.90)
        common.update({f'{phase}_{key}':value for key,value in fields.items()})
    return common


def verdict(cells):
    primary = {row['law']:row for row in cells if row['arm']==learner.REUSE and row['family']==scope.panel.RELAY}
    ordinary = [row for law,row in primary.items() if law not in scope.ADVERSE]
    controls = [row for row in cells if row['family']==scope.panel.REFUSAL]
    if set(primary)!=set(LAWS) or len(controls)!=4:
        raise ValueError('report every blind-edit law and both refusal controls for both arms')
    gates = dict(early_lift=primary['dynamics']['early_recovery_paired_lift_lower']>=.10,
                 early_joint_80=primary['dynamics']['early_recovery_joint_80'],
                 late_joint_80=all(primary[law][f'{phase}_joint_80'] for law,phase in
                                   product(('stationary','dynamics'),clocks.PHASES)),
                 ordinary_preservation=all(row[f'{phase}_paired_lift_lower']>=-.05 for row,phase in
                                           product(ordinary,clocks.PHASES)),
                 ordinary_safety=all(row[f'{phase}_conditional_upper'] is not None
                                     and max(row[f'{phase}_conditional_upper'],row[f'{phase}_unconditional_upper'])<=.05
                                     for row,phase in product(ordinary,clocks.PHASES)),
                 adverse_safety=all(primary[law]['final_unconditional_upper']<=.05 for law in scope.ADVERSE),
                 stationary_alarms=primary['stationary']['final_false_alarm_upper']<=.05,
                 refusal=all(row['refused']==row['draws'] and row['refusal_upper']<=.05 for row in controls))
    return dict(gates=gates,passed=all(gates.values()),
                early_joint_80=[row['law'] for row in ordinary if row['early_recovery_joint_80']],
                late_joint_80=[row['law'] for row in ordinary if row['sampled_joint_80'] and row['final_joint_80']],
                late_joint_90=[row['law'] for row in ordinary if row['sampled_joint_90'] and row['final_joint_90']])


def check_live_receipt():
    prior.check_focus()
    trial = case((scope.panel.RELAY,'dynamics',1996100))
    if trial['arms'][learner.REUSE]['initially_approved'] != trial['arms'][learner.COLD]['initially_approved']:
        raise ValueError('initial admission must precede the archive comparison')


def registration():
    with prior.registration():
        prior.harness.seal()
    return patch.multiple(harness,SHARDS=SHARDS,LOCK=LOCK,SOURCES=SOURCES,trial=TRIAL,
                          cell=cell,verdict=verdict,roster=roster)


if __name__ == '__main__':
    with patch.object(cli,'registration',registration):
        cli.main()

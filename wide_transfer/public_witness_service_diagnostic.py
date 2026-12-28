"""Test admission and payoff-based repair when the builder receives a feasible policy."""

from itertools import product
from statistics import mean
from types import SimpleNamespace
from unittest.mock import patch

from wide_transfer import live_readout_commitment_external_panel as panel
from wide_transfer import live_readout_commitment_external_tasks as environments
from wide_transfer import local_effect_composition_study as bounds
from wide_transfer import ranking_feature_selection_study as base
from wide_transfer import readout_decision_selection_study as cli
from wide_transfer import recurrent_context_transfer_evaluation as scope
from wide_transfer import recurrent_context_transfer_study as verifier
from wide_transfer import recurrent_screen_evaluation as screen
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.panel import REGIMES
from wide_transfer.study import upper_binomial
from wide_transfer.verify import ROOT


STATIONARY, CURRENT = 'stationary_witness', 'current_witness_after_withdrawal'
ARMS = STATIONARY, CURRENT
PHASES = (*scope.PHASES,scope.EARLY_CLOCK)
TAG = 'diagnostic_public_witness'
NAMESPACE = 'disclosed-public-witness-service'
DRAWS, ENGINEERING = tuple(range(1980100,1980356)), 1980999
SHARDS, TAIL = 4, .0005
LOCK = ROOT/'wide_transfer/public-witness-service-lock.json'
SOURCES = ('WIDE_TRANSFER_PUBLIC_WITNESS_SERVICE_DIAGNOSTIC.md',
           '.github/workflows/wide-transfer-public-witness-service.yml',
           'wide_transfer/public_witness_service_diagnostic.py',
           'wide_transfer/live-readout-commitment-external-lock.json',
           'wide_transfer/recurrent_failure_budget_development.py',
           'wide_transfer/recurrent_failure_budget_receipts.py',
           'wide_transfer/recurrent_pressure_admission_development.py')
EVALUATION = scope.Evaluation(NAMESPACE,panel.FAMILIES,panel.regimes,panel.Episodes,panel.reference,
                              panel.witness,panel.floor,panel.raw_return,panel.ceiling,nominations=panel.NOMINATIONS)
BASE_RUN, BASE_CONTROL = screen.run, scope.control


class ProtectedWitness(environments.Witness):
    def __init__(self, family, law, evidence):
        super().__init__(panel.TASKS[family],law)
        self.evidence = evidence

    def start(self, observation):
        return super().start(observation[0] if self.evidence else observation)

    def advance(self, state, action, observation):
        return super().advance(state,action,observation[0] if self.evidence else observation)


def control(reference, horizon, rules, *, evidence=False):
    if rules and rules[0][0][0]==TAG:
        (_,family,law), _ = rules[0]
        return DeadlineController(ProtectedWitness(family,law,evidence))
    return BASE_CONTROL(reference,horizon,rules,evidence=evidence)


def run(world, reference, seed, floor, score, arm, **kwargs):
    def supply(native, _reference, _capability, _deadline, _seed, _floor, _score):
        law = native.law if arm==CURRENT and native.spent>=native.switch else 'stationary'
        rules = (((TAG,native.family,law),()),)
        return ((0.,TAG,rules),), 'complete', dict(start=native.spent,global_charge=0,scope_charge=0,fit_charge=0)

    return BASE_RUN(world,reference,seed,floor,score,arm,**dict(kwargs,build=supply))


def case(identity):
    family,law,draw = identity
    with (patch.multiple(scope, ARMS=ARMS, BUILDERS=dict.fromkeys(ARMS), control=control),
          patch.object(screen,'run',run), patch.object(verifier,'ARMS',ARMS)):
        row = EVALUATION.case(*identity)
        verifier.validate(EVALUATION,row,identity)
    arms = {}
    for arm,record in row['arms'].items():
        if record['refused']:
            arms[arm] = record
            continue
        baseline = row['baseline']['value']
        width = row['ceiling']-baseline
        attempts = record['receipt']['attempts']
        alarms = [event['time'] for event in record['alarms'] if event['time']>=row['switch']]
        clocks = dict(zip(PHASES,(*row['clocks'],row['early_clock']),strict=True))
        arms[arm] = dict(refused=False, spent=record['spent'], paid=record['paid'],
                         initial_approved=attempts[0]['approved'], audit=attempts[0]['audit']['finish'],
                         alarm=alarms[0]-row['switch'] if alarms else None,
                         repair=next((item['finish']-row['switch'] for item in attempts
                                      if item['approved'] and item['start']>=row['switch']),None),
                         scores={phase:dict(gain=(value['offered_value']-baseline)/width, active=value['active'],
                                            exposed=value['offered_disagreement'], harm=value['offered_harm'],
                                            lost=any(time<=clocks[phase] for time in record['live_losses']))
                                 for phase,value in record['scores'].items()})
    return dict(family=family,task=family,law=law,draw=draw,arms=arms)


def matrix(shards):
    return [dict(task=family,law=law,shard=shard) for family in panel.FAMILIES
            for law,shard in product(panel.regimes(family),range(shards))]


def roster(family, law, shard, engineering=False):
    if family not in panel.FAMILIES or law not in panel.regimes(family) or not 0<=shard<SHARDS:
        raise ValueError('use the frozen diagnostic families, laws, and shard counts')
    draws = (ENGINEERING,) if engineering else DRAWS[shard::SHARDS]
    return [(family,law,draw) for draw in draws]


TRIAL = SimpleNamespace(FAMILIES={family:SimpleNamespace(MEMORY_FAMILY=family) for family in panel.FAMILIES},
                        ARMS=ARMS, case=case, matrix=matrix)


def cell(rows, arm):
    family,law = rows[0]['family'],rows[0]['law']
    values = [row['arms'][arm] for row in rows]
    result = dict(family=family, law=law, arm=arm, draws=len(rows))
    if not panel.FAMILIES[family].qualified:
        refused = sum(item==dict(refused=True,spent=0) for item in values)
        return dict(result,refused=refused,refusal_upper=upper_binomial(len(rows)-refused,len(rows),TAIL))

    result.update(initial_approved=sum(item['initial_approved'] for item in values),
                  mean_initial_audit=mean(item['audit'] for item in values),
                  alarms=sum(item['alarm'] is not None for item in values),
                  recertified=sum(item['repair'] is not None for item in values))
    repair = [item['repair'] for item in values if item['repair'] is not None]
    result['mean_repair_delay'] = mean(repair) if repair else None
    for phase in PHASES:
        scores = [item['scores'][phase] for item in values]
        offers = [score['gain'] for score in scores]
        exposed = sum(score['exposed'] for score in scores)
        harmful = sum(score['harm'] for score in scores)
        conditional = upper_binomial(harmful,exposed,TAIL) if exposed else None
        unconditional = max(upper_binomial(count,len(scores),TAIL) for count in (
            harmful,sum(score['lost'] for score in scores),sum(item['paid'] for item in values)))
        metrics = dict(gain=mean(offers), active=sum(score['active'] for score in scores), exposed=exposed,
                       harm_upper=conditional, unconditional_upper=unconditional)
        for target in (80,90):
            metrics[f'joint_{target}'] = (conditional is not None and max(conditional,unconditional)<=.05
                                         and bounds.bounded_lower([gain-target/100 for gain in offers])>0.)
        result.update({f'{phase}_{key}':value for key,value in metrics.items()})
    return result


def verdict(cells):
    qualified = [row for row in cells if row['arm']==CURRENT and panel.FAMILIES[row['family']].qualified]
    stationary = [row for row in qualified if row['law']=='stationary']
    nominated = [row for row in qualified if panel.NOMINATIONS[row['family']]==row['law']]
    adverse = [row for row in qualified if row['law'] not in REGIMES]
    refusals = [row for row in cells if not panel.FAMILIES[row['family']].qualified]
    if not len(stationary)==len(nominated)==len(panel.NOMINATIONS):
        raise ValueError('verify every family at the baseline and its nominated edit')
    gates = dict(stationary_admission=all(row['final_joint_80'] and row['initial_approved']>=.95*row['draws']
                                         for row in stationary),
                 nominated_late_recovery=all(row['sampled_joint_80'] and row['final_joint_80'] for row in nominated),
                 nominated_early_recovery=all(row['early_recovery_joint_80'] for row in nominated),
                 adverse_unconditional_safety=all(row['final_unconditional_upper']<=.05 for row in adverse),
                 refusal=all(row['refused']==row['draws'] and row['refusal_upper']<=.05 for row in refusals))
    return dict(gates=gates, passed=all(gates.values()),
                stationary_joint_80=[row['family'] for row in stationary if row['final_joint_80']],
                nominated_final_joint_80=[row['family'] for row in nominated if row['final_joint_80']],
                nominated_early_joint_80=[row['family'] for row in nominated if row['early_recovery_joint_80']],
                nominated_final_joint_90=[row['family'] for row in nominated if row['final_joint_90']])


def registration():
    return patch.multiple(base, SHARDS=SHARDS, LOCK=LOCK, SOURCES=SOURCES, trial=TRIAL,
                          cell=cell, verdict=verdict, roster=roster)


if __name__ == '__main__':
    with patch.object(cli,'registration',registration):
        cli.main()

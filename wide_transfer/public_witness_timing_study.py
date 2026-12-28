"""Separate the gain-audit and payoff-monitor effects under matched candidate supply."""

from itertools import product
from types import SimpleNamespace
from unittest.mock import patch

from wide_transfer import public_witness_service_diagnostic as witness
from wide_transfer import ranking_feature_selection_study as harness
from wide_transfer import readout_decision_selection_study as cli
from wide_transfer import readout_signature_watch as signature
from wide_transfer import recurrent_failure_budget_development as lifecycle
from wide_transfer import sequential_readout_entry as sequential
from wide_transfer.local_effect_composition_study import bounded_lower
from wide_transfer.verify import ROOT


FIXED, SEQUENTIAL, PREDICTABLE = 'fixed_audit', 'sequential_audit', 'sequential_audit_predictable_watch'
ARMS = FIXED, SEQUENTIAL, PREDICTABLE
NAMESPACE = 'disclosed-public-witness-timing'
DRAWS, ENGINEERING = tuple(range(1982100,1982356)), 1982999
SHARDS = 4
BASE_CASE, BASE_REQUEST, FIXED_LOOP = witness.case,witness.run,witness.BASE_RUN
VERIFY_SERVICE = witness.verifier.shared.verify
LOCK = ROOT/'wide_transfer/public-witness-timing-lock.json'
SOURCES = ('WIDE_TRANSFER_PUBLIC_WITNESS_TIMING.md', '.github/workflows/wide-transfer-public-witness-timing.yml',
           'wide_transfer/public_witness_timing_study.py', 'wide_transfer/public-witness-service-lock.json',
           'wide_transfer/live-readout-commitment-external-lock.json', 'wide_transfer/sequential_readout_entry.py',
           'wide_transfer/readout_signature_watch.py', 'wide_transfer/predictable_lease_watch.py')
PANEL = witness.scope.Evaluation(NAMESPACE,witness.panel.FAMILIES,witness.panel.regimes,witness.panel.Episodes,
                                 witness.panel.reference,witness.panel.witness,witness.panel.floor,
                                 witness.panel.raw_return,witness.panel.ceiling,nominations=witness.panel.NOMINATIONS)


def run(world, reference, seed, floor, score, arm, **kwargs):
    def loop(*args, **options):
        if arm==FIXED:
            return FIXED_LOOP(*args,**options)
        driver = signature.run if arm==PREDICTABLE else FIXED_LOOP
        with patch.object(lifecycle,'short_admission',sequential.short_admission):
            return driver(*args,**options)

    with patch.object(witness,'BASE_RUN',loop):
        return BASE_REQUEST(world,reference,seed,floor,score,witness.CURRENT,**kwargs)


def verify_receipt(receipt, *args):
    if 'signature_entry' in receipt:
        return signature.verify_receipt(receipt,*args)
    return sequential.validate(VERIFY_SERVICE,receipt,*args)


def case(identity):
    with (patch.multiple(witness,ARMS=ARMS,EVALUATION=PANEL,run=run),
          patch.object(witness.verifier.shared,'verify',verify_receipt)):
        return BASE_CASE(identity)


def laws(family):
    if family not in witness.panel.NOMINATIONS:
        return witness.panel.regimes(family)
    return 'stationary',witness.panel.NOMINATIONS[family],'aliased','misdirected'


def matrix(shards):
    return [dict(task=family,law=law,shard=shard) for family in witness.panel.FAMILIES
            for law,shard in product(laws(family),range(shards))]


def roster(family, law, shard, engineering=False):
    if family not in witness.panel.FAMILIES or law not in laws(family) or not 0<=shard<SHARDS:
        raise ValueError('use the sealed timing diagnostic roster')
    draws = (ENGINEERING,) if engineering else DRAWS[shard::SHARDS]
    return [(family,law,draw) for draw in draws]


TRIAL = SimpleNamespace(FAMILIES=witness.TRIAL.FAMILIES,ARMS=ARMS,case=case,matrix=matrix)


def cell(rows, arm):
    result = witness.cell(rows,arm)
    if result['family'] in witness.panel.NOMINATIONS:
        for reference in (FIXED,SEQUENTIAL):
            paired = [(row['arms'][arm]['scores'][witness.scope.EARLY_CLOCK]['gain']
                       -row['arms'][reference]['scores'][witness.scope.EARLY_CLOCK]['gain']) for row in rows]
            result[f'early_lift_over_{reference}'] = bounded_lower(paired)
    return result


def verdict(cells):
    combined = [row for row in cells if row['arm']==PREDICTABLE and row['family'] in witness.panel.NOMINATIONS]
    nominated = [row for row in combined if witness.panel.NOMINATIONS[row['family']]==row['law']]
    stationary = [row for row in combined if row['law']=='stationary']
    adverse = [row for row in combined if row['law'] in ('aliased','misdirected')]
    refusal = [row for row in cells if row['family'] not in witness.panel.NOMINATIONS]
    if len(nominated)!=len(witness.panel.NOMINATIONS) or len(stationary)!=len(nominated) or len(adverse)!=2*len(nominated):
        raise ValueError('report the complete nominated and adverse timing controls')
    improved = [row['family'] for row in nominated if row[f'early_lift_over_{FIXED}']>=.05]
    gates = dict(early_lift_in_multiple_families=len(improved)>=2,
                 joint_early_80=all(row['early_recovery_joint_80'] for row in nominated),
                 joint_late_80=all(row['sampled_joint_80'] and row['final_joint_80'] for row in nominated),
                 stationary_safety_and_gain=all(row['final_joint_80'] for row in stationary),
                 adverse_safety=all(row['final_unconditional_upper']<=.05 for row in adverse),
                 refusal=all(row['refused']==row['draws'] and row['refusal_upper']<=.05 for row in refusal))
    return dict(passed=all(gates.values()),gates=gates,early_lift=improved,
                early_joint_80=[row['family'] for row in nominated if row['early_recovery_joint_80']],
                early_joint_90=[row['family'] for row in nominated if row['early_recovery_joint_90']])


def registration():
    return patch.multiple(harness,SHARDS=SHARDS,LOCK=LOCK,SOURCES=SOURCES,trial=TRIAL,
                          cell=cell,verdict=verdict,roster=roster)


if __name__ == '__main__':
    with patch.object(cli,'registration',registration):
        cli.main()

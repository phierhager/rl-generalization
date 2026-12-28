"""Compare the original and composed live feedback portfolios on disclosed families."""

from itertools import product
from statistics import mean
from types import SimpleNamespace
from unittest.mock import patch

from wide_transfer import discovery_reset_scope_study as shared
from wide_transfer import policy_support_composition as composition
from wide_transfer import ranking_feature_selection_study as harness
from wide_transfer import readout_decision_selection_study as cli
from wide_transfer import scoped_composed_feedback as learner
from wide_transfer import scoped_feedback_portfolio as original
from wide_transfer.panel import REGIMES
from wide_transfer.study import upper_binomial
from wide_transfer.triggered_audit_panel import raw_return
from wide_transfer.verify import ROOT


OLD, NEW = 'frozen_feedback', 'composed_feedback'
ARMS = OLD, NEW
REFUSAL, LEDGER = composition.REFUSAL, composition.LEDGER
INTERLOCK = composition.base.INTERLOCK
RELAY = shared.panel.RELAY
RESERVOIR = composition.base.discovery.external.RESERVOIR
FAMILIES = {name:(shared.panel if native is shared else native).FAMILIES[name]
            for name,native in composition.FAMILIES.items()}
NOMINATIONS = {family:composition.laws(family)[1] for family,spec in FAMILIES.items() if spec.qualified}
DRAWS, ENGINEERING = tuple(range(2005600, 2006112)), 2006199
SHARDS, TAIL = 4, .00005
LOCK = ROOT/'wide_transfer/live-composed-feedback-lock.json'
SOURCES = ('WIDE_TRANSFER_LIVE_COMPOSED_FEEDBACK.md', '.github/workflows/wide-transfer-live-composed-feedback.yml',
           'wide_transfer/live_composed_feedback_study.py', 'wide_transfer/scoped_composed_feedback.py',
           'wide_transfer/policy-support-composition-lock.json', 'wide_transfer/policy-support-composition-verdict.json',
           'wide_transfer/scoped-feedback-external-lock.json')


def laws(family):
    primary = composition.laws(family)
    return (*primary,'observation') if family in (INTERLOCK,RELAY) else primary


def witness(world, law):
    native = composition.FAMILIES[world.family]
    return (shared.panel if native is shared else native).witness(world,law)


def floor(family, _law):
    return FAMILIES[family].baseline if FAMILIES[family].qualified else None


PANEL = original.Evaluation('disclosed-live-composed-feedback',FAMILIES,laws,composition.base.episodes,
                            composition.base.native_reference,witness,floor,raw_return,composition.base.ceiling,
                            nominations=NOMINATIONS)


def case(identity):
    family, law, draw = identity
    reference = PANEL.case(*identity)
    with learner.configured():
        proposed = PANEL.case(*identity)
    if reference['arms'][original.CONTROL]!=proposed['arms'][original.CONTROL]:
        raise ValueError('a paired composition test must preserve the independent transition control')
    row = dict(task=family,family=family,law=law,draw=draw,arms={OLD:reference['arms'][original.PRIMARY],
                                                                NEW:proposed['arms'][original.PRIMARY]})
    return dict(row,old_history=reference['history_sha256'],new_history=proposed['history_sha256'])


def signature():
    composition.seal()
    return {path:harness.file_hash(ROOT/path) for path in SOURCES}


def seal():
    if harness.read_json(LOCK)!=signature():
        raise ValueError('the prospective live composed feedback comparison changed')
    return harness.file_hash(LOCK)


def matrix(shards=SHARDS):
    seal()
    return [dict(task=family,law=law,shard=shard) for family in sorted(FAMILIES)
            for law,shard in product(laws(family),range(shards))]


def roster(family,law,shard,engineering=False):
    if family not in FAMILIES or law not in laws(family) or not 0<=shard<SHARDS:
        raise ValueError('the recorded outcome needs its registered condition and shard')
    draws = (ENGINEERING,) if engineering else DRAWS[shard::SHARDS]
    return [(family,law,draw) for draw in draws]


def cell(rows, arm):
    family, law = rows[0]['family'],rows[0]['law']
    records = [row['arms'][arm] for row in rows]
    n = len(records)
    if family==REFUSAL:
        zero_spend = sum(row==dict(refused=True,spent=0) for row in records)
        return dict(family=family,law=law,arm=arm,draws=n,refused=zero_spend)
    with patch.object(shared,'CONTROL',OLD):
        result = shared.cell(rows,arm)
    delays = [row['recertification'] for row in records if row['recertification'] is not None]
    return dict(result,mean_recertification_delay=mean(delays) if delays else None,
                coherent_routes=sum(row['branch']=='coherent' for row in records),
                transition_routes=sum(row['branch']=='transition' for row in records),
                final_false_alarm_upper=upper_binomial(sum(row['scores']['final']['false_alarm'] for row in records),n,TAIL))


def verdict(cells):
    primary = [row for row in cells if row['arm']==NEW and row['family']!=REFUSAL]
    ordinary = [row for row in primary if row['law'] in REGIMES]
    adverse = [row for row in primary if row['law'] not in REGIMES]
    phase = [row for row in ordinary if row['family'] in (INTERLOCK,RELAY) and row['law'] in ('stationary','dynamics')]
    early = [row for row in phase if row['law']=='dynamics']
    ledger = [row for row in ordinary if row['family']==LEDGER]
    controls = [row for row in cells if row['family']==REFUSAL]
    gates = dict(phase_joint_80=all(row['sampled_joint_80'] and row['final_joint_80'] for row in phase),
                 early_phase_joint_80=all(row['early_recovery_joint_80'] for row in early),
                 ledger_lift=all(row['final_gain_paired_lower']>=.10 for row in ledger),
                 preservation=all(row['final_gain_paired_lower']>=-.05 for row in ordinary),
                 ordinary_harm=all(row['final_conditional_upper'] is not None and
                                    max(row['final_conditional_upper'],row['final_unconditional_upper'])<=.05 for row in ordinary),
                 adverse_harm=all(row['final_unconditional_upper']<=.05 for row in adverse),
                 stationary_alarms=all(row['final_false_alarm_upper']<=.05 for row in ordinary if row['law']=='stationary'),
                 refusal=all(row['refused']==row['draws'] for row in controls))
    return dict(gates=gates,passed=all(gates.values()),
                late_joint_80=sum(row['sampled_joint_80'] and row['final_joint_80'] for row in ordinary),
                late_joint_90=sum(row['sampled_joint_90'] and row['final_joint_90'] for row in ordinary))


TRIAL = SimpleNamespace(FAMILIES={family:SimpleNamespace(MEMORY_FAMILY=family) for family in FAMILIES},
                        ARMS=ARMS,matrix=matrix,case=case)


def registration():
    return patch.multiple(harness,SHARDS=SHARDS,trial=TRIAL,seal=seal,roster=roster,cell=cell,verdict=verdict)


if __name__=='__main__':
    with patch.object(cli,'registration',registration):
        cli.main()

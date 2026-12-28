"""Compare pressure screening depth on identical terminal-planning proposals."""

from itertools import product
from statistics import mean
from types import SimpleNamespace
from unittest.mock import patch

from wide_transfer import discovery_reset_scope_study as scope
from wide_transfer import ranking_feature_selection_study as harness
from wide_transfer import readout_decision_selection_study as cli
from wide_transfer import revisit_reference_study as scoring
from wide_transfer import terminal_evidence_study as base
from wide_transfer.verify import ROOT


STANDARD, REPEATED = 'standard_pressure', 'repeated_pressure'
ARMS = STANDARD, REPEATED
FAMILIES, REFUSAL, TARGET, SHARDS = base.FAMILIES,base.REFUSAL,base.TARGET,base.SHARDS
DRAWS, ENGINEERING = tuple(range(2011400,2011912)), 2011999
REPEATS = {STANDARD:4,REPEATED:16}
LOCK = ROOT/'wide_transfer/planned-pressure-lock.json'
SOURCES = ('WIDE_TRANSFER_PLANNED_PRESSURE.md', '.github/workflows/wide-transfer-planned-pressure.yml',
           'wide_transfer/planned_pressure_study.py', 'wide_transfer/terminal-evidence-planning-lock.json',
           'wide_transfer/terminal-evidence-planning-verdict.json', 'wide_transfer/sequential_readout_entry.py',
           'wide_transfer/recurrent_pressure_admission_development.py')
laws = base.laws


def case(identity):
    family,law,draw = identity
    seed = f'disclosed-terminal-planning-pressure:{family}:{draw}'
    world = base.episodes(family,law,0,f'{seed}:fit')
    header = dict(task=family,family=family,law=law,draw=draw)
    try:
        cap = world.pressure_capability()
        if cap is None or not world.interface.can_preserve_retreat or not scope.available_scope(cap.catalogue):
            return dict(header,arms={arm:dict(refused=True,charged=world.spent) for arm in ARMS})
        proposals,evidence = base.candidates(world,cap,seed)
        spent = world.spent
    finally:
        world.close()
    plan = proposals[base.LONG]
    rules = (((base.TAG,base.LONG,plan),()),) if plan else ()
    arms = {}
    ordinary = cap.catalogue.ordinary
    for arm in ARMS:
        with (patch.object(base.entry,'restore',base.restore),
              patch.object(base.entry.entry.admission,'RESET_REPEATS',REPEATS[arm])):
            result = base.entry.admit_and_assess(base.SERVICE,family,law,seed,rules,spent)
        audit = result.pop('audit')
        pressure = sum(mode!=ordinary for mode,_,_,_ in audit.get('entry_evidence',()))
        arms[arm] = dict(result,**evidence,status=audit['status'],routes=int(bool(rules)),
                         stress_trials=pressure,admission_charge=result['charged']-spent)
    return dict(header,arms=arms)


def signature():
    base.seal()
    return {name:harness.file_hash(ROOT/name) for name in SOURCES}


def seal():
    if harness.read_json(LOCK)!=signature():
        raise ValueError('pressure comparison changed after registration')
    return harness.file_hash(LOCK)


def matrix(shards=SHARDS):
    seal()
    return [dict(task=family,law=law,shard=shard) for family in sorted(FAMILIES)
            for law,shard in product(laws(family),range(shards))]


def roster(family,law,shard,engineering=False):
    if family not in FAMILIES or law not in laws(family) or not 0<=shard<SHARDS:
        raise ValueError('each outcome needs the registered family, law and shard')
    draws = (ENGINEERING,) if engineering else DRAWS[shard::SHARDS]
    return [(family,law,draw) for draw in draws]


def cell(rows,arm):
    with patch.multiple(scoring,FULL=STANDARD,PARITY=STANDARD,REFUSAL=REFUSAL):
        result = scoring.cell(rows,arm)
    if result['family']==REFUSAL:
        return result
    records = [row['arms'][arm] for row in rows]
    return dict(result,mean_stress_trials=mean(row['stress_trials'] for row in records),
                mean_admission_charge=mean(row['admission_charge'] for row in records),
                pressure_rejections=sum(row['status']=='probe_loss' for row in records))


def verdict(cells):
    primary = [row for row in cells if row['arm']==REPEATED and row['family']!=REFUSAL]
    ordinary = [row for row in primary if row['law'] not in scope.ADVERSE]
    adverse = [row for row in primary if row['law'] in scope.ADVERSE]
    controls = [row for row in cells if row['family']==REFUSAL]
    target = [row for row in ordinary if row['family']==TARGET]
    gates = dict(rail_joint_80=all(row['joint_80'] for row in target),
                 preservation=all(row[f'lift_over_{STANDARD}']>=-.05 for row in ordinary),
                 adverse_clearance=all(row['approved']==0 or row['conditional_upper']<=.05 for row in adverse),
                 harm=all(row['unconditional_upper']<=.05 and
                          (row['conditional_upper'] is None or row['conditional_upper']<=.05) for row in primary),
                 verified_scope=all(row['scope_failures']==0 for row in primary),
                 refusal=all(row['refused']==row['draws'] for row in controls))
    return dict(gates=gates,passed=all(gates.values()))


TRIAL = SimpleNamespace(FAMILIES=base.TRIAL.FAMILIES,ARMS=ARMS,matrix=matrix,case=case)


def registration():
    return patch.multiple(harness,SHARDS=SHARDS,trial=TRIAL,seal=seal,roster=roster,cell=cell,verdict=verdict)


if __name__=='__main__':
    with patch.object(cli,'registration',registration):
        cli.main()

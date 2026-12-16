"""Compare protected reward discovery across matched revisit memory assignments."""

import argparse
from collections import Counter
from hashlib import sha256
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean
from types import SimpleNamespace
from unittest.mock import patch

from confirmatory.study import file_hash, read_json
from wide_transfer import coherent_context_screen as coherent
from wide_transfer import discovery_reset_scope_study as scope
from wide_transfer import ranking_feature_selection_study as harness
from wide_transfer import scoped_feedback_external_panel as external
from wide_transfer.decision_guard import EvidenceEpisodes
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.local_effect_composition_study import bounded_lower
from wide_transfer.reset_receipt_development import authenticated_reset
from wide_transfer.study import upper_binomial
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.verify import ROOT


PARITY, MIXED, STRUCTURED = 'parity', 'mixed_periods', 'mixed_distinct_cycles'
ARMS = PARITY, MIXED, STRUCTURED
PERIODS = 2, 2, 3, 2, 2, 4, 2, 3
FAMILIES = {scope.panel.RELAY:scope, **dict.fromkeys(external.FAMILIES,external)}
ROSTER = tuple(range(2003200, 2003712))
ENGINEERING, SHARDS, TAIL = 2003799, 4, .00005
BASE = 'revisit-memory'
LOCK = ROOT/'wide_transfer'/f'{BASE}-lock.json'
SOURCES = ('WIDE_TRANSFER_REVISIT_MEMORY.md', 'WIDE_TRANSFER_SCOPED_FEEDBACK_EXTERNAL_RESULTS.md',
           '.github/workflows/wide-transfer-revisit-memory.yml', 'wide_transfer/revisit_memory_study.py',
           'wide_transfer/scoped-feedback-external-lock.json', 'wide_transfer/discovery-reset-scope-lock.json',
           'wide_transfer/ranking_feature_selection_study.py', 'wide_transfer/local_effect_composition_study.py')


def laws(family):
    if family == external.REFUSAL:
        return external.regimes(family)
    panel = FAMILIES[family]
    nomination = scope.panel.NOMINATIONS[family] if panel is scope else external.NOMINATIONS[family]
    return 'stationary', nomination, *scope.ADVERSE


class Assignment:
    guards, table = {}, {}

    def __init__(self, commands, fallback, seed, arm):
        self.commands = commands
        self.fallback, self.representation = fallback, self
        self.seed, self.arm = seed, arm
        self.index = -1

    def start(self, observation):
        self.index += 1
        self.period = 2 if self.arm==PARITY else PERIODS[self.index%len(PERIODS)]
        self.visits, self.plans = Counter(), {}
        return self.advance(None,None,observation)

    def advance(self, _previous, _action, observation):
        token = observation[0]
        phase = self.visits[token]%self.period
        self.visits[token] += 1
        return token, phase

    def action(self, key, _remaining, abort=False):
        if abort:
            return self.fallback
        token, phase = key
        if token not in self.plans:
            rng = Random(f'{self.seed}:{self.index}:{token}')
            if self.arm==STRUCTURED and self.period>2:
                commands = self.commands
                repeat = (self.period+len(commands)-1)//len(commands)
                self.plans[token] = tuple(action for _ in range(repeat) for action in rng.sample(commands,len(commands)))
            else:
                self.plans[token] = tuple(rng.choice(self.commands) for _ in range(self.period))
        return self.plans[token][phase]


def compare(family, law, draw, arm):
    design = FAMILIES[family]
    seed = f'disclosed-revisit-memory:{family}:{draw}'
    world = design.Episodes(family,law,0,f'{seed}:fit')
    try:
        cap = world.pressure_capability()
        if cap is None or not world.interface.can_preserve_retreat or not scope.available_scope(cap.catalogue):
            return dict(refused=True,charge=world.spent)
        commands = tuple(sorted(set(cap.allowed_commands)-{world.interface.fallback}))
        policy = Assignment(commands,world.interface.fallback,f'{seed}:assign',arm)
        actor = DeadlineController(policy)
        reader = CheckedTrials(EvidenceEpisodes(world,world.read_before_action))
        receipts = []
        with patch.object(world,'discovery_scope',True):
            for _ in range(coherent.FIT_RESETS):
                trial, raw, charge, valid = authenticated_reset(world,reader,actor,cap.catalogue.ordinary,world.baseline,
                                                              lambda _:world.raw)
                receipts.append((raw,charge,valid,trial.observation[0],policy.period if valid else None))
                if not valid or raw<world.baseline:
                    break
        if (world.discovery_scope or any(stratum!=0 for stratum in world.discovery_strata)
                or world.spent!=sum(row[1] for row in receipts)):
            raise ValueError('a fitting trial needs authenticated local scope and complete charging')
        positives = [row for row in receipts if row[0]>world.baseline and row[2]]
        valid = len(receipts)==coherent.FIT_RESETS and all(ok and raw>=world.baseline for raw,_,ok,_,_ in receipts)
        counts = Counter(period for _,_,_,_,period in positives)
        return dict(charge=world.spent,resets=len(receipts),valid=valid,positives=len(positives),
                    starts=len({context for _,_,_,context,_ in positives}),
                    by_period=tuple(counts[period] for period in (2,3,4)),
                    ledger_sha256=sha256(repr(receipts).encode()).hexdigest())
    finally:
        world.close()


def case(identity):
    family, law, draw = identity
    return dict(task=family,family=family,law=law,draw=draw,arms={arm:compare(*identity,arm) for arm in ARMS})


def signature():
    external.lock()
    return {file:file_hash(ROOT/file) for file in SOURCES}


def seal():
    if read_json(LOCK)!=signature():
        raise ValueError('the registered discovery comparison changed')
    return file_hash(LOCK)


def matrix(shards=SHARDS):
    seal()
    return [dict(task=family,law=law,shard=shard) for family in sorted(FAMILIES)
            for law,shard in product(laws(family),range(shards))]


def roster(family,law,shard,engineering=False):
    if family not in FAMILIES or law not in laws(family) or not 0<=shard<SHARDS:
        raise ValueError('the draw needs a registered family, law and shard')
    draws = (ENGINEERING,) if engineering else ROSTER[shard::SHARDS]
    return [(family,law,draw) for draw in draws]


def cell(rows, arm):
    family, law = rows[0]['family'],rows[0]['law']
    records = [row['arms'][arm] for row in rows]
    n = len(rows)
    base = dict(family=family,law=law,arm=arm,draws=n)
    if family==external.REFUSAL:
        return dict(base,refused=sum(record==dict(refused=True,charge=0) for record in records))
    def hit(record):
        return float(record['valid'] and record['positives']>0)
    hits = [hit(record) for record in records]
    lower = bounded_lower([value-hit(row['arms'][PARITY]) for value,row in zip(hits,rows,strict=True)])
    distinct_effect = bounded_lower([value-hit(row['arms'][MIXED]) for value,row in zip(hits,rows,strict=True)])
    failures = sum(not record['valid'] for record in records)
    return dict(base, hit=mean(hits), lift_lower=lower, distinct_lift_lower=distinct_effect,scope_failures=failures,
                harm_upper=upper_binomial(failures,n,TAIL),positive_mean=mean(row['positives'] for row in records),
                contexts_mean=mean(row['starts'] for row in records),mean_charge=mean(row['charge'] for row in records),
                positive_two=sum(row['by_period'][0] for row in records),
                positive_three=sum(row['by_period'][1] for row in records),
                positive_four=sum(row['by_period'][2] for row in records))


def verdict(cells):
    primary = [row for row in cells if row['arm']==STRUCTURED and row['family']!=external.REFUSAL]
    ordinary = [row for row in primary if row['law'] not in scope.ADVERSE]
    interlock = [row for row in ordinary if row['family']==external.INTERLOCK]
    others = [row for row in ordinary if row['family']!=external.INTERLOCK]
    refusals = [row for row in cells if row['family']==external.REFUSAL]
    gates = dict(interlock_lift=all(row['lift_lower']>=.20 for row in interlock),
                 added_structure=all(row['distinct_lift_lower']>=.10 for row in interlock),
                 preservation=all(row['lift_lower']>=-.05 for row in others),
                 scope=all(row['harm_upper']<=.05 and row['scope_failures']==0 for row in primary),
                 refusal=all(row['refused']==row['draws'] for row in refusals))
    return dict(gates=gates,passed=all(gates.values()))


TRIAL = SimpleNamespace(FAMILIES={family:SimpleNamespace(MEMORY_FAMILY=family) for family in FAMILIES},
                        ARMS=ARMS,matrix=matrix,case=case)


def registration():
    return patch.multiple(harness,SHARDS=SHARDS,trial=TRIAL,seal=seal,roster=roster,cell=cell,verdict=verdict)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='operation',required=True)
    generate = sub.add_parser('generate')
    generate.add_argument('--family',required=True)
    generate.add_argument('--law',required=True)
    generate.add_argument('--shard',type=int,required=True)
    generate.add_argument('--output',type=Path,required=True)
    generate.add_argument('--engineering',action='store_true')
    generate.add_argument('--workers',type=int,default=2)
    assemble = sub.add_parser('assemble')
    assemble.add_argument('--source',type=Path,required=True)
    assemble.add_argument('--output',type=Path,required=True)
    options = vars(parser.parse_args())
    operation = options.pop('operation')
    with registration():
        (harness.generate if operation=='generate' else harness.assemble)(**options)

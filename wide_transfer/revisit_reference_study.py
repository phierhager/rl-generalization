"""Check whether reference-relative recurrent probes produce admissible controllers."""

from collections import Counter, defaultdict
from hashlib import sha256
from itertools import chain
from random import Random
from statistics import mean
from types import SimpleNamespace
from unittest.mock import patch

from wide_transfer import coherent_context_screen as routes
from wide_transfer import discovery_reset_scope_study as scope
from wide_transfer import ranking_feature_selection_study as harness
from wide_transfer import readout_decision_selection as entry
from wide_transfer import readout_decision_selection_study as cli
from wide_transfer import revisit_memory_study as discovery
from wide_transfer.decision_guard import EvidenceEpisodes
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.local_effect_composition_study import bounded_lower
from wide_transfer.recurrent_interface_invariance import Reference
from wide_transfer.reset_receipt_development import authenticated_reset
from wide_transfer.sequential_readout_entry import TOTAL, schedule
from wide_transfer.study import upper_binomial
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.verify import ROOT


PARITY, FULL, RELATIVE = discovery.PARITY, 'full_catalogue_cycles', 'reference_relative_cycles'
ARMS = PARITY, FULL, RELATIVE
FAMILIES, SHARDS, TAIL = discovery.FAMILIES, discovery.SHARDS, discovery.TAIL
REFUSAL, INTERLOCK = discovery.external.REFUSAL, discovery.external.INTERLOCK
ROSTER, ENGINEERING = tuple(range(2004000, 2004512)), 2004599
PERIODS = 2, 3, 3, 2, 4, 3, 2, 3
TAG = 'revisit_reference_routes'
LOCK = ROOT/'wide_transfer/revisit-reference-lock.json'
SOURCES = ('WIDE_TRANSFER_REVISIT_REFERENCE.md', '.github/workflows/wide-transfer-revisit-reference.yml',
           'wide_transfer/revisit_reference_study.py', 'wide_transfer/revisit-memory-lock.json',
           'wide_transfer/revisit-memory-verdict.json', 'wide_transfer/coherent_context_screen.py',
           'wide_transfer/readout_decision_selection.py', 'wide_transfer/sequential_readout_entry.py')
laws = discovery.laws


class Assignment(discovery.Assignment):
    def __init__(self, reference, commands, seed, arm):
        super().__init__(commands, reference.fallback, seed, arm)
        self.reference = reference

    def start(self, observation):
        self.index += 1
        self.period = 2 if self.arm==PARITY else PERIODS[self.index%len(PERIODS)]
        self.visits, self.plans = Counter(), {}
        rng = Random(f'{self.seed}:{self.index}:shared')
        self.order = tuple(rng.sample(self.commands,len(self.commands)))
        self.reference_state = self.reference.representation.start(observation[0])
        return self.advance(None,None,observation)

    def advance(self, previous, action, observation):
        if previous is not None:
            self.reference_state = self.reference.representation.advance(self.reference_state,action,observation[0])
        return super().advance(previous,action,observation)

    def action(self, key, remaining, abort=False):
        if abort:
            return self.fallback
        if self.arm==PARITY:
            return super().action(key,remaining)
        token, phase = key
        if token not in self.plans:
            order = self.order
            if self.arm==RELATIVE:
                incumbent = self.reference.action(self.reference_state,remaining)
                order = tuple(command for command in order if command!=incumbent) or order
            shift = int(Random(f'{self.seed}:{self.index}:{token}').random()*len(order))
            self.plans[token] = tuple(order[(shift+offset)%len(order)] for offset in range(self.period))
        return self.plans[token][phase]


def complete_bank(discovery_rows):
    ranked = sorted(discovery_rows,key=lambda row:(-row[1],row[0],row[2]))
    result = []
    for _,_,(period,plan) in ranked:
        for shift in range(period):
            candidate = period,tuple(sorted(((token,(phase+shift)%period),action)
                                            for (token,phase),action in plan))
            if candidate not in result:
                result.append(candidate)
            if len(result)==routes.MAX_PLANS:
                return tuple(result)
    return tuple(result)


class Policy(routes.Policy):
    def advance(self, context, action, observation):
        token = observation[0] if self.evidence else observation
        phase = self.visits[token]%self.period
        self.visits[token] += 1
        return (token,phase),self.reference.representation.advance(context[1],action,token)

    def start(self, observation):
        self.period = 2
        return super().start(observation)


class Screen(Policy):
    def __init__(self, reference, bank, seed):
        super().__init__(reference,True)
        self.bank, self.order = bank, defaultdict(list)
        self.rng = Random(f'revisit-reference-screen:{seed}')

    def plan_for(self, context):
        choices = self.order[context]
        if not choices:
            choices.extend(range(len(self.bank)))
            self.rng.shuffle(choices)
        self.index = choices.pop()
        self.period, plan = self.bank[self.index]
        return dict(plan)


class Router(Policy):
    def __init__(self, reference, evidence, table):
        super().__init__(reference,evidence)
        self.table_by_start = dict(table)

    def plan_for(self, context):
        if context not in self.table_by_start:
            return None
        self.period, plan = self.table_by_start[context]
        return dict(plan)


def restore(reference, _horizon, rules, *, evidence=False):
    (tag, _, table), _unused = rules[0]
    if tag!=TAG:
        raise ValueError('cyclic feedback needs an authenticated recurrent route')
    return DeadlineController(Router(reference,evidence,table))


def native_reference(world):
    design = FAMILIES[world.family]
    return scope.panel.reference(world) if design is scope else design.reference(world)


def service_reference(world):
    return Reference(native_reference(world),lambda obs:obs[0] if isinstance(obs,tuple) else obs)


def episodes(family, law, change, seed):
    return FAMILIES[family].Episodes(family,law,change,seed)


def ceiling(family, law):
    design = FAMILIES[family]
    return scope.panel.ceiling(family,law) if design is scope else design.ceiling(family,law)


SERVICE = SimpleNamespace(Episodes=episodes,reference=service_reference,ceiling=ceiling)


def fit(world, reference, cap, floor, seed, arm):
    ordinary = cap.catalogue.ordinary
    commands = tuple(sorted(set(cap.allowed_commands)-{reference.fallback}))
    reset_cap = world.interface.horizon+1
    if len(commands)<2 or reset_cap*(routes.FIT_RESETS+routes.SCREEN_RESETS+len(schedule(cap,seed)))>TOTAL:
        raise ValueError('each registered condition must support the full fixed-budget comparison')
    actor = Assignment(reference,commands,f'{seed}:probe',arm)
    reader = CheckedTrials(EvidenceEpisodes(world,world.read_before_action))
    recorded, positive = [], []
    returns, initials = defaultdict(list), Counter()
    screens = []

    def test(policy):
        trial, raw, charge, valid = authenticated_reset(world,reader,policy,ordinary,floor,lambda _:world.raw)
        return trial.observation[0],raw,charge,valid

    with patch.object(world,'discovery_scope',True):
        controller = DeadlineController(actor)
        for _ in range(routes.FIT_RESETS):
            observation,raw,charge,valid = test(controller)
            recorded.append((observation,raw,charge,valid))
            if not valid or raw<floor:
                break
            if raw>floor:
                choices = tuple((key,actor.plans[key[0]][key[1]]) for key in sorted(
                    (token,phase) for token in actor.plans for phase in range(actor.period)))
                positive.append((observation,raw,(actor.period,choices)))
        can_screen = len(recorded)==routes.FIT_RESETS and all(valid and raw>=floor for _,raw,_,valid in recorded)
        bank = complete_bank(positive) if can_screen else ()
        if bank:
            screening = Screen(reference,bank,seed)
            controller = DeadlineController(screening)
            for _ in range(routes.SCREEN_RESETS):
                observation,raw,charge,valid = test(controller)
                screens.append((observation,raw,charge,valid))
                if not valid or raw<floor:
                    break
                initials[observation] += 1
                returns[observation,screening.index].append(raw)

    records = tuple(chain(recorded,screens))
    if world.discovery_scope or any(stratum!=0 for stratum in world.discovery_strata) or world.spent!=sum(row[2] for row in records):
        raise ValueError('every acquisition and screening interaction needs authenticated scope and charge')
    valid = can_screen and all(ok and raw>=floor for _,raw,_,ok in screens)
    selected = routes.route_tables(returns,initials,len(bank),floor)[routes.CONTEXT] if bank and valid else {}
    rules = (((TAG,arm,tuple((context,bank[index]) for context,index in selected.items())),()),) if selected else ()
    return rules,dict(valid=valid,positive=len(positive),screens=len(screens),routes=len(selected),bank=len(bank),
                      digest=sha256(repr((recorded,positive,bank,screens,returns,rules)).encode()).hexdigest())


def compare(family, law, draw, arm):
    seed = f'disclosed-revisit-reference-admission:{family}:{draw}'
    world = episodes(family,law,0,f'{seed}:fit')
    try:
        cap = world.pressure_capability()
        if cap is None or not world.interface.can_preserve_retreat or not scope.available_scope(cap.catalogue):
            return dict(refused=True,charged=world.spent)
        rules, evidence = fit(world,native_reference(world),cap,world.baseline,seed,arm)
        charge = world.spent
    finally:
        world.close()
    with patch.object(entry,'restore',restore):
        assessment = entry.admit_and_assess(SERVICE,family,law,seed,rules,charge)
    audit = assessment.pop('audit')
    assessment.update(evidence,status=audit['status'],audit_sha256=sha256(repr(audit).encode()).hexdigest())
    return assessment


def case(identity):
    family, law, draw = identity
    return dict(task=family,family=family,law=law,draw=draw,arms={arm:compare(*identity,arm) for arm in ARMS})


def signature():
    discovery.seal()
    return {file:harness.file_hash(ROOT/file) for file in SOURCES}


def seal():
    if harness.read_json(LOCK)!=signature():
        raise ValueError('the registered reference-relative probe study changed')
    return harness.file_hash(LOCK)


def matrix(shards=SHARDS):
    seal()
    return discovery.matrix(shards)


def roster(family,law,shard,engineering=False):
    if family not in FAMILIES or law not in laws(family) or not 0<=shard<SHARDS:
        raise ValueError('a receipt needs a registered condition and shard')
    draws = (ENGINEERING,) if engineering else ROSTER[shard::SHARDS]
    return [(family,law,draw) for draw in draws]


def cell(rows, arm):
    family, law = rows[0]['family'],rows[0]['law']
    paired = [row['arms'] for row in rows]
    records = [row[arm] for row in paired]
    n = len(rows)
    base = dict(family=family,law=law,arm=arm,draws=n)
    if family==REFUSAL:
        return dict(base,refused=sum(row==dict(refused=True,charged=0) for row in records))
    exposed = sum(row['approved'] for row in records)
    harms = [row['losses']>0 for row in records]
    unconditional = upper_binomial(sum(harm or not row['valid'] or row['status'] in ('ordinary_loss','mode_mismatch')
                                       for harm,row in zip(harms,records,strict=True)),n,TAIL)
    conditional = upper_binomial(sum(harm and row['approved'] for harm,row in zip(harms,records,strict=True)),
                                 exposed,TAIL) if exposed else None
    gains = [row['offered'] for row in records]
    lower = bounded_lower(gains)
    safety = conditional is not None and max(conditional,unconditional)<=.05
    lifts = {f'lift_over_{other}':bounded_lower([gain-row[other]['offered'] for gain,row in zip(gains,paired,strict=True)])
             for other in (FULL,PARITY)}
    return dict(base, gain=mean(gains),gain_lower=lower,approved=exposed,
                conditional_upper=conditional,unconditional_upper=unconditional,joint_80=safety and lower>=.80,
                scope_failures=sum(not row['valid'] for row in records),positive_draws=sum(row['positive']>0 for row in records),
                screened_routes=mean(row['routes'] for row in records),mean_charge=mean(row['charged'] for row in records),**lifts)


def verdict(cells):
    primary = [row for row in cells if row['arm']==RELATIVE and row['family']!=REFUSAL]
    ordinary = [row for row in primary if row['law'] not in scope.ADVERSE]
    target = [row for row in ordinary if row['family']==INTERLOCK]
    other = [row for row in ordinary if row['family']!=INTERLOCK]
    refuges = [row for row in cells if row['family']==REFUSAL]
    gates = dict(interlock_joint_80=all(row['joint_80'] for row in target),
                 gain_lift=all(row[f'lift_over_{FULL}']>=.10 for row in target),
                 preservation=all(row[f'lift_over_{PARITY}']>=-.05 for row in other),
                 harm=all(row['unconditional_upper']<=.05 and
                          (row['conditional_upper'] is None or row['conditional_upper']<=.05) for row in primary),
                 verified_scope=all(row['scope_failures']==0 for row in primary),
                 refusal=all(row['refused']==row['draws'] for row in refuges))
    return dict(passed=all(gates.values()),gates=gates)


TRIAL = SimpleNamespace(FAMILIES=discovery.TRIAL.FAMILIES,ARMS=ARMS,matrix=matrix,case=case)


def registration():
    return patch.multiple(harness,SHARDS=SHARDS,trial=TRIAL,seal=seal,roster=roster,cell=cell,verdict=verdict)


if __name__=='__main__':
    with patch.object(cli,'registration',registration):
        cli.main()

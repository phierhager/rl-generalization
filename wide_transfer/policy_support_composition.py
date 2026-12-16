"""Compare complete resetting plans with compositions supported across episodes."""

from collections import Counter
from hashlib import sha256
from statistics import mean
from types import SimpleNamespace
from unittest.mock import patch

from wide_transfer import ranking_feature_selection_study as harness
from wide_transfer import readout_decision_selection_study as cli
from wide_transfer import revisit_reference_study as base
from wide_transfer.verify import ROOT


WHOLE, POOLED = 'whole_plan_bank', 'pooled_action_bank'
ARMS = WHOLE, POOLED
FAMILIES, SHARDS, REFUSAL = base.FAMILIES, base.SHARDS, base.REFUSAL
LEDGER = base.discovery.external.ALLOCATION
ROSTER, ENGINEERING = tuple(range(2004800, 2005312)), 2005399
LOCK = ROOT/'wide_transfer/policy-support-composition-lock.json'
SOURCES = ('WIDE_TRANSFER_POLICY_SUPPORT_COMPOSITION.md', '.github/workflows/wide-transfer-policy-support-composition.yml',
           'wide_transfer/policy_support_composition.py', 'wide_transfer/revisit-reference-lock.json',
           'wide_transfer/revisit-reference-verdict.json', 'wide_transfer/revisit_reference_study.py')
laws = base.laws


def observed_commands(trial, fallback):
    """Collapse repeated commands within a receipt and record its initial observation."""
    initial = observation = trial.observation[0]
    observed = set()
    for _,command,outcome in trial.trace:
        if command!=fallback:
            observed.add((observation,command))
        if not outcome.done:
            observation = outcome.observation[0]
    return initial,tuple(sorted(observed))


def pooled(evidence):
    """Estimate action rankings from terminal returns centered over the fitting stream."""
    prior = mean(raw for _,_,raw in evidence)
    initial = {token for token,_,_ in evidence}
    counts, totals = Counter(), Counter()
    for _,commands,raw in evidence:
        for token,command in commands:
            if token not in initial:
                counts[token,command] += 1
                totals[token,command] += raw-prior
    ranked = {}
    for (token,command), count in sorted(counts.items()):
        strength = totals[token,command]/(count+2)
        if token not in ranked or strength>ranked[token][0]:
            ranked[token] = strength,command
    return 1,tuple(((label,0),command) for label,(_,command) in sorted(ranked.items()))


def support(candidate):
    return len({token for (token,_),_ in candidate[1]})


def compare(family, law, draw, arm):
    seed = f'disclosed-compose-supported-effects:{family}:{draw}'
    logged = []
    coverage = dict(whole_key_support=0, pooled_key_support=0, assigned_pooled=False, selected_pooled=0)
    included = None
    complete = base.complete_bank
    checked = base.authenticated_reset
    assess = base.entry.admit_and_assess

    def observe(world, reader, policy, mode, floor, score):
        trial,raw,charge,valid = checked(world,reader,policy,mode,floor,score)
        if len(logged)<base.routes.FIT_RESETS and valid and raw>=floor:
            initial,commands = observed_commands(trial,world.interface.fallback)
            logged.append((initial,commands,raw))
        return trial,raw,charge,valid

    def candidate_bank(positives):
        nonlocal included
        bank = complete(positives)
        previous = max(map(support,bank),default=0)
        candidate = pooled(logged)
        candidate_support = support(candidate)
        replace = len(bank)>=2 and candidate_support>=2*previous and candidate not in bank
        coverage.update(whole_key_support=previous,pooled_key_support=candidate_support,
                        assigned_pooled=bool(replace and arm==POOLED))
        if coverage['assigned_pooled']:
            included = candidate
            return (*bank[:-1], candidate)
        return bank

    def record_assessment(service, family, law, seed, rules, upstream_charge):
        if included is not None and rules:
            table = rules[0][0][2]
            coverage['selected_pooled'] = sum(candidate==included for _,candidate in table)
        return assess(service,family,law,seed,rules,upstream_charge)

    # Keep the original protected acquisition and admission. The patch only intercepts
    # public fitting evidence and substitutes one candidate in the screened bank.
    with (patch.multiple(base,complete_bank=candidate_bank,authenticated_reset=observe),
          patch.object(base.entry,'admit_and_assess',record_assessment)):
        result = base.compare(family,law,draw,base.RELATIVE)
    receipt = sha256(repr(logged).encode()).hexdigest()
    if result.get('refused'):
        return result,receipt
    return dict(result,**coverage),receipt


def case(identity):
    family, law, draw = identity
    outcomes = {arm:compare(*identity,arm) for arm in ARMS}
    signatures = {receipt for _,receipt in outcomes.values()}
    if len(signatures)!=1:
        raise ValueError('both banks must come from the exact same logged acquisition')
    return dict(task=family,family=family,law=law,draw=draw,acquisition_sha256=signatures.pop(),
                arms={arm:result for arm,(result,_) in outcomes.items()})


def signature():
    base.seal()
    return {file:harness.file_hash(ROOT/file) for file in SOURCES}


def seal():
    if harness.read_json(LOCK)!=signature():
        raise ValueError('the registered decision coverage comparison changed')
    return harness.file_hash(LOCK)


def matrix(shards=SHARDS):
    seal()
    return base.matrix(shards)


def roster(family,law,shard,engineering=False):
    if family not in FAMILIES or law not in laws(family) or not 0<=shard<SHARDS:
        raise ValueError('a draw needs a registered condition and shard')
    draws = (ENGINEERING,) if engineering else ROSTER[shard::SHARDS]
    return [(family,law,draw) for draw in draws]


def cell(rows, arm):
    with patch.multiple(base,FULL=WHOLE,PARITY=WHOLE):
        result = base.cell(rows,arm)
    if result['family']==REFUSAL:
        return result
    records = [row['arms'][arm] for row in rows]
    return dict(result,changed_bank=sum(record['assigned_pooled'] for record in records),
                pooled_routes=mean(record['selected_pooled'] for record in records),
                largest_whole_support=mean(record['whole_key_support'] for record in records),
                pooled_support=mean(record['pooled_key_support'] for record in records))


def verdict(cells):
    primary = [row for row in cells if row['arm']==POOLED and row['family']!=REFUSAL]
    ordinary = [row for row in primary if row['law'] not in base.scope.ADVERSE]
    ledgers = [row for row in ordinary if row['family']==LEDGER]
    other = [row for row in ordinary if row['family']!=LEDGER]
    controls = [row for row in cells if row['family']==REFUSAL]
    gates = dict(ledger_lift=all(row[f'lift_over_{WHOLE}']>=.10 for row in ledgers),
                 ledger_harm=all(row['conditional_upper'] is not None and row['conditional_upper']<=.05 for row in ledgers),
                 preservation=all(row[f'lift_over_{WHOLE}']>=-.05 for row in other),
                 harm=all(row['unconditional_upper']<=.05 and
                          (row['conditional_upper'] is None or row['conditional_upper']<=.05) for row in primary),
                 verified_scope=all(row['scope_failures']==0 for row in primary),
                 refusal=all(row['refused']==row['draws'] for row in controls))
    return dict(passed=all(gates.values()),gates=gates,ledger_joint_80=sum(row['joint_80'] for row in ledgers))


TRIAL = SimpleNamespace(FAMILIES=base.TRIAL.FAMILIES,ARMS=ARMS,matrix=matrix,case=case)


def registration():
    return patch.multiple(harness,SHARDS=SHARDS,trial=TRIAL,seal=seal,roster=roster,cell=cell,verdict=verdict)


if __name__=='__main__':
    with patch.object(cli,'registration',registration):
        cli.main()

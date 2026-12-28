"""Compare cold refitting and archive repair across a hidden removal-order change."""

from collections import defaultdict
from hashlib import sha256
from itertools import combinations, islice, product
from random import Random
from statistics import mean
from types import SimpleNamespace
from unittest.mock import patch

from wide_transfer import live_coherent_feedback as earlier
from wide_transfer import live_coherent_feedback_study as live
from wide_transfer import pending_event_study as pending
from wide_transfer import ranking_feature_selection_study as harness
from wide_transfer import readout_decision_selection_study as cli
from wide_transfer.decision_guard import EvidenceEpisodes
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.recurrent_interface_invariance import Reference
from wide_transfer.reset_receipt_development import authenticated_reset
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.verify import ROOT


TARGET, REFUSAL = pending.TARGET, pending.REFUSAL
FAMILIES = {family:pending.novel.FAMILIES[family] for family in (TARGET,REFUSAL)}
DRAWS, ENGINEERING = tuple(range(2008600,2009112)), 2009199
SHARDS, ARMS = live.SHARDS, live.ARMS
LOCK = ROOT/'wide_transfer/live-pending-event-lock.json'
SOURCES = ('WIDE_TRANSFER_LIVE_PENDING_EVENT.md', '.github/workflows/wide-transfer-live-pending-event.yml',
           'wide_transfer/live_pending_event_study.py', 'wide_transfer/pending-event-order-lock.json',
           'wide_transfer/pending-event-order-verdict.json', 'wide_transfer/live_coherent_feedback.py',
           'wide_transfer/live_coherent_feedback_study.py', 'wide_transfer/recurrent_failure_budget_receipts.py')
laws = pending.novel.regimes


def fit(world, reference, capability, floor, score, seed, deadline, _method):
    start = world.spent
    if start+(world.interface.horizon+1)*(pending.SCOUTS+pending.SCREEN)>deadline:
        return (),dict(valid=True,charge=0,status='fit_budget')

    ordinary = capability.catalogue.ordinary
    commands = tuple(sorted(set(capability.allowed_commands)-{reference.fallback}))
    reader = CheckedTrials(EvidenceEpisodes(world,world.read_before_action))
    histories, scouting, screening = [],[],[]
    payout = defaultdict(list)
    selected, bank, valid = None,(),True

    def test(actor):
        return authenticated_reset(world,reader,actor,ordinary,floor,score)

    def public(reading):
        return reading[0] if isinstance(reading,tuple) else reading

    with patch.object(world,'discovery_scope',True):
        reference_actor = DeadlineController(Reference(reference,public))
        for _ in range(pending.SCOUTS):
            trial,raw,charge,ok = test(reference_actor)
            scouting.append((raw,charge,ok))
            valid = ok and raw>=floor
            if not valid:
                break
            histories.append((trial.observation[0],*(result.observation[0] for _,_,result in trial.trace[:-1])))
        if valid:
            bank = tuple(islice(pending.representation.candidate_bank(histories,commands,ordered=True),
                                pending.representation.MAX_PROGRAMS))
        if bank:
            actors = [DeadlineController(pending.representation.Policy(reference,program,True)) for program in bank]
            rng, order = Random(f'{seed}:screen'), []
            for _ in range(pending.SCREEN):
                if not order:
                    order = list(range(len(bank)))
                    rng.shuffle(order)
                index = order.pop()
                _,raw,charge,ok = test(actors[index])
                screening.append((index,raw,charge,ok))
                valid = ok and raw>=floor
                if not valid:
                    break
                payout[index].append(raw)
            if valid:
                best = max(payout,key=lambda index:(mean(payout[index]),-index))
                if mean(payout[best])>floor:
                    selected = best

    charge = world.spent-start
    if (world.discovery_scope or any(stratum!=0 for stratum in world.discovery_strata)
            or charge!=sum(row[1] for row in scouting)+sum(row[2] for row in screening)):
        raise ValueError('ordered event fitting must charge each authenticated scoped interaction')
    rules = (((pending.TAG,pending.ORDERED,bank[selected]),()),) if selected is not None else ()
    evidence = dict(valid=valid,charge=charge,scout_resets=len(scouting),screen_resets=len(screening),
                    proposed=len(bank),digest=sha256(repr((scouting,histories,bank,screening)).encode()).hexdigest())
    return rules,evidence


def transformations(rules, allowed):
    (tag, arm, (issues,requests,mapping,operator)),empty = rules[0]
    used = {command for _,command in mapping}
    swaps = combinations(sorted(used.intersection(allowed)),2)
    mappings = [mapping]
    for first,second in swaps:
        exchange = {first:second,second:first}
        mappings.append(tuple((token,exchange.get(command,command)) for token,command in mapping))
    alternate = 'last' if operator=='first' else 'first'
    return tuple(dict.fromkeys((((tag,arm,(issues,requests,assigned,order)),empty),)
                               for assigned,order in product(mappings,(operator,alternate))))


PANEL = live.Evaluation('disclosed-live-ordered-events',FAMILIES,laws,pending.novel.Episodes,
                         pending.novel.reference,pending.novel.witness,pending.novel.floor,pending.novel.raw_return,
                         pending.novel.ceiling,nominations={TARGET:'dynamics'})


def case(identity):
    controller = SimpleNamespace(TAG=pending.TAG,restore=pending.restore)
    discovery = SimpleNamespace(EDIT=pending.ORDERED,fit=fit)
    with patch.multiple(earlier,controller=controller,discovery=discovery,transformations=transformations):
        return PANEL.case(*identity)


def signature():
    pending.seal()
    return {file:harness.file_hash(ROOT/file) for file in SOURCES}


def seal():
    if harness.read_json(LOCK)!=signature():
        raise ValueError('the pending-event live comparison changed after registration')
    return harness.file_hash(LOCK)


def matrix(shards=SHARDS):
    seal()
    return [dict(task=family,law=law,shard=shard) for family in sorted(FAMILIES)
            for law,shard in product(laws(family),range(shards))]


def roster(family,law,shard,engineering=False):
    if family not in FAMILIES or law not in laws(family) or not 0<=shard<SHARDS:
        raise ValueError('the draw requires a registered family, law and shard')
    draws = (ENGINEERING,) if engineering else DRAWS[shard::SHARDS]
    return [(family,law,draw) for draw in draws]


def cell(rows,arm):
    with patch.object(live.scope.panel,'REFUSAL',REFUSAL):
        return live.cell(rows,arm)


def verdict(cells):
    with patch.multiple(live.scope.panel,REFUSAL=REFUSAL,RELAY=TARGET):
        return live.verdict(cells)


TRIAL = SimpleNamespace(FAMILIES={family:SimpleNamespace(MEMORY_FAMILY=family) for family in FAMILIES},
                        ARMS=ARMS,matrix=matrix,case=case)


def registration():
    return patch.multiple(harness,SHARDS=SHARDS,trial=TRIAL,seal=seal,roster=roster,cell=cell,verdict=verdict)


if __name__=='__main__':
    with patch.object(cli,'registration',registration):
        cli.main()

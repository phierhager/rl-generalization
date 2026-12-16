"""Compare ordered and unordered memory using the same mined event roles."""

from collections import defaultdict
from hashlib import sha256
from itertools import islice, product
from random import Random
from statistics import mean
from types import SimpleNamespace
from unittest.mock import patch

from wide_transfer import composed_feedback_external_panel as novel
from wide_transfer import composed_feedback_external_tasks as tasks
from wide_transfer import discovery_reset_scope_study as scope
from wide_transfer import pending_event_roles as representation
from wide_transfer import ranking_feature_selection_study as harness
from wide_transfer import readout_decision_selection as entry
from wide_transfer import readout_decision_selection_study as cli
from wide_transfer import revisit_reference_study as previous
from wide_transfer.decision_guard import EvidenceEpisodes
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.recurrent_interface_invariance import Reference
from wide_transfer.reset_receipt_development import authenticated_reset
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.verify import ROOT


UNORDERED, ORDERED = 'unordered_pending_set', 'ordered_pending_queue'
ARMS = UNORDERED, ORDERED
REFUSAL, TARGET, RELAY = novel.REFUSAL,tasks.STACK,scope.panel.RELAY
FAMILIES = {**dict.fromkeys(novel.FAMILIES,novel),RELAY:scope}
SCOUTS, SCREEN, SHARDS = 12,96,4
DRAWS, ENGINEERING = tuple(range(2007600,2008112)),2008199
LOCK = ROOT/'wide_transfer/pending-event-order-lock.json'
SOURCES = ('WIDE_TRANSFER_PENDING_EVENT_ORDER.md', '.github/workflows/wide-transfer-pending-event-order.yml',
           'wide_transfer/pending_event_study.py', 'wide_transfer/pending_event_roles.py',
           'wide_transfer/composed-feedback-external-lock.json','wide_transfer/composed-feedback-external-panel-verdict.json',
           'wide_transfer/readout_decision_selection.py','wide_transfer/sequential_readout_entry.py')


def laws(family):
    design = FAMILIES[family]
    if family==REFUSAL:
        return design.regimes(family)
    nomination = scope.panel.NOMINATIONS[family] if design is scope else design.NOMINATIONS[family]
    return 'stationary',nomination,*scope.ADVERSE


def episodes(family, law, switch, seed):
    return FAMILIES[family].Episodes(family,law,switch,seed)


def native_reference(world):
    design = FAMILIES[world.family]
    return scope.panel.reference(world) if design is scope else design.reference(world)


def service_reference(world):
    return Reference(native_reference(world),lambda obs:obs[0] if isinstance(obs,tuple) else obs)


def ceiling(family, law):
    design = FAMILIES[family]
    return scope.panel.ceiling(family,law) if design is scope else design.ceiling(family,law)


SERVICE = SimpleNamespace(Episodes=episodes,reference=service_reference,ceiling=ceiling)
TAG = 'public_pending_events'


def restore(reference, _horizon, rules, *, evidence=False):
    (label,_,program),_empty = rules[0]
    if label!=TAG:
        raise ValueError('the controller needs the registered public event program')
    return DeadlineController(representation.Policy(reference,program,evidence))


def compare(family, law, draw, arm):
    seed = f'disclosed-public-pending-events:{family}:{draw}'
    world = episodes(family,law,0,f'{seed}:fit')
    histories, receipts, screens = [],[],[]
    good, rules, bank = True,(),()
    try:
        cap = world.pressure_capability()
        if cap is None or not world.interface.can_preserve_retreat or not scope.available_scope(cap.catalogue):
            return dict(refused=True,charged=world.spent),None
        floor = world.baseline
        allowed = tuple(sorted(set(cap.allowed_commands)-{world.interface.fallback}))
        reader = CheckedTrials(EvidenceEpisodes(world,world.read_before_action))
        ordinary = cap.catalogue.ordinary
        reference = native_reference(world)

        def test(actor):
            return authenticated_reset(world,reader,actor,ordinary,floor,lambda _:world.raw)

        with patch.object(world,'discovery_scope',True):
            actor = DeadlineController(service_reference(world))
            for _ in range(SCOUTS):
                trial,raw,charge,valid = test(actor)
                receipts.append((raw,charge,valid))
                good = valid and raw>=floor
                if not good:
                    break
                histories.append((trial.observation[0],*(result.observation[0] for _,_,result in trial.trace[:-1])))
            if good:
                bank = tuple(islice(representation.candidate_bank(histories,allowed,ordered=arm==ORDERED),
                                    representation.MAX_PROGRAMS))
            if bank:
                actors = [DeadlineController(representation.Policy(reference,program,True)) for program in bank]
                lottery = Random(f'{seed}:screen')
                outcome_by_candidate, order = defaultdict(list),[]
                for _ in range(SCREEN):
                    if not order:
                        order = list(range(len(bank)))
                        lottery.shuffle(order)
                    index = order.pop()
                    _,raw,charge,valid = test(actors[index])
                    screens.append((index,raw,charge,valid))
                    good = valid and raw>=floor
                    if not good:
                        break
                    outcome_by_candidate[index].append(raw)
                if good:
                    best = max(outcome_by_candidate,key=lambda index:(mean(outcome_by_candidate[index]),-index))
                    if mean(outcome_by_candidate[best])>floor:
                        rules = (((TAG,arm,bank[best]),()),)
        charge = world.spent
        if (world.discovery_scope or any(stratum!=0 for stratum in world.discovery_strata)
                or charge!=sum(r[1] for r in receipts)+sum(r[2] for r in screens)):
            raise ValueError('every public role and policy comparison needs complete local metering')
    finally:
        world.close()

    with patch.object(entry,'restore',restore):
        result = entry.admit_and_assess(SERVICE,family,law,seed,rules,charge)
    audit = result.pop('audit')
    receipt = sha256(repr((histories,receipts)).encode()).hexdigest()
    return dict(result,valid=good,status=audit['status'],positive=sum(raw>floor for _,raw,_,_ in screens),
                routes=int(bool(rules)),bank=len(bank),
                screening_sha256=sha256(repr(screens).encode()).hexdigest()),receipt


def case(identity):
    family,law,draw = identity
    samples = {arm:compare(*identity,arm) for arm in ARMS}
    fingerprints = {fingerprint for _,fingerprint in samples.values()}
    if len(fingerprints)!=1:
        raise ValueError('the two programs must use identical public role evidence')
    return dict(task=family,family=family,law=law,draw=draw,role_evidence=fingerprints.pop(),
                arms={arm:result for arm,(result,_) in samples.items()})


def signature():
    novel.lock()
    return {file:harness.file_hash(ROOT/file) for file in SOURCES}


def seal():
    if harness.read_json(LOCK)!=signature():
        raise ValueError('the ordered memory comparison changed after registration')
    return harness.file_hash(LOCK)


def matrix(shards=SHARDS):
    seal()
    return [dict(task=family,law=law,shard=shard) for family in sorted(FAMILIES)
            for law,shard in product(laws(family),range(shards))]


def roster(family,law,shard,engineering=False):
    if family not in FAMILIES or law not in laws(family) or not 0<=shard<SHARDS:
        raise ValueError('the draw must name a registered family, law and shard')
    draws = (ENGINEERING,) if engineering else DRAWS[shard::SHARDS]
    return [(family,law,draw) for draw in draws]


def cell(rows, arm):
    with patch.multiple(previous,FULL=UNORDERED,PARITY=UNORDERED,REFUSAL=REFUSAL):
        result = previous.cell(rows,arm)
    if result['family']==REFUSAL:
        return result
    return dict(result,candidate_draws=sum(row['arms'][arm]['bank']>0 for row in rows))


def verdict(cells):
    primary = [row for row in cells if row['arm']==ORDERED and row['family']!=REFUSAL]
    ordinary = [row for row in primary if row['law'] not in scope.ADVERSE]
    target = [row for row in ordinary if row['family']==TARGET]
    other = [row for row in ordinary if row['family']!=TARGET]
    refusals = [row for row in cells if row['family']==REFUSAL]
    gates = dict(target_joint_80=all(row['joint_80'] for row in target),
                 ordering_lift=all(row[f'lift_over_{UNORDERED}']>=.25 for row in target),
                 preservation=all(row[f'lift_over_{UNORDERED}']>=-.05 for row in other),
                 harm=all(row['unconditional_upper']<=.05 and
                          (row['conditional_upper'] is None or row['conditional_upper']<=.05) for row in primary),
                 verified_scope=all(row['scope_failures']==0 for row in primary),
                 refusal=all(row['refused']==row['draws'] for row in refusals))
    return dict(gates=gates,passed=all(gates.values()))


TRIAL = SimpleNamespace(FAMILIES={family:SimpleNamespace(MEMORY_FAMILY=family) for family in FAMILIES},
                        ARMS=ARMS,matrix=matrix,case=case)


def registration():
    return patch.multiple(harness,SHARDS=SHARDS,trial=TRIAL,seal=seal,roster=roster,cell=cell,verdict=verdict)


if __name__=='__main__':
    with patch.object(cli,'registration',registration):
        cli.main()

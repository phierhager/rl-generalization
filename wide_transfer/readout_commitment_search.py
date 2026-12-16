"""Compare marginal fitting with complete policy trials for serial commitments."""

from collections import Counter, defaultdict
from itertools import product
from random import Random
from statistics import mean
from unittest.mock import patch

from wide_transfer import acquired_readout_roles as readout
from wide_transfer import compact_readout_development as compact
from wide_transfer import contextual_readout_contrasts as context
from wide_transfer import readout_decision_selection as selection
from wide_transfer import readout_history_proposals as history
from wide_transfer import readout_response_window as window
from wide_transfer import readout_sparse_policy_development as sparse
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.recurrent_failure_budget_development import FIT_CHARGE
from wide_transfer.reset_receipt_development import authenticated_reset


ARMS = 'unconstrained_fit', 'all_commands', 'restricted_commands', 'complete_policies'
SURVEY_RESETS, OWNERSHIP_RESETS, FIT_RESETS = 40, 8, 40
MIN_CUE_VISITS = 4
ORIGINAL_RESTORE = selection.restore


def actor(reference, roles, passive, cues, choose):
    return DeadlineController(sparse.SpreadReplies(reference, roles, passive, (), choose, cues, evidence=True))


def restore(reference, horizon, rules, *, evidence=False):
    with patch.object(compact, 'RequestReadout', sparse.SpreadReplies):
        return ORIGINAL_RESTORE(reference, horizon, rules, evidence=evidence)


def role_assignments(cues, blocks):
    """A cue must have one consistent owner on both protected reset folds."""
    folds = [defaultdict(Counter), defaultdict(Counter)]
    for reset, visits in enumerate(blocks):
        for visit in visits:
            origins = tuple(index for index, readings in enumerate(visit.readings) if readings)
            folds[reset%2][visit.cue][origins] += 1
    owners = {}
    for cue in cues:
        first, second = (fold[cue] for fold in folds)
        if len(first) != 1 or first.keys() != second.keys() or min(first.total(),second.total()) < MIN_CUE_VISITS:
            return {}
        origins, = first
        if len(origins) != 1:
            return {}
        owners[cue] = origins[0]
    return owners


def checked_outcome(world, reader, controller, score):
    ordinary = world.pressure_capability().catalogue.ordinary
    _, value, charged, verified = authenticated_reset(world,reader,controller,ordinary,world.baseline,score)
    return value,charged,verified


def encode(policy, roles, passive):
    compact_rule, *decisions = context.encode(policy,roles,passive,())
    header, sequence = compact_rule
    return (((compact.TAG,*header[1:]),sequence),*decisions)


def policy_bank(owners, roles, choices):
    if not owners or len(choices)!=2 or 2**len(owners)>FIT_RESETS//2:
        return ()
    cues = tuple(sorted(owners))
    if any(len(roles[index].tokens)!=2 for index in owners.values()):
        return ()
    candidates = []
    for orientation in product((0,1),repeat=len(cues)):
        coefficients = {(choices[bit ^ invert],(cue,owner,token)):1.
                        for cue,invert in zip(cues,orientation,strict=True)
                        for owner in (owners[cue],)
                        for bit,token in enumerate(roles[owner].tokens)}
        candidates.append(context.Contrast('pooled',{},coefficients,dict.fromkeys(cues,choices)))
    return tuple(candidates)


def fitted_returns(world, reference, reader, roles, passive, cues, commands, seed, score):
    visits, receipts = [], []
    rng = Random(f'marginal-commitment-assignment:{seed}')
    for _ in range(FIT_RESETS):
        policy = actor(reference,roles,passive,cues,lambda *_:rng.choice(commands))
        raw, charge, verified = checked_outcome(world,reader,policy,score)
        receipts.append((raw,charge,verified))
        if not verified or raw<world.baseline:
            return (),tuple(receipts)
        visits.append((raw,tuple(policy.base.visits)))
    return tuple(visits),tuple(receipts)


def forecast_value(candidate, fitted, visits):
    total = 0.
    for visit in visits:
        chosen = candidate.choose(visit.cue,visit.readings)
        if chosen is not None:
            features = context.features(visit.cue,visit.readings,fitted.alignment)
            total += sum(amount*fitted.coefficients.get((chosen,key),0.) for key,amount in features.items())
    return total


def compare_returns(world, reference, reader, roles, passive, candidates, cues, score, seed):
    receipts = []
    measured = [[] for _ in candidates]
    rng = Random(f'whole-commitment-policy-assignment:{seed}')
    while len(receipts) < FIT_RESETS:
        order = list(range(len(candidates)))
        rng.shuffle(order)
        for index in order[:FIT_RESETS-len(receipts)]:
            policy = actor(reference,roles,passive,cues,candidates[index].choose)
            raw,charge,verified = checked_outcome(world,reader,policy,score)
            receipts.append((index,raw,charge,verified))
            if not verified or raw<world.baseline:
                return None,tuple(receipts)
            measured[index].append(raw)
    return max(range(len(candidates)),key=lambda index:mean(measured[index])),tuple(receipts)


def propose(world, reference, seed, method, *, deadline=FIT_CHARGE, score=None):
    if method not in ARMS:
        raise ValueError(f'unknown commitment search method {method!r}')
    passive = ()
    start = world.spent
    payout = score if score is not None else lambda _:world.raw
    cap = world.pressure_capability()
    horizon = world.interface.horizon+1
    max_resets = compact.REF+SURVEY_RESETS+3*readout.ABLATION_RESETS+OWNERSHIP_RESETS+FIT_RESETS
    if start+max_resets*horizon>deadline:
        return (),dict(status='fit_budget')

    def discover(traces, observed, commands, minimum_effect):
        nonlocal passive
        passive = tuple(sorted(observed))
        return window.window_roles(traces,observed,commands,minimum_effect)

    discovery = []
    with (patch.multiple(compact,shared_roles=discover,SHARED=SURVEY_RESETS),
          patch.object(history,'validate_producers',sparse.validate_producers),
          patch.object(readout,'FIT_RESETS',0)):
        _, evidence = compact.propose(world,reference,seed,resegment=True,method='scoped',score=payout,
                                     record=lambda *receipt:discovery.append(receipt))
    roles,cues = evidence.get('roles',()),evidence.get('cues',())
    proof = dict(status=evidence['status'], sources=len(roles), discovery=tuple(discovery))
    if evidence['status']!='complete':
        return (),proof

    reader = selection.checked_trials(world)
    blocks,scope = [],[]
    for _ in range(OWNERSHIP_RESETS):
        probe = actor(reference,roles,passive,cues,lambda *_:cap.substitute)
        raw,charge,verified = checked_outcome(world,reader,probe,payout)
        scope.append((raw,charge,verified))
        if not verified or raw<world.baseline:
            return (),dict(proof,status='ownership_loss',ownership=tuple(scope))
        blocks.append(tuple(probe.base.visits))
    owners = role_assignments(cues,blocks)
    commands = tuple(action for action in cap.allowed_commands if action!=reference.fallback)
    unavailable = {cap.substitute, *(role.command for role in roles)}
    choices = tuple(sorted(set(commands)-unavailable))
    candidates = policy_bank(owners,roles,choices)
    proof.update(ownership=tuple(scope), owners=tuple(sorted(owners.items())), candidates=len(candidates))
    if method=='complete_policies' and candidates:
        chosen,receipts = compare_returns(world,reference,reader,roles,passive,candidates,cues,payout,seed)
        rules = encode(candidates[chosen],roles,passive) if chosen is not None else ()
        okay = chosen is not None
    else:
        selected = choices if method=='restricted_commands' and candidates else commands
        examples,observations = fitted_returns(world,reference,reader,roles,passive,cues,selected,seed,payout)
        receipts = tuple((None,*observation) for observation in observations)
        okay = bool(examples)
        rules = ()
        if okay:
            fitted = context.fit(examples,roles,mode='pooled')
            if candidates and method!='unconstrained_fit':
                visits = tuple(item for block in blocks for item in block)
                chosen = max(range(len(candidates)),key=lambda index:forecast_value(candidates[index],fitted,visits))
                rules = encode(candidates[chosen],roles,passive)
            else:
                rules = encode(fitted,roles,passive) if fitted.decisions else ()
    if world.spent-start != sum(charge for _,charge,_ in (*discovery,*scope))+sum(
            charge for _,_,charge,_ in receipts):
        raise ValueError('every protected fit and selection interaction must be charged')
    return rules,dict(proof,status='complete' if okay else 'fit_loss',receipts=receipts)

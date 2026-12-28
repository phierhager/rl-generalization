"""Integrate reference-relative construction with current-law live admission."""

from collections import Counter, defaultdict
from contextlib import ExitStack, contextmanager
from hashlib import sha256
from itertools import combinations
from unittest.mock import patch

from wide_transfer import policy_support_composition as composition
from wide_transfer import revisit_reference_study as reference
from wide_transfer import scoped_feedback_portfolio as base
from wide_transfer.decision_guard import EvidenceEpisodes
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.reset_receipt_development import authenticated_reset
from wide_transfer.transport_learner import CheckedTrials


def representation(ledger, floor):
    if any(not valid or raw<floor for raw,_,valid,_,_ in ledger):
        return None
    starts = {label for _,_,_,label,_ in ledger}
    eligible = len(ledger)==base.SCOUT_RESETS and 1<=len(starts)<=base.MAX_CONTEXTS
    sparse = sum(raw>floor for raw,_,_,_,_ in ledger)<=1
    return 'coherent' if eligible and sparse else 'transition'


def fit(world, reference_policy, capability, floor, score, seed, deadline, _arm):
    start, episode_cap = world.spent,world.interface.horizon+1
    ruleset = base.coherent
    if start+episode_cap*(ruleset.FIT_RESETS+ruleset.SCREEN_RESETS)>deadline:
        return (),dict(valid=True,charge=0,status='fit_budget')
    ordinary = capability.catalogue.ordinary
    commands = tuple(sorted(set(capability.allowed_commands)-{reference_policy.fallback}))
    reader = CheckedTrials(EvidenceEpisodes(world,world.read_before_action))
    actor = reference.Assignment(reference_policy,commands,f'{seed}:probe',reference.RELATIVE)
    recorded, acquisition, positive = [], [], []
    returns, initials, screens = defaultdict(list), Counter(), []

    def probe(policy):
        trial, raw, charge, valid = authenticated_reset(world,reader,policy,ordinary,floor,score)
        return trial,raw,charge,valid

    with patch.object(world,'discovery_scope',True):
        collector = DeadlineController(actor)
        for _ in range(ruleset.FIT_RESETS):
            trial,raw,charge,valid = probe(collector)
            initial = trial.observation[0]
            recorded.append((initial,raw,charge,valid))
            if not valid or raw<floor:
                break
            acquisition.append((*composition.observed_commands(trial,world.interface.fallback),raw))
            if raw>floor:
                plan = tuple(((token,phase),command) for token in sorted(actor.plans)
                             for phase,command in enumerate(actor.plans[token]))
                positive.append((initial,raw,(actor.period,plan)))
        can_screen = len(acquisition)==ruleset.FIT_RESETS
        bank = reference.complete_bank(positive) if can_screen else ()
        if len(bank)>=2:
            candidate = composition.pooled(acquisition)
            if candidate not in bank and composition.support(candidate)>=2*max(map(composition.support,bank)):
                bank = (*bank[:-1],candidate)
        if bank:
            screen = reference.Screen(reference_policy,bank,seed)
            controller = DeadlineController(screen)
            for _ in range(ruleset.SCREEN_RESETS):
                trial,raw,charge,valid = probe(controller)
                initial = trial.observation[0]
                screens.append((initial,raw,charge,valid))
                if not valid or raw<floor:
                    break
                initials[initial] += 1
                returns[initial,screen.index].append(raw)

    charge = world.spent-start
    if (world.discovery_scope or any(stratum!=0 for stratum in world.discovery_strata)
            or charge!=sum(row[2] for row in (*recorded,*screens))):
        raise ValueError('a live fitting attempt needs complete marginal charges and local scope')
    valid = can_screen and all(ok and raw>=floor for _,raw,_,ok in screens)
    selected = ruleset.route_tables(returns,initials,len(bank),floor)[ruleset.CONTEXT] if bank and valid else {}
    table = tuple((context,bank[index]) for context,index in selected.items())
    rules = (((ruleset.TAG,reference.RELATIVE,table),()),) if table else ()
    evidence = dict(valid=valid,charge=charge,positive=len(positive),routed=len(selected),
                    screen_trials=len(screens),fitting_trials=len(recorded),
                    fitting_sha256=sha256(repr((recorded,positive,screens,returns,rules)).encode()).hexdigest())
    return rules,evidence


def restore(reference_policy, horizon, rules, *, evidence=False):
    (tag, arm, table), empty = rules[0]
    if tag!=base.coherent.TAG:
        raise ValueError('the live route must carry the authenticated sparse tag')
    return reference.restore(reference_policy,horizon,(((reference.TAG,arm,table),empty),),evidence=evidence)


def transformations(rules, allowed):
    (tag, arm, table), empty = rules[0]
    present = {command for _,(_,plan) in table for _,command in plan}
    result = [rules]
    for first,second in combinations(sorted(present.intersection(allowed)),2):
        exchange = {first:second,second:first}
        updated = tuple((label,(period,tuple((key,exchange.get(command,command)) for key,command in plan)))
                        for label,(period,plan) in table)
        result.append((((tag,arm,updated),empty),))
    for shift in (1,-1):
        updated = tuple((label,(period,tuple(sorted(((token,(phase+shift)%period),command)
                                                   for (token,phase),command in plan))))
                        for label,(period,plan) in table)
        result.append((((tag,arm,updated),empty),))
    return tuple(dict.fromkeys(result))


@contextmanager
def configured():
    with ExitStack() as stack:
        stack.enter_context(patch.object(base,'representation',representation))
        stack.enter_context(patch.object(base.coherent,'restore',restore))
        stack.enter_context(patch.object(base.focused,'fit',fit))
        stack.enter_context(patch.object(base.archive,'transformations',transformations))
        yield

"""Select coherent feedback from complete trials in observable start contexts."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations
from random import Random
from statistics import mean
from unittest.mock import patch

from wide_transfer import coherent_discovery_development as pilot
from wide_transfer import discovery_reset_scope_study as scope
from wide_transfer.decision_guard import EvidenceEpisodes
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.reset_receipt_development import authenticated_reset
from wide_transfer.transport_learner import CheckedTrials


TAG = 'coherent_start_context'
POOLED, CONTEXT = 'pooled_screen', 'context_screen'
ARMS = POOLED, CONTEXT
FIT_RESETS, SCREEN_RESETS, MAX_PLANS = 112, 96, 12


@dataclass(frozen=True)
class Discovery:
    context: int
    payoff: float
    plan: tuple


def transpositions(plan, commands):
    table = dict(plan)
    for first, second in combinations(commands, 2):
        exchange = {first:second, second:first}
        yield tuple((key, exchange.get(action, action)) for key, action in plan)
    for token in sorted({token for token, _ in table}):
        first, second = (table.get((token, phase)) for phase in (0, 1))
        if first is not None and second is not None and first != second:
            exchange = {first:second, second:first}
            yield tuple((key, exchange.get(action, action) if key[0] == token else action) for key, action in plan)


def plan_bank(discovery, commands):
    if not discovery:
        return ()
    ranked = sorted(discovery, key=lambda row: (-row.payoff, -len(row.plan), row.context, row.plan))
    anchor = ranked[0].plan
    sources = (anchor, *transpositions(anchor, commands), *(row.plan for row in ranked))
    return tuple(dict.fromkeys(sources))[:MAX_PLANS]


class Policy:
    guards, table = {}, {}

    def __init__(self, reference, evidence):
        self.reference, self.fallback, self.evidence = reference, reference.fallback, evidence
        self.representation = self

    def plan_for(self, _context):
        raise NotImplementedError

    def start(self, observation):
        token = observation[0] if self.evidence else observation
        self.visits, self.start_context = Counter({token:1}), token
        self.plan = self.plan_for(token)
        return (token, 0), self.reference.representation.start(token)

    def advance(self, context, action, observation):
        token = observation[0] if self.evidence else observation
        phase = self.visits[token] % 2
        self.visits[token] += 1
        return (token, phase), self.reference.representation.advance(context[1], action, token)

    def action(self, context, remaining, abort=False):
        if abort or self.plan is None:
            return self.fallback
        key, reference = context
        return self.plan[key] if key in self.plan else self.reference.action(reference, remaining)


class Screen(Policy):
    def __init__(self, reference, bank, seed):
        super().__init__(reference, True)
        self.bank = tuple(dict(plan) for plan in bank)
        self.by_context = defaultdict(list)
        self.rng = Random(f'coherent-screen:{seed}')

    def plan_for(self, context):
        order = self.by_context[context]
        if not order:
            order.extend(range(len(self.bank)))
            self.rng.shuffle(order)
        self.index = order.pop()
        return self.bank[self.index]


class Router(Policy):
    def __init__(self, reference, evidence, routes):
        super().__init__(reference, evidence)
        self.routes = {label:dict(plan) for label, plan in routes}

    def plan_for(self, context):
        return self.routes.get(context)


def restore(reference, _horizon, rules, *, evidence=False):
    (tag, _arm, routes), _empty = rules[0]
    if tag != TAG:
        raise ValueError('a coherent policy needs an authenticated route table')
    return DeadlineController(Router(reference, evidence, routes))


def route_tables(rewards, initial_counts, size, floor):
    means = {key:mean(values) for key, values in rewards.items()}
    pooled = [sum(frequency*(means.get((context, index), floor)-floor)
                  for context, frequency in initial_counts.items()) for index in range(size)]
    common = max(range(size), key=pooled.__getitem__)
    routes = {POOLED:{}, CONTEXT:{}}
    for context in sorted(initial_counts):
        if pooled[common] > 0.:
            routes[POOLED][context] = common
        best = max(range(size), key=lambda index: (means.get((context,index), floor),
                   len(rewards.get((context,index), ())), -index))
        if means.get((context,best), floor) > floor:
            routes[CONTEXT][context] = best
    return routes


def fit(world, reference, capability, floor, score, seed, deadline):
    """Share the bank and every screen trial between the two selection rules."""
    result = dict(valid=True, charge=0, positive=0, fit_resets=0, screen_resets=0, bank=0, contexts=0)
    empty = dict.fromkeys(ARMS, ())
    if not scope.available_scope(capability.catalogue):
        return empty, dict(result, valid=False, status='scope_unavailable')
    reader = CheckedTrials(EvidenceEpisodes(world, world.read_before_action))
    ordinary = capability.catalogue.ordinary
    commands = tuple(sorted(set(capability.allowed_commands)-{reference.fallback}))
    start, cap = world.spent, world.interface.horizon+1
    if start+cap*(FIT_RESETS+SCREEN_RESETS) > deadline or len(commands) < 2:
        return empty, dict(result, status='fit_budget')

    discover = pilot.AssignedOnVisit(commands, reference.fallback, f'coherent-discovery:{seed}', pilot.PHASED)
    actor = DeadlineController(discover)
    found, receipts = [], []
    with patch.object(world, 'discovery_scope', True):
        for _ in range(FIT_RESETS):
            trial, raw, charge, valid = authenticated_reset(world, reader, actor, ordinary, floor, score)
            receipts.append((raw, charge, valid))
            if not valid or raw < floor:
                break
            if raw > floor:
                found.append(Discovery(trial.observation[0], raw, tuple(sorted(discover.assignment.items()))))
        ready = len(receipts) == FIT_RESETS and all(valid and raw >= floor for raw, _, valid in receipts)
        bank = plan_bank(found, commands) if ready else ()
        rewards, counts, screens = defaultdict(list), Counter(), []
        if bank:
            screen = Screen(reference, bank, seed)
            actor = DeadlineController(screen)
            for _ in range(SCREEN_RESETS):
                trial, raw, charge, valid = authenticated_reset(world, reader, actor, ordinary, floor, score)
                screens.append((trial.observation[0], screen.index if valid else None, raw, charge, valid))
                if not valid or raw < floor:
                    break
                context = trial.observation[0]
                if context != screen.start_context:
                    raise ValueError('a screening payout must keep the authenticated initial context')
                counts[context] += 1
                rewards[context, screen.index].append(raw)

    valid = ready and all(valid and raw >= floor for _, _, raw, _, valid in screens)
    charge = world.spent-start
    if charge != sum(used for _, used, _ in receipts)+sum(used for _, _, _, used, _ in screens):
        raise ValueError('coherent discovery and context screening must charge each reset')
    routes = route_tables(rewards, counts, len(bank), floor) if bank and valid else dict.fromkeys(ARMS, {})
    rules = {arm:(((TAG, arm, tuple((label, bank[index]) for label, index in route.items())), ()),) if route else ()
             for arm, route in routes.items()}
    result.update(valid=valid, status='complete' if valid else 'unsafe_or_invalid', charge=charge, positive=len(found),
                  fit_resets=len(receipts), screen_resets=len(screens), bank=len(bank), contexts=len(counts),
                  route_counts={arm:len(route) for arm, route in routes.items()},
                  tested_context_mass={arm:sum(counts[label] for label in route if (label,route[label]) in rewards)
                                       for arm, route in routes.items()},
                  ledger_sha256=sha256(repr((receipts, found, bank, screens)).encode()).hexdigest())
    return rules, result

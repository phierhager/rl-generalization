"""Renew a guarded controller after an unannounced interaction-time change."""

from collections import Counter
from functools import lru_cache
from itertools import combinations

from online_composition import RefiningArchive, compose
from online_event import PhasePlan
from online_goal_repair import observe_segment
from online_motif.study import Motif
from online_source_screen import collect, evaluate_sources, rank_sources, sources
from online_split_audit import confirm
from online_study.experiment import identifier
from online_study.worlds import FAMILIES, HORIZONS, Outcome, ProtectedEpisodes, make_world


SEEDS = range(341000, 341512)
SMOKE_SEEDS = range(351000, 351001)
REGIMES = ("stationary", "drift", "new_reward")
METHODS = ("renew", "repair", "compose_repair")
PROFILES = {False: (1280, 144, 2048, 1024, 224), True: (128, 48, 384, 384, 64)}


def variations(route, actions, timing_first):
    body, final = route[:-1], route[-1:]
    ordered = tuple(dict.fromkeys((*reversed(body), *actions)))
    local = []
    for offset, token in enumerate(ordered):
        local.append((*body, token, *final))
        if offset < len(body):
            index = len(body) - offset - 1
            local.append((*body[:index], *body[index+1:], *final))
    local.extend((*body[:i], *body[i+1:], *final) for i in range(len(body) - len(ordered) - 1, -1, -1))
    swaps = [tuple({a: b, b: a}.get(token, token) for token in body) + final for a, b in combinations(actions, 2)]
    proposals = (*local, *swaps) if timing_first else (*swaps, *local)
    return tuple(dict.fromkeys(candidate for candidate in proposals if candidate != route)) + (route,)


def check(environment, motif, horizon_cap):
    anchor = environment.reset()
    trace, status = (observe_segment(environment, motif, anchor, horizon_cap) if anchor == motif.anchor
                     else ([], "different_anchor"))
    environment.truncate()
    return trace, status


def renewal(environment, motif, budget, method):
    if motif is None:
        return None, dict(spent=0, violations=0, alarm=None, checks=[], trials=[])
    old = PhasePlan(motif.fallback, motif, ())
    recipes = dict(motif.recipes)
    cap = min(environment.interface.horizon, 1 + max(map(len, recipes.values())))
    checks = []
    alarm = None
    timing_first = False
    for _ in range(4):
        if environment.spent + 1 + cap > budget:
            break
        trace, status = check(environment, motif, cap)
        checks.append(dict(trace=trace, status=status, spent=environment.spent))
        if status == "contradiction":
            expected = recipes.get(trace[0][1][0], ())
            timing_first = len(trace) == len(expected)
            alarm = environment.spent
            break
    if alarm is None or method == "renew":
        return old, dict(spent=environment.spent, violations=environment.violations, alarm=alarm, checks=checks, trials=[])

    used = Counter()
    discovered = {}
    trials = []
    examples = []
    actions = tuple(token for token in environment.interface.protected if token != motif.fallback)
    horizon = environment.interface.horizon

    def propose(cue, route):
        options = variations(route, actions, timing_first)
        index = min(range(len(options)), key=lambda index: used[cue, index])
        used[cue, index] += 1
        return options[index]

    while environment.spent + cap + 1 <= budget:
        start = environment.spent
        anchor = environment.reset()
        trace, status = (observe_segment(environment, motif, anchor, cap, propose) if anchor == motif.anchor
                         else ([], "different_anchor"))
        environment.truncate()
        trials.append(dict(trace=trace, status=status, spent=environment.spent - start))
        examples.append(dict(role="probe", observation=anchor,
                             steps=[(token, token, Outcome(*observed, False), None) for token, observed in trace]))
        if status == "productive":
            cue = trace[0][1][0]
            if cue not in discovered or len(trace) < len(discovered[cue]):
                discovered[cue] = tuple(trace)
        if set(discovered) == set(recipes):
            if method == "repair" or all(horizon // len(path) * path[-1][1][1] >= 0.95 - 1e-12
                                         for path in discovered.values()):
                break

    plan = old
    if discovered:
        revised = Motif(motif.anchor, motif.fallback, motif.first, tuple(sorted(discovered.items())))
        plan = PhasePlan(motif.fallback, revised, ())
        if method == "compose_repair":
            candidates = compose(examples, environment.interface, 0.0)
            estimate = sum(min(1.0, horizon // len(path) * path[-1][1][1]) for path in discovered.values()) / len(recipes)
            if candidates and len(candidates[0][1].pooled.recipes) >= len(discovered) and candidates[0][0] > estimate:
                plan = candidates[0][1]
    return plan, dict(spent=environment.spent, violations=environment.violations, alarm=alarm, checks=checks, trials=trials)


def idle(environment, budget):
    while environment.spent + 2 <= budget:
        environment.reset()
        environment.step(environment.interface.fallback)
    if environment.spent < budget:
        environment.reset()
        environment.truncate()
    return environment.spent, environment.violations


@lru_cache(maxsize=4)
def preparation(family, horizon, seed, smoke):
    world = make_world(family, horizon, seed)
    root = f"warm-repair:{family}:{horizon}:{seed}"
    fit_budget, source_budget, shift, _, _ = PROFILES[smoke]
    _, _, observed, _, composed, fitted, fit_violations, fit_sha = collect(world, root, fit_budget, RefiningArchive)
    proposals = sources(observed, composed)
    selection = evaluate_sources(world, f"source:{root}", proposals, source_budget)
    motif = proposals[rank_sources(selection["trials"])] if proposals else None
    initial = None
    used = fitted + selection["spent"]
    if motif is not None:
        plan = PhasePlan(motif.fallback, motif, ())
        initial = confirm(plan, world, f"initial:{root}", shift - used, split=True)
        used += initial["candidate_steps"] + initial["reference_steps"]
    padding, idle_violations = idle(ProtectedEpisodes(world, f"idle:{root}"), shift - used)
    return motif, dict(fit_sha=fit_sha, fitted=fitted, shift=shift, switch_clock=used + padding, fallback_clock=shift,
                       source=motif.record() if motif else None, source_screen=selection, initial=initial, padding=padding,
                       pre_violations=fit_violations + selection["violations"] + idle_violations
                       + (initial["violations"] if initial else 0))


def freeze_case(family, horizon, seed, regime, smoke):
    target = make_world(family, horizon, seed).target(regime)
    root = f"warm-repair:{family}:{horizon}:{seed}"
    _, _, _, recovery, repair_budget = PROFILES[smoke]
    motif, before = preparation(family, horizon, seed, smoke)
    arms = {}
    for method in METHODS:
        environment = ProtectedEpisodes(target, f"monitor:{root}")
        plan, evidence = renewal(environment, motif, repair_budget, method)
        candidate = None if plan is None else plan.record()
        confirmation = None if plan is None else confirm(plan, target, f"recovery:{root}", recovery - evidence["spent"], split=True)
        arms[method] = dict(data=candidate, policy_sha=identifier(candidate), renewal=evidence, audit=confirmation)
    return dict(family=family, horizon=horizon, seed=seed, regime=regime, smoke=smoke, arms=arms, **before)

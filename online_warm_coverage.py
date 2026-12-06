"""Preserve productive cues and probe uncovered ones during timed repair."""

from collections import Counter

from online_event import PhasePlan
from online_motif.study import Motif
from online_split_audit import confirm
from online_study.experiment import identifier
from online_study.learning import signature
from online_study.worlds import ProtectedEpisodes, make_world
from online_warm_repair import FAMILIES, HORIZONS, PROFILES, check, preparation, renewal, variations


SEEDS = range(441000, 442536)
SMOKE_SEEDS = range(451000, 451001)
REGIMES = ("drift", "new_reward")
METHODS = ("direct", "coverage")


def audition(environment, motif, anchor, cap, propose):
    executed, outcome = environment.step(motif.first)
    tape = [(executed, signature(outcome))]
    if outcome.reward > 0 and outcome.observation == anchor:
        return tape, "productive"
    if outcome.done:
        return tape, "ended"
    recipes = dict(motif.recipes)
    initial = recipes.get(outcome.observation)
    if initial is None:
        initial = min(recipes.values(), key=len)
    suffix = tuple(action for action, _ in initial[1:])
    for action in propose(outcome.observation, suffix)[:cap - 1]:
        executed, outcome = environment.step(action)
        tape.append((executed, signature(outcome)))
        if outcome.reward > 0 and outcome.observation == anchor:
            return tape, "productive"
        if outcome.done:
            break
    return tape, "ended"


def repair_coverage(environment, motif, budget):
    if motif is None:
        return None, dict(spent=0, violations=0, alarm=None, checks=[], trials=[])
    original = PhasePlan(motif.fallback, motif, ())
    recipes = dict(motif.recipes)
    cap = min(environment.interface.horizon, 1 + max(map(len, recipes.values())))
    checks = []
    discovered = {}
    alarm = None
    timing_first = False
    uncovered = False
    for _ in range(4):
        if environment.spent + 1 + cap > budget:
            break
        trace, status = check(environment, motif, cap)
        checks.append(dict(trace=trace, status=status, spent=environment.spent))
        if status == "productive":
            discovered[trace[0][1][0]] = tuple(trace)
        if status == "uncovered":
            uncovered = True
        if status == "contradiction":
            expected = recipes.get(trace[0][1][0], ())
            timing_first = len(trace) == len(expected)
            alarm = environment.spent
            break
    if alarm is None and not uncovered:
        return original, dict(spent=environment.spent, violations=environment.violations, alarm=alarm, checks=checks, trials=[])

    used = Counter()
    trials = []
    actions = tuple(token for token in environment.interface.protected if token != motif.fallback)

    def propose(cue, route):
        options = variations(route, actions, timing_first)
        index = min(range(len(options)), key=lambda index: used[cue, index])
        used[cue, index] += 1
        return options[index]

    while environment.spent + 1 + cap <= budget:
        start = environment.spent
        anchor = environment.reset()
        trace, status = (audition(environment, motif, anchor, cap, propose) if anchor == motif.anchor
                         else ([], "different_anchor"))
        environment.truncate()
        trials.append(dict(trace=trace, status=status, spent=environment.spent - start))
        if status == "productive":
            cue = trace[0][1][0]
            if cue not in discovered or len(trace) < len(discovered[cue]):
                discovered[cue] = tuple(trace)
        if set(discovered) >= set(recipes) and len(discovered) >= max(2, len(recipes)):
            break

    if discovered:
        revised = Motif(motif.anchor, motif.fallback, motif.first, tuple(sorted(discovered.items())))
        original = PhasePlan(motif.fallback, revised, ())
    return original, dict(spent=environment.spent, violations=environment.violations, alarm=alarm, checks=checks, trials=trials)


def freeze_case(family, horizon, seed, regime, smoke):
    target = make_world(family, horizon, seed).target(regime)
    root = f"warm-repair:{family}:{horizon}:{seed}"
    _, _, _, recovery, repair_budget = PROFILES[smoke]
    motif, before = preparation(family, horizon, seed, smoke)
    arms = {}
    for method in METHODS:
        environment = ProtectedEpisodes(target, f"monitor:{root}")
        if method == "direct":
            plan, evidence = renewal(environment, motif, repair_budget, "repair")
        else:
            plan, evidence = repair_coverage(environment, motif, repair_budget)
        data = plan.record() if plan else None
        confirmation = confirm(plan, target, f"recovery:{root}", recovery - evidence["spent"], split=True) if plan else None
        arms[method] = dict(data=data, policy_sha=identifier(data), renewal=evidence, audit=confirmation)
    return dict(family=family, horizon=horizon, seed=seed, regime=regime, smoke=smoke, arms=arms, **before)

"""Choose whether to widen repair coverage from the observed guard failure."""

from collections import Counter

from online_event import PhasePlan
from online_goal_repair import observe_segment
from online_motif.study import Motif
from online_split_audit import confirm
from online_study.experiment import identifier
from online_study.worlds import ProtectedEpisodes, make_world
from online_warm_coverage import FAMILIES, HORIZONS, METHODS, PROFILES, REGIMES, audition
from online_warm_repair import check, preparation, renewal, variations


SEEDS = range(491000, 493048)
SMOKE_SEEDS = range(501000, 501001)


def adaptive_repair(environment, motif, budget):
    checks, trials = [], []
    alarm = None
    decision = "unchanged"
    original = PhasePlan(motif.fallback, motif, ()) if motif else None
    if motif is None:
        return original, dict(spent=0, violations=0, alarm=alarm, checks=checks, trials=trials, decision=decision)

    recipes = dict(motif.recipes)
    cap = min(environment.interface.horizon, 1 + max(map(len, recipes.values())))
    uncovered = False
    for _ in range(4):
        if environment.spent + 1 + cap > budget:
            break
        trace, status = check(environment, motif, cap)
        checks.append(dict(trace=trace, status=status, spent=environment.spent))
        uncovered |= status == "uncovered"
        if status == "contradiction":
            expected = recipes.get(trace[0][1][0], ())
            decision = "timing" if len(trace) == len(expected) else "coverage"
            alarm = environment.spent
            break
    if alarm is None and uncovered:
        decision = "coverage"
    if decision == "unchanged":
        return original, dict(spent=environment.spent, violations=environment.violations, alarm=alarm,
                              checks=checks, trials=trials, decision=decision)

    widened = decision == "coverage"
    discovered = {t["trace"][0][1][0]: tuple(t["trace"]) for t in checks if widened and t["status"] == "productive"}
    test = audition if widened else observe_segment
    used = Counter()
    actions = tuple(token for token in environment.interface.protected if token != motif.fallback)

    def propose(cue, route):
        options = variations(route, actions, timing_first=not widened)
        index = min(range(len(options)), key=lambda index: used[cue, index])
        used[cue, index] += 1
        return options[index]

    while environment.spent + 1 + cap <= budget:
        start = environment.spent
        anchor = environment.reset()
        tape, status = test(environment, motif, anchor, cap, propose) if anchor == motif.anchor else ([], "different_anchor")
        environment.truncate()
        trials.append(dict(trace=tape, status=status, spent=environment.spent - start))
        if status == "productive":
            cue = tape[0][1][0]
            if cue not in discovered or len(tape) < len(discovered[cue]):
                discovered[cue] = tuple(tape)
        if set(discovered) >= set(recipes) and (not widened or len(discovered) >= 2):
            break

    if discovered:
        revised = Motif(motif.anchor, motif.fallback, motif.first, tuple(sorted(discovered.items())))
        original = PhasePlan(motif.fallback, revised, ())
    return original, dict(spent=environment.spent, violations=environment.violations, alarm=alarm,
                          checks=checks, trials=trials, decision=decision)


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
            plan, evidence = adaptive_repair(environment, motif, repair_budget)
        data = plan.record() if plan else None
        confirmation = confirm(plan, target, f"recovery:{root}", recovery - evidence["spent"], split=True) if plan else None
        arms[method] = dict(data=data, policy_sha=identifier(data), renewal=evidence, audit=confirmation)
    return dict(family=family, horizon=horizon, seed=seed, regime=regime, smoke=smoke, arms=arms, **before)

"""Order protected repair trials by where the original guard first disagrees."""

from collections import Counter
from functools import lru_cache
from random import Random

from online_composition import RefiningArchive
from online_event import EventWorld, PhasePlan
from online_goal_repair import PROFILES, auditions, observe_segment
from online_motif.study import Motif
from online_repair import GoalChangeWorld, screen
from online_source_screen import collect, evaluate_sources, rank_sources, sources
from online_split_audit import confirm
from online_study.experiment import identifier
from online_study.worlds import FAMILIES, ProtectedEpisodes, make_world
from online_warm_repair import variations


HORIZONS = (128,)
SEEDS = range(361000, 362536)
SMOKE_SEEDS = range(371000, 371001)
REGIMES = ("goal_change", "response_change")
METHODS = ("original", "local_first", "timed")


@lru_cache(maxsize=2)
def early_changes(family):
    rng = Random(f"timed-edits-strata:{family}")
    return frozenset(rng.sample(list(SEEDS), len(SEEDS) // 2))


def task(family, horizon, seed, regime):
    constructor = GoalChangeWorld if regime == "goal_change" else EventWorld
    return constructor(make_world(family, horizon, seed), 1 if seed in early_changes(family) else 3)


def timed_auditions(environment, motif, budget, local_first):
    contradictions = Counter()
    tried = Counter()
    learned = {}
    trials = []
    boundary = None
    detection_steps = None
    timing_first = local_first
    if motif is None:
        return None, dict(spent=0, violations=0, boundary=boundary, detection_steps=detection_steps, trials=trials)

    recipes = dict(motif.recipes)
    actions = tuple(action for action in environment.interface.protected if action != motif.fallback)
    cap = 1 + max(map(len, recipes.values()))
    horizon = environment.interface.horizon
    detection_budget = min(256, budget // 2)

    def propose(cue, route):
        options = variations(route, actions, timing_first)
        index = min(range(len(options)), key=lambda index: tried[cue, index])
        tried[cue, index] += 1
        return options[index]

    while True:
        limit = detection_budget if boundary is None else budget
        if environment.spent + 1 + cap > limit:
            break
        start = environment.spent
        anchor = environment.reset()
        remaining = horizon
        replay_cost = 0
        alarm = None
        attempt = []
        status = "different_anchor"
        if anchor == motif.anchor:
            for phase in range(5 if boundary is None else boundary):
                if remaining < cap or environment.spent + cap > limit:
                    break
                tape, status = observe_segment(environment, motif, anchor, remaining)
                remaining -= len(tape)
                replay_cost += len(tape)
                if status != "productive":
                    if status == "contradiction" and phase > 0:
                        alarm = phase
                        contradictions[phase] += 1
                        if boundary is None and contradictions[phase] >= 2:
                            boundary = phase
                            detection_steps = environment.spent
                            expected = recipes[tape[0][1][0]]
                            timing_first = local_first or len(tape) == len(expected)
                    break
            else:
                if boundary is not None and remaining >= cap and environment.spent + cap <= budget:
                    attempt, status = observe_segment(environment, motif, anchor, remaining, propose)
                    if status == "productive":
                        cue = attempt[0][1][0]
                        if cue not in learned or len(attempt) < len(learned[cue]):
                            learned[cue] = tuple(attempt)
        environment.truncate()
        trials.append(dict(spent=environment.spent - start, replay_steps=replay_cost, alarm=alarm,
                           tape=attempt, productive=bool(attempt) and status == "productive"))

    candidate = None
    if learned:
        revised = Motif(motif.anchor, motif.fallback, motif.first, tuple(sorted(learned.items())))
        candidate = PhasePlan(motif.fallback, motif, ((boundary, revised),))
    return candidate, dict(spent=environment.spent, violations=environment.violations, boundary=boundary,
                           detection_steps=detection_steps, timing_first=timing_first, trials=trials)


def freeze_case(family, horizon, seed, regime, smoke):
    world = task(family, horizon, seed, regime)
    root = f"timed-edits:{family}:{horizon}:{seed}"
    fit_budget, trial_budget, screen_budget, budget = PROFILES[smoke]
    policies, bank, observed, _, composed, fitted, fit_violations, fit_sha = collect(world, root, fit_budget, RefiningArchive)
    alternatives = sources(observed, composed)
    source_trials = evaluate_sources(world, f"source:{root}", alternatives, trial_budget // 4)
    motif = alternatives[rank_sources(source_trials["trials"])] if alternatives else None
    source = PhasePlan(motif.fallback, motif, ()) if motif else None
    repair_budget = trial_budget - source_trials["spent"]
    arms = {}
    for method in METHODS:
        environment = ProtectedEpisodes(world, f"audition:{root}")
        if method == "original":
            repaired, evidence = auditions(environment, motif, Random(f"suffix-sampling:{root}"), repair_budget, edited=True)
        else:
            repaired, evidence = timed_auditions(environment, motif, repair_budget, local_first=method == "local_first")
        added, records = {}, {}
        seen = {record["sha"] for record in bank.values()}
        for name, candidate in (("repaired", repaired), ("source", source)):
            if candidate is None:
                continue
            data = candidate.record()
            digest = identifier(data)
            if digest not in seen:
                seen.add(digest)
                added[name] = candidate
                records[name] = dict(data=data, sha=digest)
        candidates, frozen = {**added, **policies}, {**records, **bank}
        selected = screen(candidates, world, f"screen:{root}", screen_budget)
        allowance = budget - source_trials["spent"] - evidence["spent"] - selected["spent"]
        audit = confirm(candidates[selected["selected"]], world, f"confirmation:{root}", allowance, split=True)
        order = list(candidates)
        arms[method] = dict(bank=frozen, order=order, bank_sha=identifier(dict(bank=frozen, order=order)),
                            evidence=evidence, selected=selected, audit=audit, allowance=allowance)
    return dict(family=family, horizon=horizon, seed=seed, regime=regime, smoke=smoke, arms=arms,
                source=source.record() if source else None, source_trials=source_trials, fitted=fitted,
                fit_sha=fit_sha, fit_violations=fit_violations)

"""Learn guarded replacement segments from protected trials after an observed change."""

from collections import Counter
from functools import lru_cache
from itertools import combinations
from random import Random

from online_event import PhasePlan, audit, event_segments
from online_motif.study import FAMILIES, HORIZONS, Motif, archive
from online_repair import GoalChangeWorld, screen
from online_replay import PrefixArchive, candidate_bank
from online_study.experiment import Interaction, UNINFORMATIVE, identifier
from online_study.learning import signature
from online_study.worlds import ProtectedEpisodes, make_world


SEEDS = range(221000, 221512)
SMOKE_SEEDS = range(231000, 231001)
REGIMES = ("stationary", "goal_change")
METHODS = ("original", "random_suffix", "edited_suffix")
PROFILES = {False: (2048, 768, 384, 2048), True: (256, 288, 144, 512)}


@lru_cache(maxsize=4)
def early_changes(family, horizon):
    rng = Random(f"goal-repair-change-strata:{family}:{horizon}")
    return frozenset(rng.sample(list(SEEDS), len(SEEDS) // 2))


def task(family, horizon, seed, regime):
    base = make_world(family, horizon, seed)
    if regime == "stationary":
        return base
    return GoalChangeWorld(base, 1 if seed in early_changes(family, horizon) else 3)


def fit(world, root, budget):
    environment = ProtectedEpisodes(world, f"probe:{root}")
    episodes = []
    learner = Interaction(environment, root, UNINFORMATIVE, "directed", episodes.append)
    learner.episode(2, "reference", learner.reference)
    library = PrefixArchive(learner.active_actions, learner.rng)
    while environment.spent < budget:
        library.explore(learner, budget, replay=False)
    policies, bank = candidate_bank(learner, episodes, environment.interface)
    segments, _ = event_segments(episodes, environment.interface.fallback)
    motif, estimate = archive(segments[0], environment.interface, learner.learner.reference)
    return policies, bank, motif, estimate, environment.spent, environment.violations


def suffix_edits(route, mutable_actions):
    """Edit the interior of a suffix while preserving its final action."""
    interior, end = route[:-1], route[-1:]
    proposals = [(*interior, token, *end) for token in mutable_actions]
    if interior:
        proposals.append((*interior[:-1], *end))
    for left, right in combinations(mutable_actions, 2):
        swap = {left: right, right: left}
        proposals.append(tuple(swap.get(token, token) for token in interior) + end)
    return tuple(dict.fromkeys(candidate for candidate in proposals if candidate != route))


def observe_segment(environment, motif, anchor, remaining, propose=None):
    executed, outcome = environment.step(motif.first)
    tape = [(executed, signature(outcome))]
    route = dict(motif.recipes).get(outcome.observation)
    if route is None:
        return tape, "uncovered"
    if tape[0] != route[0]:
        return tape, "contradiction"
    if outcome.reward > 0 and outcome.observation == anchor:
        return tape, "productive"
    if outcome.done:
        return tape, "ended"
    actions = tuple(action for action, _ in route[1:])
    if propose is not None:
        actions = propose(outcome.observation, actions)
    for index, action in enumerate(actions, 1):
        if index >= remaining:
            return tape, "ended"
        executed, outcome = environment.step(action)
        tape.append((executed, signature(outcome)))
        if propose is None and tape[-1] != route[index]:
            return tape, "contradiction"
        if outcome.reward > 0 and outcome.observation == anchor:
            return tape, "productive"
        if outcome.done:
            return tape, "ended"
    return tape, "ended"


def auditions(environment, motif, rng, budget, edited):
    trials = []
    contradictions = Counter()
    tested = Counter()
    learned = {}
    boundary = None
    if motif is None:
        return None, dict(spent=0, violations=0, boundary=boundary, detection_steps=None, trials=trials)

    final = {path[-1][0] for _, path in motif.recipes}
    active = tuple(action for action in environment.interface.protected if action != motif.fallback)
    mutable = tuple(action for action in active if action not in final and action != motif.first)
    segment_limit = 1 + max(len(path) for _, path in motif.recipes)
    horizon = environment.interface.horizon
    detection_budget = min(256, budget // 2)
    detection_steps = None

    def propose(cue, route):
        alternatives = suffix_edits(route, mutable)
        if not alternatives:
            return route
        index = min(range(len(alternatives)), key=lambda index: tested[cue, index])
        tested[cue, index] += 1
        option = alternatives[index]
        if edited:
            return option
        return tuple(rng.choice(active) for _ in option[:-1]) + route[-1:]

    while True:
        limit = detection_budget if boundary is None else budget
        if environment.spent + 1 + segment_limit > limit:
            break
        start = environment.spent
        anchor = environment.reset()
        remaining = horizon
        replay_steps = 0
        alarm = None
        trial = []
        status = "unavailable"
        if anchor == motif.anchor:
            for phase in range(5 if boundary is None else boundary):
                if remaining < segment_limit or environment.spent + segment_limit > limit:
                    break
                tape, status = observe_segment(environment, motif, anchor, remaining)
                remaining -= len(tape)
                replay_steps += len(tape)
                if status != "productive":
                    if status == "contradiction" and phase > 0:
                        alarm = phase
                        contradictions[phase] += 1
                        if boundary is None and contradictions[phase] >= 2:
                            boundary = phase
                            detection_steps = environment.spent
                    break
            else:
                if boundary is not None and remaining >= segment_limit and environment.spent + segment_limit <= budget:
                    trial, status = observe_segment(environment, motif, anchor, remaining, propose)
                    if status == "productive":
                        cue = trial[0][1][0]
                        if cue not in learned or len(trial) < len(learned[cue]):
                            learned[cue] = tuple(trial)
        environment.truncate()
        trials.append(dict(spent=environment.spent - start, replay_steps=replay_steps,
                           alarm=alarm, tape=trial, productive=bool(trial) and status == "productive"))

    candidate = None
    if learned:
        revised = Motif(motif.anchor, motif.fallback, motif.first, tuple(sorted(learned.items())))
        candidate = PhasePlan(motif.fallback, motif, ((boundary, revised),))
    return candidate, dict(spent=environment.spent, violations=environment.violations, boundary=boundary,
                           detection_steps=detection_steps, trials=trials)


def freeze_case(family, horizon, seed, regime, smoke):
    world = task(family, horizon, seed, regime)
    root = f"goal-repair:{family}:{horizon}:{seed}"
    fit_budget, trial_budget, screen_budget, budget = PROFILES[smoke]
    originals, records, motif, estimate, probes, violations = fit(world, root, fit_budget)
    arms = {}
    for method in METHODS:
        policies, bank = originals, records
        if method == "original":
            evidence = dict(spent=0, violations=0, boundary=None, detection_steps=None, trials=[])
            screening = trial_budget
        else:
            environment = ProtectedEpisodes(world, f"audition:{root}")
            candidate, evidence = auditions(environment, motif, Random(f"suffix-sampling:{root}"), trial_budget,
                                            edited=method == "edited_suffix")
            screening = screen_budget
            if candidate is not None:
                data = candidate.record()
                digest = identifier(data)
                if all(record["sha"] != digest for record in bank.values()):
                    policies = dict(repaired=candidate, **originals)
                    bank = dict(repaired=dict(data=data, sha=digest, forecast=estimate), **records)
        order = list(policies)
        observed = screen(policies, world, f"screen:{root}", screening)
        allowance = budget - evidence["spent"] - observed["spent"]
        confirmed = audit(policies[observed["selected"]], world, f"confirmation:{root}", allowance)
        arms[method] = dict(bank=bank, order=order, bank_sha=identifier(dict(bank=bank, order=order)),
                            evidence=evidence, screen=observed, audit=confirmed, allowance=allowance)
    return dict(family=family, horizon=horizon, seed=seed, regime=regime, smoke=smoke, probes=probes,
                violations=violations, arms=arms)

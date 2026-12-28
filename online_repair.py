"""Propose small edits to productive subplans and test them under protected resets."""

from functools import cached_property, lru_cache
from itertools import combinations
from random import Random
from statistics import mean

from online_event import EventWorld, PhasePlan, audit, event_segments, execute
from online_motif.study import FAMILIES, HORIZONS, Motif, archive
from online_replay import PrefixArchive, candidate_bank
from online_study.experiment import Interaction, UNINFORMATIVE, identifier
from online_study.worlds import ProtectedEpisodes, make_world


SEEDS = range(161000, 161256)
SMOKE_SEEDS = range(171000, 171001)
REGIMES = ("stationary", "response_change", "goal_change")
METHODS = ("original", "expanded_full", "expanded_progress")


class GoalChangeWorld(EventWorld):
    @cached_property
    def shifted(self):
        return self.base.target("new_reward")


@lru_cache(maxsize=4)
def early_changes(family, horizon):
    rng = Random(f"repair-change-strata:{family}:{horizon}")
    return frozenset(rng.sample(list(SEEDS), len(SEEDS) // 2))


def task(family, horizon, seed, regime):
    base = make_world(family, horizon, seed)
    if regime == "stationary":
        return base
    boundary = 1 if seed in early_changes(family, horizon) else 3
    world = GoalChangeWorld if regime == "goal_change" else EventWorld
    return world(base, boundary)


def repaired_candidates(motif, actions):
    if motif is None:
        return
    retained = {motif.first, *(path[-1][0] for _, path in motif.recipes)}
    for a, b in combinations(sorted(set(actions) - retained), 2):
        swap = {a: b, b: a}
        paths = tuple((cue, tuple((swap.get(action, action), observed) for action, observed in path))
                      for cue, path in motif.recipes)
        edited = Motif(motif.anchor, motif.fallback, motif.first, paths)
        if edited == motif:
            continue
        for boundary in range(1, 5):
            name = f"swap-{a}-{b}-after-{boundary}"
            yield name, PhasePlan(motif.fallback, motif, ((boundary, edited),))


def fit(world, root, budget):
    environment = ProtectedEpisodes(world, f"probe:{root}")
    episodes = []
    learner = Interaction(environment, root, UNINFORMATIVE, "directed", episodes.append)
    learner.episode(2, "reference", learner.reference)
    library = PrefixArchive(learner.active_actions, learner.rng)
    while environment.spent < budget:
        library.explore(learner, budget, replay=False)
    policies, bank = candidate_bank(learner, episodes, world.interface)
    original = list(policies)
    segments, _ = event_segments(episodes, world.interface.fallback)
    motif, estimate = archive(segments[0], world.interface, learner.learner.reference)
    seen = {record["sha"] for record in bank.values()}
    for name, candidate in repaired_candidates(motif, learner.active_actions):
        data = candidate.record()
        digest = identifier(data)
        if digest in seen:
            continue
        seen.add(digest)
        policies[name] = candidate
        bank[name] = dict(data=data, sha=digest, forecast=estimate)
    return policies, bank, original, environment.spent, environment.violations


def screen(policies, world, seed, budget, delivery_limit=None):
    environment = ProtectedEpisodes(world, seed)
    horizon = environment.interface.horizon
    fallback = environment.interface.fallback
    pairs = {name: [] for name in policies}
    while environment.spent + horizon + 3 <= budget:
        name = min(policies, key=lambda candidate: len(pairs[candidate]))
        start = environment.spent
        anchor = environment.reset()
        arrivals = []

        def transition(action, remaining):
            executed, outcome = environment.step(action)
            if executed != fallback and outcome.reward > 0 and outcome.observation == anchor:
                arrivals.append(environment.spent - start)
                if len(arrivals) == delivery_limit:
                    return outcome._replace(done=True)
            return outcome

        value = execute(policies[name], anchor, horizon, transition)
        candidate_steps = environment.spent - start
        environment.truncate()
        environment.reset()
        reference = environment.step(fallback)[1].reward
        pairs[name].append(dict(value=value, reference=reference, spent=environment.spent,
                                candidate_steps=candidate_steps, arrivals=arrivals))
    scored = [name for name in policies if pairs[name]]
    selected = next(iter(policies))
    if scored:
        selected = max(scored, key=lambda name: mean(pair["value"] - pair["reference"] for pair in pairs[name]))
    return dict(selected=selected, spent=environment.spent, violations=environment.violations, pairs=pairs)


def freeze_case(family, horizon, seed, regime, smoke):
    world = task(family, horizon, seed, regime)
    root = f"productive-repair:{family}:{horizon}:{seed}"
    fit_budget, screen_budget, budget = (256, 288, 512) if smoke else (2048, 768, 2048)
    policies, bank, original, probes, violations = fit(world, root, fit_budget)
    ordering = list(policies)
    digest = identifier(dict(bank=bank, ordering=ordering, original=original))
    original_bank = {name: policies[name] for name in original}
    arms = {}
    for method, candidates, progress in zip(METHODS, (original_bank, policies, policies), (None, None, 5), strict=True):
        observed = screen(candidates, world, f"screen:{root}", screen_budget, progress)
        allowance = budget - observed["spent"]
        confirmed = audit(candidates[observed["selected"]], world, f"confirmation:{root}", allowance)
        arms[method] = dict(screen=observed, audit=confirmed, allowance=allowance)
    return dict(family=family, horizon=horizon, seed=seed, regime=regime, bank=bank, ordering=ordering,
                original=original, bank_sha=digest, probes=probes, violations=violations, budget=budget, arms=arms)

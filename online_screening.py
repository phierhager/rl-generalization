"""Screen a frozen controller bank with protected paired returns."""

from functools import lru_cache
from random import Random
from statistics import mean

from online_event import EventWorld, PhasePlan, audit, execute, plans
from online_motif.study import FAMILIES, HORIZONS, archive
from online_study.experiment import Interaction, UNINFORMATIVE, identifier
from online_study.learning import Controller
from online_study.worlds import ProtectedEpisodes, make_world


SEEDS = range(121000, 121256)
SMOKE_SEEDS = range(131000, 131001)
REGIMES = ("stationary", "response_change")
METHODS = ("forecast_full", "forecast_matched", "return_screen")
PROBE_BUDGET = CONFIRMATION_BUDGET = 2048
SCREEN_BUDGET = 768


@lru_cache(maxsize=4)
def early_changes(family, horizon):
    rng = Random(f"screening-change-strata:{family}:{horizon}")
    return frozenset(rng.sample(list(SEEDS), len(SEEDS) // 2))


def task(family, horizon, seed, regime):
    base = make_world(family, horizon, seed)
    if regime == "stationary":
        return base
    return EventWorld(base, 1 if seed in early_changes(family, horizon) else 3)


def bank(world, root, budget):
    environment = ProtectedEpisodes(world, f"probe:{root}")
    episodes = []
    learner = Interaction(environment, root, UNINFORMATIVE, "directed", episodes.append)
    learner.episode(2, "reference", learner.reference)
    learner.probe(budget)
    nominal, forecast = learner.propose()
    reference = learner.learner.reference
    proposals = [("ordinary", nominal, forecast["gain"] + reference)]
    pooled, estimate = archive(episodes, world.interface, reference)
    if pooled is not None:
        proposals.append(("pooled", PhasePlan(world.interface.fallback, pooled, ()), estimate))
        phased, score, _ = plans(episodes, world.interface, reference)
        motifs = dict(phased.by_phase)
        opening = previous = motifs.get(0, phased.pooled)
        changes = []
        for phase, motif in phased.by_phase:
            if phase and motif != previous:
                changes.append((phase, motif))
                previous = motif
        proposals.append(("phased", PhasePlan(phased.fallback, opening, tuple(changes)), score))
    seen = set()
    frozen, policies = {}, {}
    for name, policy, estimate in sorted(proposals, key=lambda row: -row[2]):
        data = policy.record()
        key = identifier(data)
        if key in seen:
            continue
        seen.add(key)
        frozen[name] = dict(controller=data, sha=key, predicted_return=estimate)
        policies[name] = policy
    return frozen, policies, environment.spent, environment.violations


def return_screen(policies, world, seed, budget):
    environment = ProtectedEpisodes(world, seed)
    horizon = environment.interface.horizon
    fallback = environment.interface.fallback
    pairs = {name: [] for name in policies}
    while environment.spent + horizon + 3 <= budget:
        name = min(policies, key=lambda candidate: len(pairs[candidate]))
        initial = environment.reset()
        value = execute(policies[name], initial, horizon, lambda action, _: environment.step(action)[1])
        environment.reset()
        reference = environment.step(fallback)[1].reward
        pairs[name].append((value, reference, environment.spent))
    observed = [name for name in policies if pairs[name]]
    selected = next(iter(policies))
    if observed:
        selected = max(observed, key=lambda name: mean(value - reference for value, reference, _ in pairs[name]))
    return dict(selected=selected, spent=environment.spent, violations=environment.violations, pairs=pairs)


def freeze_case(family, horizon, seed, regime, smoke):
    world = task(family, horizon, seed, regime)
    root = f"frozen-screening:{family}:{horizon}:{seed}"
    probe_budget = 256 if smoke else PROBE_BUDGET
    screen_budget = 288 if smoke else SCREEN_BUDGET
    budget = 512 if smoke else CONFIRMATION_BUDGET
    frozen, policies, probes, violations = bank(world, root, probe_budget)
    ranking = list(policies)
    digest = identifier(dict(bank=frozen, ranking=ranking))
    screen = return_screen(policies, world, f"screen:{root}", screen_budget)
    remainder = budget - screen["spent"]
    forecast = ranking[0]
    settings = ((forecast, budget), (forecast, remainder), (screen["selected"], remainder))
    confirmations = {}
    for method, (choice, allowance) in zip(METHODS, settings, strict=True):
        trial = audit(policies[choice], world, f"confirmation:{root}", allowance)
        confirmations[method] = dict(choice=choice, allowance=allowance, trial=trial)
    return dict(family=family, horizon=horizon, seed=seed, regime=regime, bank=frozen, ranking=ranking,
                bank_sha=digest, probes=probes, violations=violations, screen=screen, confirmations=confirmations)


def restore(name, data, horizon):
    if identifier(data["controller"]) != data["sha"]:
        raise ValueError("frozen candidate hash mismatch")
    return Controller.restore(data["controller"], horizon) if name == "ordinary" else PhasePlan.restore(data["controller"])

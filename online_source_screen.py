"""Choose a repair prefix using matched protected return-to-anchor trials."""

from functools import lru_cache
from random import Random
from statistics import mean

from online_composition import RefiningArchive, compose
from online_event import EventWorld, PhasePlan, event_segments
from online_goal_repair import PROFILES, auditions, observe_segment
from online_motif.study import archive
from online_repair import GoalChangeWorld, screen
from online_replay import PrefixArchive, candidate_bank
from online_split_audit import confirm
from online_study.experiment import Interaction, UNINFORMATIVE, identifier
from online_study.worlds import FAMILIES, ProtectedEpisodes, make_world


HORIZONS = (128,)
SEEDS = range(321000, 322024)
SMOKE_SEEDS = range(331000, 331001)
REGIMES = ("goal_change", "response_change")
METHODS = ("observed", "forecast", "tested", "refined")


@lru_cache(maxsize=2)
def early_changes(family):
    rng = Random(f"source-screen-change-strata:{family}")
    return frozenset(rng.sample(list(SEEDS), len(SEEDS) // 2))


def task(family, horizon, seed, regime):
    constructor = GoalChangeWorld if regime == "goal_change" else EventWorld
    return constructor(make_world(family, horizon, seed), 1 if seed in early_changes(family) else 3)


def sources(observed, composed):
    motifs = [observed] if observed is not None else []
    for _, plan in composed:
        motif = plan.pooled
        if motif not in motifs:
            motifs.append(motif)
        if len(motifs) == 3:
            break
    return motifs


def evaluate_sources(world, seed, motifs, budget):
    """Record up to six common reset draws per source."""
    environments = [ProtectedEpisodes(world, seed) for _ in motifs]
    lengths = [max(len(path) for _, path in motif.recipes) for motif in motifs]
    maximum_round = sum(1 + length for length in lengths)
    trials = [[] for _ in motifs]
    spent = 0
    if len(motifs) > 1:
        for _ in range(6):
            if spent + maximum_round > budget:
                break
            for environment, motif, length, evidence in zip(environments, motifs, lengths, trials, strict=True):
                anchor = environment.reset()
                if anchor == motif.anchor:
                    tape, status = observe_segment(environment, motif, anchor, length)
                else:
                    tape, status = [], "different_anchor"
                environment.truncate()
                evidence.append(dict(anchor=anchor, tape=tape, status=status))
                spent += 1 + len(tape)
    violations = sum(environment.violations for environment in environments)
    return dict(trials=trials, spent=spent, violations=violations)


def rank_sources(trials):
    if not trials or not trials[0]:
        return 0
    observed = [record["status"] == "productive" for record in trials[0]]

    def quality(results):
        productive = [len(record["tape"]) for record in results if record["status"] == "productive"]
        return len(productive), -mean(productive) if productive else 0.0

    eligible = [index for index, results in enumerate(trials)
                if all(not won or result["status"] == "productive" for won, result in zip(observed, results, strict=True))]
    return max(eligible, key=lambda index: quality(trials[index]))


def collect(world, root, budget, archive_type):
    environment = ProtectedEpisodes(world, f"probe:{root}")
    episodes = []
    learner = Interaction(environment, root, UNINFORMATIVE, "directed", episodes.append)
    learner.episode(2, "reference", learner.reference)
    library = archive_type(learner.active_actions, learner.rng)
    while environment.spent < budget:
        library.explore(learner, budget, replay=False)
    policies, bank = candidate_bank(learner, episodes, environment.interface)
    segments, _ = event_segments(episodes, environment.interface.fallback)
    motif, estimate = archive(segments[0], environment.interface, learner.learner.reference)
    composed = compose(episodes, environment.interface, learner.learner.reference)
    return policies, bank, motif, estimate, composed, environment.spent, environment.violations, identifier(episodes)


def run(world, root, fitted, method, smoke):
    policies, bank, observed, estimate, composed, fit_steps, violations, fit_sha = fitted
    _, trial_budget, screen_budget, budget = PROFILES[smoke]
    motifs = sources(observed, composed)
    source_trials = dict(trials=[[] for _ in motifs], spent=0, violations=0)
    if method in {"tested", "refined"}:
        source_trials = evaluate_sources(world, f"source:{root}", motifs, trial_budget // 4)
        index = rank_sources(source_trials["trials"])
        motif = motifs[index] if motifs else None
    elif method == "forecast" and composed and composed[0][0] >= estimate:
        motif = composed[0][1].pooled
    else:
        motif = observed

    environment = ProtectedEpisodes(world, f"audition:{root}")
    repair, evidence = auditions(environment, motif, Random(f"suffix-sampling:{root}"),
                                  trial_budget - source_trials["spent"], edited=True)
    additions = {}
    if repair is not None:
        additions["repaired"] = repair
    if motif is not None and method != "observed":
        additions["source"] = PhasePlan(motif.fallback, motif, ())
    extra, records = {}, {}
    seen = {record["sha"] for record in bank.values()}
    for name, candidate in additions.items():
        data = candidate.record()
        digest = identifier(data)
        if digest not in seen:
            extra[name] = candidate
            records[name] = dict(data=data, sha=digest)
            seen.add(digest)
    policies, bank = {**extra, **policies}, {**records, **bank}
    ordering = list(policies)
    selection = screen(policies, world, f"screen:{root}", screen_budget)
    spent = source_trials["spent"] + evidence["spent"] + selection["spent"]
    confirmed = confirm(policies[selection["selected"]], world, f"confirmation:{root}", budget - spent, split=True)
    return dict(bank=bank, ordering=ordering, bank_sha=identifier(dict(bank=bank, ordering=ordering)),
                fit_steps=fit_steps, fit_sha=fit_sha, fit_violations=violations, selected_source=motifs.index(motif) if motif else None,
                sources=[candidate.record() for candidate in motifs], source_trials=source_trials,
                evidence=evidence, selection=selection, audit=confirmed, allowance=budget - spent)


def freeze_case(family, horizon, seed, regime, smoke):
    world = task(family, horizon, seed, regime)
    root = f"repair-source:{family}:{horizon}:{seed}"
    fit_budget = PROFILES[smoke][0]
    original = collect(world, root, fit_budget, PrefixArchive)
    refined = collect(world, root, fit_budget, RefiningArchive)
    arms = {method: run(world, root, refined if method == "refined" else original, method, smoke) for method in METHODS}
    return dict(family=family, horizon=horizon, seed=seed, regime=regime, smoke=smoke, arms=arms)

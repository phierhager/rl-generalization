"""Compare waiting for fixed repair batches with stopping at goal identification."""

import argparse
from dataclasses import replace
from itertools import product
from math import inf, log
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import completion_portfolio_learner as learner
from wide_transfer import completion_repeat_development as repeated
from wide_transfer.completion_live_fit import candidate, collect, measurements, models_for
from wide_transfer.completion_live_goal_development import (PublicGoalProbe, complete_outcomes, repair_goals,
                                                          response_score, task_evidence)
from wide_transfer.completion_objective_probes import predicts, probe_value
from wide_transfer.completion_portfolio_evaluation import CompletionPortfolioEvaluation
from wide_transfer.completion_transport_development import PROBE_BUDGET, Uniform, accepted, evidence, rebuilt
from wide_transfer.core import episode
from wide_transfer.learned_readout_memory_development import raw
from wide_transfer.public_readout_development import PublicVector
from wide_transfer.verify_completion_portfolio import verify


ARMS = ("fixed_directed", "stop_at_identification", "refit_then_check")
MODES = ("stationary", "dynamics_then_goal", "goal_then_mask", "remap_then_dynamics")
DRAWS = range(1063100, 1063108)
ENGINEERING, SHARDS = 1062660, 4
SCOPE = (128, 256, 512)
REFIT_EPISODES, VALIDATION_EPISODES = 24, 32


def scope(world, prior, end, seed):
    start, floor = world.spent, world.interface.fixed_retreat
    actions, starts = tuple(sorted(prior.actions)), dict(prior.starts)
    original = prior.representation.model
    sampler = Uniform(actions, f"scope:{seed}")
    gathered = []
    full = (1 << len(prior.representation.fields)) - 1
    for budget in SCOPE:
        gathered.extend(collect(world, min(end, start + budget), sampler))
        readouts = [obs for obs in measurements(gathered) if isinstance(obs, PublicVector)]
        if not readouts or any(prior.representation.observed(obs)[0] != full for obs in readouts):
            return None, actions, gathered
        structure, mapping, identified, _ = rebuilt(original, actions, gathered, floor)
        if not identified:
            mapping = prior.actions
        models = models_for(structure, mapping, starts)
        scores = tuple(response_score(model, gathered) for model in models)
        most_likely = max(range(len(scores)), key=scores.__getitem__)
        if scores[most_likely] > -inf:
            return models[most_likely].model, mapping, gathered
    return None, actions, gathered


def resolved_trials(world, model, actions, first, retained_starts, end, seed):
    interface = world.interface
    floor, cap = interface.fixed_retreat, interface.horizon + 1
    sampler = PublicGoalProbe(model, actions, interface.fallback, "outcome_disagreement", seed)
    outcomes = set()
    starts = set(retained_starts)
    trials = []

    def learn(examples):
        for state, payout in complete_outcomes(model, examples, floor):
            sampler.rules = tuple(rule for rule in sampler.rules if predicts(rule, state) == payout)
            outcomes.add(payout)

    learn(first)
    while sampler.rules and world.spent + cap <= end:
        if outcomes == {False, True} and all(probe_value(model, sampler.rules, state, interface.horizon - 1)[0] == 0
                                             for state in starts):
            return replace(model, rewards=sampler.rules), trials
        trial = episode(world, end, sampler)
        trials.append(trial)
        if isinstance(trial.observation, PublicVector):
            starts.add(model.state(raw(trial.observation)))
        learn((trial,))
    return None, trials


def ordinary_recheck(world, prior, first, start, end, seed):
    interface = world.interface
    actions = tuple(sorted(prior.actions))
    starts = dict(prior.starts)
    floor = interface.fixed_retreat
    fit_end = min(end, start + PROBE_BUDGET)
    training = [*first, *collect(world, fit_end, Uniform(actions, f"fitting:{seed}"))]
    validation = collect(world, end, Uniform(actions, f"validation:{seed}"))
    grammar, mapping, identified, _ = rebuilt(prior.representation.model, actions, training, floor)
    if not identified:
        mapping = prior.actions
    models = models_for(grammar, mapping, starts)
    _, strongest = accepted(models, training, validation, floor)
    planned = candidate(models[strongest].model, mapping, starts, validation, interface) if strongest is not None else None
    return planned, dict(probes=world.spent - start, disposition="ordinary_recheck", supported=planned is not None)


def stop_early(world, incumbent, seed, stop, refit):
    start, interface = world.spent, world.interface
    cap, floor = interface.horizon + 1, interface.fixed_retreat
    end = min(start + 2 * PROBE_BUDGET, stop - 5 * cap)
    response_episodes = REFIT_EPISODES if refit else 0
    reserved = (VALIDATION_EPISODES + response_episodes) * cap
    if end - start < SCOPE[-1] + reserved + cap:
        return None, {}
    prior = incumbent.base
    starts = dict(prior.starts)
    model, actions, first = scope(world, prior, start + SCOPE[-1], seed)
    if model is None:
        return ordinary_recheck(world, prior, first, start, end, seed)
    model, directed = resolved_trials(world, model, actions, first, starts, end - reserved,
                                      f"diagnostic:{seed}")
    if model is None:
        return None, dict(probes=world.spent - start, disposition="goal_unresolved")
    resolution = world.spent - start
    fits = models_for(model, actions, starts)
    training = task_evidence((*first, *directed), interface.fallback)
    refitted = 0
    if refit and len(fits) > 1:
        likelihood = sorted(evidence(fits, training, floor)[0], reverse=True)
        if likelihood[0] <= likelihood[1] + log(3):
            sampler = PublicGoalProbe(model, actions, interface.fallback, "checked_commands", f"response-refit:{seed}")
            additional = [episode(world, end - VALIDATION_EPISODES * cap, sampler) for _ in range(REFIT_EPISODES)]
            training.extend(task_evidence(additional, interface.fallback))
            refitted = len(additional)
    sampler = PublicGoalProbe(model, actions, interface.fallback, "checked_commands", f"holdout:{seed}")
    holdout = [episode(world, end, sampler) for _ in range(VALIDATION_EPISODES)]
    if any(not trial.trace or not trial.trace[-1][2].done for trial in holdout):
        return None, dict(probes=world.spent - start, disposition="incomplete_holdout", resolution=resolution)
    _, strongest = accepted(fits, training, task_evidence(holdout, interface.fallback), floor)
    details = dict(probes=world.spent - start, resolution=resolution, response_refit=refitted, disposition="unverified")
    if strongest is None:
        return None, details
    proposed = candidate(fits[strongest].model, actions, starts, holdout, interface)
    return proposed, dict(details, disposition="validated" if proposed is not None else "unresolved_readout")


def case(mode, draw, arm):
    details = []

    def repair(world, incumbent, seed, stop):
        if arm == "fixed_directed":
            policy, report = repair_goals(world, incumbent, seed, stop)
        else:
            policy, report = stop_early(world, incumbent, seed, stop, arm == "refit_then_check")
        details.append(report)
        return policy, report

    with patch.object(learner, "repair", repair), patch.object(repeated, "ARMS", {arm: CompletionPortfolioEvaluation}):
        result, = repeated.study_case(mode, draw)
    resolved = [info["resolution"] for info in details if "resolution" in info]
    return dict(result, repair_calls=len(details), probe_interactions=sum(info.get("probes", 0) for info in details),
                goal_identification=min(resolved, default=None), response_refit_episodes=sum(
                    info.get("response_refit", 0) for info in details), recheck_successes=sum(
                    info.get("disposition") == "validated" or info.get("supported", False) for info in details))


def study(shard, output, smoke):
    verify()
    repeated.design.lock()
    draws = (ENGINEERING,) if smoke else DRAWS[shard::SHARDS]
    modes = ("dynamics_then_goal",) if smoke else MODES
    rows = [case(mode, draw, arm) for draw, mode, arm in product(draws, modes, ARMS)]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard", type=int, choices=range(SHARDS), default=0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    study(args.shard, args.output, args.smoke)

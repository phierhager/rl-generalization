"""Test directed goal repair on the disclosed repeated-edit replay."""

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
from wide_transfer.completion_objective_probes import ObjectiveProbe, predicts
from wide_transfer.completion_portfolio_evaluation import CompletionPortfolioEvaluation
from wide_transfer.completion_transport_development import PROBE_BUDGET, Uniform, accepted, rebuilt
from wide_transfer.core import episode
from wide_transfer.learned_readout_memory_development import raw
from wide_transfer.public_readout_development import PublicVector
from wide_transfer.verify_completion_portfolio import verify


ARMS = ("frozen", "diagnostic_goals")
MODES = ("stationary", "dynamics_then_goal", "goal_then_mask")
DRAWS = range(1062600, 1062608)
SHARDS = 4
ENGINEERING = 1062660


class PublicGoalProbe(ObjectiveProbe):
    def action(self, context, remaining, abort=False):
        observation = context[0]
        fields = (*self.model.atoms, *(first for _, first, _ in self.model.groups),
                  *(other for _, _, other in self.model.groups))
        if not isinstance(observation, PublicVector) or any(raw(observation)[field] not in (0, 1) for field in fields):
            return self.fallback
        return super().action(context, remaining, abort)


def task_evidence(trials, fallback):
    return [replace(trial, trace=trial.trace[:-1]) if trial.trace and trial.trace[-1][1] == fallback else trial
            for trial in trials]


def response_score(model, trials):
    result = 0.
    for trial in trials:
        belief, _ = model.start(trial.observation)
        if not belief:
            return -inf
        for _, action, observed in trial.trace:
            view = model.observed(observed.observation)
            choice = model.commands[action]
            probability, following = model.probability(belief, choice, view, observed.done)
            if observed.done:
                possible_gain, _ = model.probability(belief, choice, view, True, True)
                probability += possible_gain
            if probability <= 0:
                return -inf
            result += log(probability)
            belief = following
    return result


def complete_outcomes(model, trials, floor):
    fields = (*model.atoms, *(first for _, first, _ in model.groups), *(other for _, _, other in model.groups))
    for trial in trials:
        _, _, result = trial.trace[-1]
        if isinstance(result.observation, PublicVector) and result.done:
            values = raw(result.observation)
            if any(values[field] not in (0, 1) for field in fields):
                continue
            state = model.state(values)
            if state[0] == model.filled:
                yield state, trial.returned > floor


def directed(world, model, actions, end, seed):
    decision = PublicGoalProbe(model, actions, world.interface.fallback, "outcome_disagreement", seed)
    cap = world.interface.horizon + 1
    trials = []
    while world.spent + cap <= end:
        trial = episode(world, end, decision)
        trials.append(trial)
        for state, win in complete_outcomes(model, (trial,), world.interface.fixed_retreat):
            decision.rules = tuple(rule for rule in decision.rules if predicts(rule, state) == win)
    return trials


def validate(world, model, commands, end, seed):
    cap = world.interface.horizon + 1
    policy = PublicGoalProbe(model, commands, world.interface.fallback, "checked_commands", seed)
    trials = []
    while world.spent + cap <= end:
        trials.append(episode(world, end, policy))
    return trials


def repair_goals(world, incumbent, seed, stop):
    start, interface = world.spent, world.interface
    if start + 2 * PROBE_BUDGET + 5 * (interface.horizon + 1) > stop:
        return None, {}
    prior = incumbent.base
    original = prior.representation.model
    actions, starts = tuple(sorted(prior.actions)), dict(prior.starts)
    floor = interface.fixed_retreat
    first = collect(world, start + PROBE_BUDGET // 2, Uniform(actions, f"scope:{seed}"))
    available = [observation for observation in measurements(first) if isinstance(observation, PublicVector)]
    visible = all(prior.representation.observed(observation)[0] == (1 << len(prior.representation.fields)) - 1
                  for observation in available)
    identified, refit = 0, False
    used_directed = False
    if visible and available:
        structure, mapping, identified, _ = rebuilt(original, actions, first, floor)
        if not identified:
            mapping = prior.actions
        alternatives = models_for(structure, mapping, starts)
        scores = tuple(response_score(model, first) for model in alternatives)
        strongest = max(range(len(scores)), key=scores.__getitem__)
        if scores[strongest] > -inf:
            selected = alternatives[strongest].model
            middle = directed(world, selected, mapping, start + PROBE_BUDGET, f"diagnostic:{seed}")
            groups = len(selected.groups)
            labels = tuple(complete_outcomes(selected, (*first, *middle), floor))
            if any(selected.success(*state[1:]) != success for state, success in labels):
                rules = repeated_rules(groups, labels)
                if rules:
                    selected, refit = replace(selected, rewards=rules), True
            used_directed = True
    if not used_directed:
        middle = collect(world, start + PROBE_BUDGET, Uniform(actions, f"ordinary:{seed}"))
        selected, mapping, identified, refit = rebuilt(original, actions, (*first, *middle), floor)
        if not identified:
            mapping = prior.actions
    check_end = start + 2 * PROBE_BUDGET
    if used_directed:
        holdout = validate(world, selected, mapping, check_end, f"holdout:{seed}")
    else:
        holdout = collect(world, check_end, Uniform(actions, f"holdout:{seed}"))
    candidates = models_for(selected, mapping, starts)
    training = task_evidence((*first, *middle), interface.fallback)
    validation = task_evidence(holdout, interface.fallback)
    _, chosen = accepted(candidates, training, validation, floor)
    details = dict(probes=world.spent - start, identified=identified, goal=refit, used_directed=used_directed,
                   supported=chosen is not None)
    if chosen is None:
        return None, details
    model = candidates[chosen].model
    details["weight"] = model.completion_weight
    return candidate(model, mapping, starts, holdout, interface), details


def repeated_rules(groups, observations):
    if {win for _, win in observations} != {False, True}:
        return ()
    possible = product(range(-groups, groups + 1), range(-1, groups))
    return tuple(rule for rule in possible if all(predicts(rule, state) == win for state, win in observations))


def case(mode, draw, arm):
    steps = []

    def watched(world, incumbent, seed, stop):
        policy, info = repair_goals(world, incumbent, seed, stop)
        steps.append(info)
        return policy, info

    repair = watched if arm == "diagnostic_goals" else learner.repair
    with patch.object(learner, "repair", repair), patch.object(repeated, "ARMS", {arm: CompletionPortfolioEvaluation}):
        result, = repeated.study_case(mode, draw)
    return dict(result, directed_fits=sum(bool(item.get("used_directed")) for item in steps),
                goal_refits=sum(bool(item.get("goal")) for item in steps))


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
    study(**vars(parser.parse_args()))

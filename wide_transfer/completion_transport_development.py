"""Check retained completion structure under new readouts and response laws."""

import argparse
from collections import Counter
from dataclasses import replace
from itertools import product
from math import inf, log
from pathlib import Path
from random import Random

import numpy as np

from confirmatory.study import write_csv
from online_study.learning import Controller, Representation
from wide_transfer.completion_belief import CompletionBelief, CompletionBeliefPolicy
from wide_transfer.completion_structure import atom_fields, compatible_rewards, learn
from wide_transfer.completion_structure_development import CompletionPolicy
from wide_transfer.core import episode
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.learned_readout_memory_development import DESIGNS, native, raw
from wide_transfer.neighbour_value_development import make, observations, training
from wide_transfer.panel import REGIMES
from wide_transfer.public_readout_development import PublicVector, assess
from wide_transfer.temporal_transfer_development import probe_digest
from wide_transfer.transport_learner import CheckedTrials


ARMS = ("full_readout", "retained_belief", "validated_belief", "reweighted_belief", "rebound_belief")
DRAWS = range(1062200, 1062208)
SHARDS = 4
ENGINEERING = 1062260
PROBE_BUDGET = 1024
WEIGHTS = (1, 2, 4, 8)
ALPHA = .05


class Uniform:
    def __init__(self, actions, seed):
        self.actions = actions
        self.rng = Random(seed)

    def action(self, _observation):
        return self.rng.choice(self.actions)

    def learn(self, _observation, _action, _outcome):
        pass


def fresh_trials(family, regime, seed, actions):
    source = native(family, regime, seed)
    try:
        world = CheckedTrials(source)
        sampler = Uniform(actions, f"commands:{seed}")
        trials = []
        while world.spent + world.interface.horizon + 1 <= PROBE_BUDGET:
            trials.append(episode(world, PROBE_BUDGET, explore=sampler))
        if not trials or source.blocked or world.spent > PROBE_BUDGET:
            raise ValueError("the current-law evidence left its protected budget or catalogue")
        return trials, world.spent
    finally:
        source.close()


def evidence(models, trials, floor):
    likelihood = [0.] * len(models)
    peak = [[0.] * len(models) for _ in models]
    missed = [0] * len(models)
    for trial in trials:
        beliefs = [model.start(trial.observation)[0] for model in models]
        for _, action, outcome in trial.trace:
            for index, (model, prior) in enumerate(zip(models, beliefs, strict=True)):
                prob, posterior = model.probability(prior, model.commands[action], model.observed(outcome.observation),
                                                    outcome.done, outcome.reward > floor)
                beliefs[index] = posterior
                missed[index] += not prob
                likelihood[index] += log(prob) if prob else -inf
            for base, value in enumerate(likelihood):
                if value > -inf:
                    for alternative, other in enumerate(likelihood):
                        peak[base][alternative] = max(peak[base][alternative], other - value)
    return likelihood, tuple(missed), tuple(map(max, peak))


def rebuilt(grammar, actions, past, floor):
    archive = observations(past, actions, floor)
    if archive is None or not np.isin(archive.before[:, grammar.atoms], (0, 1)).all():
        return grammar, actions, 0, False
    atoms = atom_fields(archive.before, archive.after, archive.commands, actions, grammar.atoms)
    action_for = dict(zip(atoms, actions, strict=True)) if atoms is not None else {}
    mapping = tuple(action_for[field] for field in grammar.atoms) if action_for else actions
    visible = (*grammar.atoms, *(first for _, first, _ in grammar.groups), *(other for _, _, other in grammar.groups))
    terminal = archive.terminal & np.all(archive.after[:, grammar.atoms] == 1, axis=1)
    terminal &= np.isin(archive.after[:, visible], (0, 1)).all(axis=1)
    states = [grammar.state(row) for row in archive.after[terminal]]
    gains = archive.gain[terminal] > 0
    if len(gains) and any(grammar.success(*state[1:]) != gain for state, gain in zip(states, gains, strict=True)):
        rules = compatible_rewards(grammar, states, gains) if gains.any() and not gains.all() else ()
        if rules:
            return replace(grammar, rewards=rules), mapping, len(action_for), True
    return grammar, mapping, len(action_for), False


def accepted(models, training, validation, floor):
    likelihood, _, _ = evidence(models, training, floor)
    best = max(range(len(models)), key=lambda index: likelihood[index])
    _, failures, ratios = evidence(models, validation, floor)
    threshold = log(max(1, len(models) - 1) / ALPHA)
    allowed = [failure == 0 and ratio < threshold for failure, ratio in zip(failures, ratios, strict=True)]
    return allowed, best if allowed[best] and likelihood[best] > -inf else None


def case(family, regime, draw):
    seed = f"completion-transport:{family}:{draw}"
    fit, actions, paid_loss = training(family, "stationary", seed)
    actions = tuple(sorted(actions))
    interface = fit.state.interface
    floor, fallback = interface.fixed_retreat, interface.fallback
    grammar, diagnostics = learn(observations(fit.trials, actions, floor), actions)
    retreat = DeadlineController(Controller(Representation(), fallback))
    policies = dict.fromkeys(ARMS, retreat)
    original = repaired = rebound = blocked = elapsed = None
    relabelled, refit_goal = 0, False
    fit_paid = validation_paid = False
    if grammar is not None:
        original = grammar.completion_weight
        starts = Counter(grammar.state(raw(trial.observation)) for trial in fit.trials
                         if isinstance(trial.observation, PublicVector))
        weights = WEIGHTS if grammar.action_turn != "alone" else (original,)
        models = [CompletionBelief(replace(grammar, completion_weight=weight), actions, starts) for weight in weights]
        original_index = weights.index(original)
        training_trials, cost = fresh_trials(family, regime, f"transport-fit:{seed}", actions)
        validation, check_cost = fresh_trials(family, regime, f"transport-check:{seed}", actions)
        elapsed = cost + check_cost
        fit_paid = any(trial.returned < floor for trial in training_trials)
        validation_paid = any(trial.returned < floor for trial in validation)
        allowed, maximum = accepted(models, training_trials, validation, floor)
        blocked = not allowed[original_index]
        prior = DeadlineController(CompletionBeliefPolicy(models[original_index], actions, fallback, True))
        policies.update(full_readout=DeadlineController(CompletionPolicy(grammar, actions, fallback, True)),
                        retained_belief=prior, validated_belief=prior if not blocked else retreat)
        if maximum is not None:
            repaired = weights[maximum]
            policies["reweighted_belief"] = DeadlineController(CompletionBeliefPolicy(models[maximum], actions, fallback, True))
        changed, mapping, relabelled, refit_goal = rebuilt(grammar, actions, training_trials, floor)
        updated = [CompletionBelief(replace(changed, completion_weight=weight), mapping, starts) for weight in weights]
        _, chosen = accepted(updated, training_trials, validation, floor)
        if chosen is not None:
            rebound = weights[chosen]
            policies["rebound_belief"] = DeadlineController(CompletionBeliefPolicy(updated[chosen], mapping, fallback, True))
    identity = probe_digest(fit.trials)
    for arm, policy in policies.items():
        value, commands, approved, _ = assess(make, family, regime, seed, policy)
        yield dict(family=family, regime=regime, draw=draw, arm=arm, source=identity, offered=grammar is not None,
                   atoms=diagnostics.get("atoms", 0), groups=diagnostics.get("groups", 0), original_weight=original,
                   validated_weight=repaired, rebound_weight=rebound, mapped_commands=relabelled, goal_refit=refit_goal,
                   contradicted_original=blocked, charged_repair=elapsed, approved=approved,
                   actual=value, released=value if approved else floor, commands=commands,
                   exploration_paid_loss=paid_loss or fit_paid or validation_paid)


def study(family, shard, output, smoke):
    DESIGNS[family].lock()
    draws = (ENGINEERING,) if smoke else DRAWS[shard::SHARDS]
    laws = ("observation", "dynamics", "actions", "objective") if smoke else REGIMES
    rows = [row for draw, law in product(draws, laws) for row in case(family, law, draw)]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=DESIGNS, required=True)
    parser.add_argument("--shard", type=int, choices=range(SHARDS), default=0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    study(**vars(parser.parse_args()))

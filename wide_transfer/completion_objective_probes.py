"""Probe terminal outcomes that separate possible scoring rules."""

import argparse
from dataclasses import replace
from functools import cache
from itertools import product
from pathlib import Path
from random import Random

from confirmatory.study import write_csv
from online_study.learning import Controller, Representation
from wide_transfer.completion_structure import learn
from wide_transfer.completion_structure_development import CompletionPolicy
from wide_transfer.core import episode
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.learned_readout_memory_development import DESIGNS, native, raw
from wide_transfer.neighbour_value_development import make, observations, training
from wide_transfer.public_readout_development import PublicVector, assess
from wide_transfer.temporal_transfer_development import probe_digest
from wide_transfer.transport_learner import CheckedTrials


FAMILY = "dots_and_boxes"
ARMS = ("uniform", "checked_commands", "outcome_disagreement")
REGIMES = ("stationary", "objective", "dynamics")
BUDGETS = (512, 1024)
VALIDATION = 512
DRAWS = range(1062500, 1062508)
SHARDS = 4
ENGINEERING = 1062560


def predicts(rule, state):
    margin, group = rule
    _, first, other = state
    return first.bit_count() - other.bit_count() >= margin and (group < 0 or bool(first & (1 << group)))


@cache
def probe_value(model, rules, state, remaining):
    if state[0] == model.filled:
        wins = sum(predicts(rule, state) for rule in rules) / len(rules)
        return wins * (1 - wins), None
    if remaining <= 0:
        return 0., None
    choices = []
    for command in range(len(model.atoms)):
        if state[0] & (1 << command):
            continue
        value = sum(probability * probe_value(model, rules, following, remaining - 1)[0]
                    for following, _, probability in model.successors(state, command))
        choices.append((.995 * value, command))
    return max(choices, default=(0., None))


class ObjectiveProbe(Controller):
    def __init__(self, model, actions, fallback, arm, seed):
        super().__init__(Representation(), fallback)
        self.model, self.actions, self.arm = model, actions, arm
        self.rng = Random(seed)
        size = len(model.groups)
        self.rules = tuple(product(range(-size, size + 1), range(-1, size)))

    def action(self, context, remaining, abort=False):
        if abort or remaining <= 1 or not isinstance(context[0], PublicVector):
            return self.fallback
        if self.arm == "uniform":
            return self.rng.choice(self.actions)
        values = raw(context[0])
        state = self.model.state(values)
        allowed = tuple(action for index, action in enumerate(self.actions) if not state[0] & (1 << index))
        if not allowed:
            return self.fallback
        if self.arm == "outcome_disagreement" and len(self.rules) > 1:
            value, command = probe_value(self.model, self.rules, state, remaining - 1)
            if value > 0:
                return self.actions[command]
        return self.rng.choice(allowed)


def probes(model, actions, regime, seed, cap, arm):
    source = native(FAMILY, regime, seed)
    try:
        world = CheckedTrials(source)
        decision = ObjectiveProbe(model, actions, world.interface.fallback, arm, f"probe-selection:{seed}")
        outcomes = []
        observed_labels = set()
        resolved = None
        while world.spent + world.interface.horizon + 1 <= cap:
            trial = episode(world, cap, decision)
            last = trial.trace[-1][2]
            if not last.done or not isinstance(last.observation, PublicVector):
                continue
            state = model.state(raw(last.observation))
            if state[0] != model.filled:
                continue
            won = trial.returned > world.interface.fixed_retreat
            outcomes.append((state, won))
            observed_labels.add(won)
            decision.rules = tuple(rule for rule in decision.rules if predicts(rule, state) == won)
            if resolved is None and observed_labels == {False, True} and decision.rules:
                start = model.state(raw(trial.observation))
                disagreement, _ = probe_value(model, decision.rules, start, world.interface.horizon - 1)
                if disagreement == 0:
                    resolved = world.spent
        if source.blocked or world.spent > cap:
            raise ValueError("the objective probe exceeded its protected command or interaction limits")
        return tuple(outcomes), decision.rules, world.spent, resolved
    finally:
        source.close()


def compare(regime, draw, seed, interface, model, actions, identity, loss):
    floor, fallback = interface.fixed_retreat, interface.fallback
    validation, check_cost = (), 0
    if model is not None:
        validation, _, check_cost, _ = probes(model, actions, regime, f"scoring-check:{seed}", VALIDATION, "checked_commands")
    for budget, arm in product(BUDGETS, ARMS):
        approved = False
        value = floor
        rows, rules, spent, resolved = (), (), 0, None
        supported = False
        if model is not None:
            rows, rules, spent, resolved = probes(model, actions, regime, f"goal-evidence:{seed}", budget, arm)
            both = {gain for _, gain in rows} == {False, True}
            supported = both and bool(rules) and bool(validation) and all(
                all(predicts(rule, state) for rule in rules) == gain for state, gain in validation)
            if supported:
                policy = DeadlineController(CompletionPolicy(replace(model, rewards=rules), actions, fallback, True))
                value, _, approved, _ = assess(make, FAMILY, regime, seed, policy)
        yield dict(family=FAMILY, regime=regime, draw=draw, budget=budget, arm=arm, source=identity,
                   model_available=model is not None, fitting_interactions=spent, validation_interactions=check_cost,
                   full_outcomes=len(rows), positive_outcomes=sum(outcome for _, outcome in rows), compatible_rules=len(rules),
                   first_decision_identification=resolved,
                   passed_check=supported, approved=approved, actual=value, released=value if approved else floor,
                   exploration_paid_loss=loss)


def case(draw, modes):
    seed = f"completion-objective-probes:{FAMILY}:{draw}"
    fit, actions, loss = training(FAMILY, "stationary", seed)
    actions = tuple(sorted(actions))
    interface = fit.state.interface
    model, _ = learn(observations(fit.trials, actions, interface.fixed_retreat), actions)
    identity = probe_digest(fit.trials)
    for regime in modes:
        yield from compare(regime, draw, seed, interface, model, actions, identity, loss)


def study(shard, output, smoke):
    DESIGNS[FAMILY].lock()
    draws = (ENGINEERING,) if smoke else DRAWS[shard::SHARDS]
    modes = ("objective",) if smoke else REGIMES
    rows = [row for draw in draws for row in case(draw, modes)]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard", type=int, choices=range(SHARDS), default=0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    study(**vars(parser.parse_args()))

"""Fit, monitor, and repair the completion proposal inside a protected learner."""

from collections import Counter
from dataclasses import replace
from math import log

from wide_transfer.completion_belief import CompletionBelief
from wide_transfer.completion_structure import learn
from wide_transfer.completion_transport_development import PROBE_BUDGET, WEIGHTS, Uniform, accepted, evidence, rebuilt
from wide_transfer.core import episode
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.guarded_completion import GuardedCompletion
from wide_transfer.learned_readout_memory_development import raw
from wide_transfer.neighbour_value_development import observations
from wide_transfer.public_readout_development import PublicVector


def measurements(trials):
    for trial in trials:
        yield trial.observation
        for _, _, outcome in trial.trace:
            yield outcome.observation


def candidate(model, actions, starts, trials, interface):
    belief = CompletionBelief(model, actions, starts)
    masks = {belief.observed(observation)[0] for observation in measurements(trials)
             if isinstance(observation, PublicVector)}
    if len(masks) != 1 or not all(masks):
        return None
    return DeadlineController(GuardedCompletion(model, actions, starts, interface.fixed_retreat, interface.fallback, masks.pop()))


def propose(fit, actions):
    interface = fit.state.interface
    model, details = learn(observations(fit.trials, actions, interface.fixed_retreat), actions)
    if model is None:
        return None, details
    starts = Counter(model.state(raw(trial.observation)) for trial in fit.trials
                     if isinstance(trial.observation, PublicVector))
    return candidate(model, actions, starts, fit.trials, interface), details


def collect(world, end, sampler):
    cap = world.interface.horizon + 1
    examples = []
    while world.spent + cap <= end:
        examples.append(episode(world, end, explore=sampler))
    return examples


def models_for(model, commands, starts):
    weights = WEIGHTS if model.action_turn != "alone" else (model.completion_weight,)
    return tuple(CompletionBelief(replace(model, completion_weight=weight), commands, starts) for weight in weights)


def repair(world, policy, seed, stop):
    start = world.spent
    if start + 2 * PROBE_BUDGET + 5 * (world.interface.horizon + 1) > stop:
        return None, {}
    prior = policy.base
    actions, starts = tuple(sorted(prior.actions)), dict(prior.starts)
    floor = world.interface.fixed_retreat
    fitting = collect(world, start + PROBE_BUDGET, Uniform(actions, f"fitting:{seed}"))
    validation = collect(world, start + 2 * PROBE_BUDGET, Uniform(actions, f"validation:{seed}"))
    grammar, mapping, identified, goal = rebuilt(prior.representation.model, actions, fitting, floor)
    if not identified:
        mapping = prior.actions
    models = models_for(grammar, mapping, starts)
    _, best = accepted(models, fitting, validation, floor)
    details = dict(probes=world.spent - start, identified=identified, goal=goal, supported=best is not None)
    if best is None:
        return None, details
    selected = models[best].model
    details.update(weight=selected.completion_weight)
    return candidate(selected, mapping, starts, validation, world.interface), details


class CompletionMonitor:
    def __init__(self, policy, interface, seed):
        self.original = policy.base.representation.model.completion_weight
        self.models = models_for(policy.base.representation.model, policy.base.actions, dict(policy.base.starts))
        self.likelihood = [0.] * len(self.models)
        self.index = next(i for i, item in enumerate(self.models) if item.model.completion_weight == self.original)
        self.floor, self.cap = interface.fixed_retreat, interface.horizon + 1
        self.sampler = Uniform(policy.base.actions, f"response-probe:{seed}")
        self.calls = self.trials = self.epochs = 0

    def alarm(self, world):
        self.calls += 1
        if self.calls % 4:
            return False
        trial = episode(world, world.spent + self.cap, explore=self.sampler)
        weight, missed, _ = evidence(self.models, (trial,), self.floor)
        if missed[self.index]:
            return True
        self.trials += 1
        self.likelihood = [before + value for before, value in zip(self.likelihood, weight, strict=True)]
        threshold = log(max(1, len(self.models) - 1) * (self.epochs + 1) * (self.epochs + 2) / .01)
        rejected = max(self.likelihood) - self.likelihood[self.index] > threshold
        if self.trials % 16 == 0:
            self.epochs += 1
            self.likelihood = [0.] * len(self.models)
        return rejected

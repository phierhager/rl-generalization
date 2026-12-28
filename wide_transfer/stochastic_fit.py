"""Add checked stochastic composition without changing the protected fit budget."""

from collections import defaultdict

from wide_transfer.core import episode
from wide_transfer.spatial_fit import ContextPulse, SpatialFit, observed_goals
from wide_transfer.spatial_search import StructuredSearch, view
from wide_transfer.stochastic_controller import ResponsePolicy
from wide_transfer.stochastic_effects import calibrate_responses
from wide_transfer.stochastic_landmarks import checked_conditional_responses, conditional_effect


CALIBRATION_BUDGET = 4096


def episode_folds(trials, shape, actions):
    groups = [defaultdict(list) for _ in range(3)]
    for index, trial in enumerate(trials):
        fold, observation = groups[index % 3], trial.observation
        sampled = set()
        for _, action, result in trial.trace:
            prior, posterior = view(observation), view(result.observation)
            observation = result.observation
            if action in actions and action not in sampled and prior is not None and posterior is not None:
                if prior.shape == posterior.shape == shape:
                    fold[action].append((prior.ravel(), posterior.ravel()))
                    sampled.add(action)
    return groups


class StochasticFit(SpatialFit):
    def __init__(self, interface, seed, baseline, previous, require_fresh=False):
        super().__init__(interface, seed, baseline, previous)
        self.require_fresh = require_fresh
        self.calibrated = None
        self.response_source, self.response_candidate = None, None

    def calibrate(self, world, limit):
        self.calibrated = None
        if self.shape is None:
            return
        exact = super().bank().get("spatial")
        if exact is not None and set(exact.search.models) == set(self.actions):
            return
        first, second, _ = episode_folds(self.trials, self.shape, self.actions)
        effects = {action: conditional_effect(first[action], second[action], self.shape) for action in self.actions
                   if min(len(first[action]), len(second[action])) >= 3}
        if not effects:
            return
        end = min(limit, world.spent + CALIBRATION_BUDGET)
        trials = (end - world.spent) // (6 * len(effects))
        if trials < 24:
            return
        checks = defaultdict(list)
        horizon, fallback = world.interface.horizon, world.interface.fallback
        for _ in range(trials):
            for action in effects:
                prefix = self.rng.choices(self.actions, k=self.rng.randint(0, min(horizon - 2, 3)))
                pulse = ContextPulse((*prefix, action), horizon, fallback)
                trial = episode(world, end, pulse)
                position = len(prefix)
                if position >= len(trial.trace):
                    continue
                earlier = trial.trace[position - 1][2].observation if position else trial.observation
                before, after = view(earlier), view(trial.trace[position][2].observation)
                if before is not None and after is not None and before.shape == after.shape == self.shape:
                    checks[action].append((before.ravel(), after.ravel()))
        models = calibrate_responses(effects, checks, len(self.actions), attempts=trials)
        if models:
            self.calibrated = self.propose_response(models)

    def bank(self):
        candidates = super().bank()
        if self.shape is None:
            return candidates
        if self.require_fresh:
            if self.calibrated is not None:
                candidates["response_set"] = self.calibrated
            return candidates
        if self.response_source != len(self.trials):
            self.response_source = len(self.trials)
            self.response_candidate = None
            folds = episode_folds(self.trials, self.shape, self.actions)
            responses = checked_conditional_responses(*folds, self.actions, self.shape)
            if responses:
                self.response_candidate = self.propose_response(responses)
        if self.response_candidate is not None:
            candidates["response_set"] = self.response_candidate
        return candidates

    def propose_response(self, models):
        interface = self.state.interface
        goals = observed_goals(self.trials, self.shape, self.state.reference)
        controller = ResponsePolicy(StructuredSearch(models, self.shape, goals), interface.horizon, interface.fallback,
                                    self.state.reference)
        for trial in self.trials[-12:]:
            board = view(trial.observation)
            if board is not None and board.shape == self.shape and controller.route_at(board, interface.horizon):
                return controller
        return None

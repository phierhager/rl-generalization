"""Add checked stochastic composition without changing the protected fit budget."""

from collections import defaultdict

from wide_transfer.spatial_fit import SpatialFit, observed_goals
from wide_transfer.spatial_search import StructuredSearch, view
from wide_transfer.stochastic_controller import ResponsePolicy
from wide_transfer.stochastic_landmarks import checked_conditional_responses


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
    def __init__(self, interface, seed, baseline, previous):
        super().__init__(interface, seed, baseline, previous)
        self.response_source, self.response_candidate = None, None

    def bank(self):
        candidates = super().bank()
        if self.shape is None:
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

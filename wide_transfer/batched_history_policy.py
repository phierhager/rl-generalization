"""Reuse command tensors and feature layouts for the same exact motion search."""

from functools import lru_cache
from itertools import product

import numpy as np

from wide_transfer.cached_history_policy import CACHE_SIZE
from wide_transfer.history_conditioned_control import PLAN_STEPS, Policy


@lru_cache(maxsize=128)
def command_inputs(width, order, past):
    plans = np.asarray(tuple(product(range(width), repeat=PLAN_STEPS)))
    one_hot = np.eye(width)
    previous = np.zeros((len(plans), order - 1, width))
    for index, command in enumerate(past):
        if command is not None:
            previous[:, index] = one_hot[command]
    inputs = []
    for step in range(PLAN_STEPS):
        window = np.concatenate((one_hot[plans[:, step]][:, None, :], previous), axis=1)
        inputs.append(window.reshape(len(plans), -1))
        previous = window[:, :order - 1]
    return tuple(inputs)


class BatchedHistoryPolicy(Policy):
    """Keep the legacy scoring arithmetic and update only history-dependent columns."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.decisions = {}
        self.axes = len(self.center)
        self.left, self.right = np.triu_indices(self.axes)
        self.square_column = self.axes + 1
        self.feature_end = self.square_column + len(self.left)
        self.command_column = self.feature_end + (self.order - 1) * self.axes

    def fill_quadratic(self, destination, state):
        destination[:, 0] = 1.
        destination[:, 1:self.square_column] = state
        destination[:, self.square_column:self.feature_end] = state[:, self.left] * state[:, self.right]

    def action(self, context, remaining, abort=False):
        _, states, past = context
        if abort or any(state is None for state in states):
            return super().action(context, remaining, abort)
        key = states, past
        if key in self.decisions:
            return self.decisions[key]

        count = len(self.plans)
        history = np.broadcast_to(states, (count, self.order, self.axes))
        score = np.zeros(count)
        design = np.empty((count, self.motion.shape[0]))
        payoff = np.empty((count, self.feature_end)) if self.payoff.size else None
        for step, commands in enumerate(command_inputs(len(self.commands), self.order, past)):
            current = history[:, 0, :]
            self.fill_quadratic(design, current)
            difference = history[:, 1:, :] - current[:, None, :]
            design[:, self.feature_end:self.command_column] = difference.reshape(count, -1)
            design[:, self.command_column:] = commands
            following = (design @ self.motion).clip(self.lower, self.upper)
            if payoff is None:
                utility = self.utility(following, history)
            else:
                value = following.copy()
                if self.target is not None:
                    value[:, self.target] = current[:, self.target]
                self.fill_quadratic(payoff, value)
                utility = payoff @ self.payoff
            score += .90**step * utility
            history = np.concatenate((following[:, None, :], history[:, :self.order - 1, :]), axis=1)
        choice = self.commands[self.plans[score.argmax(), 0]]
        if len(self.decisions) == CACHE_SIZE:
            self.decisions.clear()
        self.decisions[key] = choice
        return choice

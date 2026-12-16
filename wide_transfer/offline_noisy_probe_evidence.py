"""Reject finite state-update models with protected terminal evidence and bounded report noise."""

from math import inf, log
from statistics import mean

from wide_transfer.offline_protected_query_design import HORIZON, MOVES, WORLDS


def correctness_intervals(path, world, noise):
    """Translate executed commands into conditional probability intervals for correctness."""
    pair, offset, toggle = world
    low, high = noise
    register = 0
    for parity, command in path:
        expected = pair[parity ^ offset ^ register]
        if command not in pair:
            yield 0., 0.
        elif command == expected:
            yield 1.0 - high, 1.0 - low
        else:
            yield low, high
        register ^= command == toggle


def category_upper(intervals, category):
    """Upper-bound a terminal payoff category under conditional per-decision noise limits."""
    horizon = len(intervals)
    labels = (0,) * (horizon - 1) + (1, 2)
    values = [float(label == category) for label in labels]
    for low, high in reversed(intervals):
        values = [
            max((1.0 - low) * wrong + low * correct, (1.0 - high) * wrong + high * correct)
            for wrong, correct in zip(values[:-1], values[1:], strict=True)
        ]
    return values[0]


class NoiseEnvelopeEvidence:
    """An anytime test for each update law with a common bounded error interval."""

    def __init__(self, noise, *, horizon=HORIZON, alpha=.05):
        low, high = noise
        if not 0.0 <= low <= high <= 0.5 or not 0.0 < alpha < 1.0 or horizon < 2:
            raise ValueError('require a calibrated error interval, horizon and test level')
        self.noise, self.horizon, self.threshold = (low, high), horizon, -log(alpha)
        self.log_wealth = dict.fromkeys(WORLDS, 0.0)
        self.observed_positive = False

    def nominate(self):
        """Nominate a unique compatible law after seeing a positive protected return."""
        if self.observed_positive and len(self.log_wealth) == 1:
            return next(iter(self.log_wealth))
        return None

    def observe(self, path, category):
        valid_path = all(parity in (0, 1) and command in MOVES for parity, command in path)
        if len(path) != self.horizon or category not in (0, 1, 2) or not valid_path:
            raise ValueError('require a complete reported-parity and executed-command trace with a valid payoff category')
        if not self.log_wealth:
            return False
        midpoint = mean(self.noise)
        nominal = [
            category_upper(tuple(correctness_intervals(path, law, (midpoint, midpoint))), category)
            for law in self.log_wealth
        ]
        predictor = 0.95 * mean(nominal) + 0.05 / 3
        retained = {}
        for world, wealth in self.log_wealth.items():
            upper = category_upper(tuple(correctness_intervals(path, world, self.noise)), category)
            updated = wealth + log(predictor) - log(upper) if upper else inf
            if updated < self.threshold:
                retained[world] = updated
        self.log_wealth = retained
        self.observed_positive |= category > 0
        return bool(retained)

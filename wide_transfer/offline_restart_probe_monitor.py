"""Monitor a fixed protected-outcome law without letting old evidence mask a change."""

from math import exp, isnan, log, log1p
from statistics import mean

from wide_transfer.offline_noisy_probe_evidence import category_upper, correctness_intervals
from wide_transfer.offline_protected_query_design import HORIZON, MOVES, WORLDS


def log_add(left, right):
    if left == right:
        if left == float('-inf'):
            return left
        return left + log(2.0)
    larger, smaller = max(left, right), min(left, right)
    return larger + log1p(exp(smaller - larger))


class RestartingEvidence:
    """Mix one evidence process per possible change time, with total initial weight one."""

    def __init__(self, alpha=0.05):
        if not 0.0 < alpha < 1.0:
            raise ValueError('require a false alarm level strictly between zero and one')
        self.threshold = -log(alpha)
        self.clock = 0
        self.started = float('-inf')
        self.alarm = None

    def observe(self, log_factor):
        """Add one predictable e-factor and return the evidence after this query in log units."""
        if self.alarm is not None:
            raise ValueError('stop the checked process after the first alarm')
        if isnan(log_factor):
            raise ValueError('the observed e-factor must have a defined logarithm')
        self.clock += 1
        log_weight = -log(self.clock) - log(self.clock + 1)
        self.started = log_add(self.started, log_weight) + log_factor
        log_total = log_add(self.started, -log(self.clock + 1))
        if log_total >= self.threshold:
            self.alarm = self.clock
        return log_total


def bounded_decline_log_factor(value, floor, fraction=0.5):
    """Test a lower bound on the conditional mean of a protected score scaled to [0, 1]."""
    if not (0.0 <= value <= 1.0 and 0.0 <= floor < 1.0 and 0.0 < fraction < 1.0):
        raise ValueError('provide a bounded score, a mean floor below one and a betting fraction')
    return log1p(fraction * (floor - value) / (1.0 - floor))


def protected_log_factor(path, category, incumbent, noise, *, horizon=HORIZON):
    """Score an authenticated protected outcome against the incumbent's noise envelope."""
    low, high = noise
    valid_path = all(parity in (0, 1) and command in MOVES for parity, command in path)
    if (len(path) != horizon or horizon < 2 or not valid_path or category not in (0, 1, 2)
            or incumbent not in WORLDS or not 0.0 <= low <= high <= 0.5):
        raise ValueError('require a complete path, calibrated noise interval and a payoff category')
    bounds = tuple(correctness_intervals(path, incumbent, noise))
    null_upper = category_upper(bounds, category)
    if not null_upper:
        return float('inf')
    midpoint = mean(noise)
    alternatives = [
        category_upper(tuple(correctness_intervals(path, law, (midpoint, midpoint))), category)
        for law in WORLDS if law != incumbent
    ]
    predictive = 0.95 * mean(alternatives) + 0.05 / 3
    return log(predictive) - log(null_upper)

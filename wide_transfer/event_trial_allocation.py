"""Allocate event trials to candidates that still need matched interventions."""

from math import comb
from random import Random

from wide_transfer.compose_decisions_transfer import controller
from wide_transfer.event_marker_bank import decision
from wide_transfer.event_timed_repair import (
    CHALLENGE_EPISODES, DISCOVERY_EPISODES, MAX_PATTERNS, MINIMUM_OCCURRENCES, RESERVE, SCREEN_EPISODES,
    search_window,
)
from wide_transfer.recourse_substitute import compile_program as scheduled_program
from wide_transfer.relative_monitor_transfer import checked_return
from wide_transfer.shared_event_log import best, compatibility, logger_bank, reveal


def overlap(policies, paths, horizon):
    """Forecast the probability that a logger supplies an executed match."""
    signatures = [tuple(decision(policy.base, path, horizon) for policy in policies) for path in paths]
    width = len(policies)
    return tuple(tuple(sum(row[candidate] is not None and row[candidate] == row[logger] for row in signatures)
                       / len(signatures) for logger in range(width)) for candidate in range(width))


def mass(budget, hits, probability):
    if not 0 <= hits <= budget:
        return 0.
    return comb(budget, hits) * probability**hits * (1. - probability)**(budget - hits)


def allocation(matrix, matches, remaining):
    """Maximize expected threshold crossings from the current trial."""
    width = len(matches)
    pivotal = tuple(mass(remaining - 1, MINIMUM_OCCURRENCES - count - 1, sum(row) / width)
                    for count, row in zip(matches, matrix, strict=True))
    scores = tuple(sum(weight * chance for weight, chance in zip(pivotal, choices, strict=True))
                   for choices in zip(*matrix, strict=True))
    selected = max(range(width), key=scores.__getitem__)
    return tuple(1 + width * (index == selected and scores[selected] > 0.) for index in range(width))


class EventLog:
    """Record conditional assignment weights and accumulate path credits."""

    def __init__(self, policies, paths, horizon, seed):
        self.policies, self.horizon = policies, horizon
        width = len(policies)
        self.trials = min(MAX_PATTERNS, width) * SCREEN_EPISODES
        self.matrix = overlap(policies, paths, horizon)
        self.rng = Random(f'event-trial-allocation:{seed}')
        self.counts, self.exposures = [0] * width, [0] * width
        self.totals, self.weights, self.minima = [0.] * width, [0.] * width, [1.] * width

    def assign(self, remaining):
        weights = allocation(self.matrix, self.exposures, remaining)
        ticket = self.rng.randrange(sum(weights))
        for index, weight in enumerate(weights):
            if ticket < weight:
                return index, weights
            ticket -= weight
        raise ValueError('the assignment ticket fell outside the logging mixture')

    def add(self, assigned, weights, path, value):
        indices, exposed = compatibility(self.policies, path, assigned, self.horizon)
        inverse = sum(weights) / sum(weights[index] for index in indices)
        for index in indices:
            self.counts[index] += 1
            self.exposures[index] += exposed
            self.totals[index] += inverse * value
            self.weights[index] += inverse
            self.minima[index] = min(self.minima[index], value)

    def estimates(self):
        averages = tuple(total / weight if weight else None for total, weight in zip(self.totals, self.weights, strict=True))
        return dict(means=averages, matches=tuple(self.counts), exposures=tuple(self.exposures), minima=tuple(self.minima))

    def replay(self, log):
        if len(log) != self.trials:
            raise ValueError('the event log changed the number of registered trials')
        for remaining, (assigned, weights, path, value) in zip(range(self.trials, 0, -1), log, strict=True):
            if (type(assigned) is not int or any(type(weight) is not int for weight in weights)
                    or self.assign(remaining) != (assigned, tuple(weights))):
                raise ValueError('the history does not reproduce the frozen event allocation')
            self.add(assigned, weights, path, value)
        return self.estimates()


def collect(window, reference, program, seed, floor, score):
    horizon = window.interface.horizon
    span = search_window(program, horizon)
    if span is None or window.spent + RESERVE * window.cap > window.deadline:
        return None
    start = window.spent
    plan = program[0]
    prefix = controller(reference, plan[:-1])
    paths = [reveal(checked_return(window, prefix, floor, score, True)[0]) for _ in range(DISCOVERY_EPISODES)]
    patterns, policies = logger_bank(reference, plan, horizon, paths, span)
    screening = EventLog(policies, paths, horizon, seed)
    baseline, log, challenged = [], [], []
    if policies:
        scheduled = scheduled_program(reference, program)
        baseline = [checked_return(window, scheduled, floor, score, True)[1] for _ in range(SCREEN_EPISODES)]
        for remaining in range(screening.trials, 0, -1):
            assigned, weights = screening.assign(remaining)
            trial, value = checked_return(window, policies[assigned], floor, score, True)
            path = reveal(trial)
            screening.add(assigned, weights, path, value)
            log.append((assigned, weights, path, value))
    estimates = screening.estimates()
    winner = best(baseline, estimates, floor)
    if winner is not None:
        window.environment.set_challenge(True)
        try:
            challenged = [checked_return(window, policies[winner], floor, score, True)[1]
                          for _ in range(CHALLENGE_EPISODES)]
        finally:
            window.environment.set_challenge(False)
    return dict(window=span, paths=paths, patterns=patterns, baseline=baseline, log=log, estimates=estimates,
                winner=winner, challenged=challenged, interactions=window.spent - start)

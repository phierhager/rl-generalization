"""Screen event rules using one randomized log of shared command paths."""

from random import Random
from statistics import mean

from wide_transfer.compose_decisions_transfer import controller
from wide_transfer.event_marker_bank import decision, diverse_patterns
from wide_transfer.event_timed_repair import (
    CHALLENGE_EPISODES, DISCOVERY_EPISODES, EVENT, MAX_PATTERNS, MINIMUM_LIFT, MINIMUM_OCCURRENCES, RESERVE, SCREEN_EPISODES,
    compile_program, search_window,
)
from wide_transfer.recourse_substitute import compile_program as scheduled_program
from wide_transfer.relative_monitor_transfer import checked_return


ARMS = ('separate_event_trials', 'shared_event_log')
MAX_LOGGERS = 9
LOGGED_EPISODES = MAX_PATTERNS * SCREEN_EPISODES


def reveal(trial):
    if not trial.trace:
        return ()
    return (trial.observation, *(outcome.observation for _, _, outcome in trial.trace[:-1]))


def logger_bank(reference, plan, horizon, paths, window):
    patterns = diverse_patterns(reference, plan, horizon, paths, window, MAX_LOGGERS)
    policies = tuple(compile_program(reference, (plan, (EVENT, *window, *pattern)), horizon) for pattern in patterns)
    return patterns, policies


def compatibility(policies, path, assigned, horizon):
    """Identify fixed rules that produce the realized commands with a shared suffix."""
    signatures = tuple(decision(policy.base, path, horizon) for policy in policies)
    actual = signatures[assigned]
    matching = tuple(index for index, signature in enumerate(signatures) if actual == signature)
    return matching, actual is not None


def estimate(policies, log, horizon):
    totals = [0.] * len(policies)
    weights = [0.] * len(policies)
    matches = [0] * len(policies)
    exposures = [0] * len(policies)
    minima = [1.] * len(policies)
    for assigned, path, value in log:
        matching, exposed = compatibility(policies, path, assigned, horizon)
        weight = 1. / len(matching)
        for index in matching:
            totals[index] += weight * value
            weights[index] += weight
            matches[index] += 1
            exposures[index] += exposed
            minima[index] = min(minima[index], value)
    estimates = tuple(total / weight if weight else None for total, weight in zip(totals, weights, strict=True))
    return dict(means=estimates, matches=tuple(matches), exposures=tuple(exposures), minima=tuple(minima))


def best(baseline, estimate, floor):
    if not baseline:
        return None
    threshold = mean(baseline) + MINIMUM_LIFT
    settings = zip(estimate['means'], estimate['exposures'], estimate['minima'], strict=True)
    eligible = {index: value for index, (value, count, minimum) in enumerate(settings)
                if value is not None and count >= MINIMUM_OCCURRENCES and minimum >= floor and value > threshold}
    return max(eligible, key=eligible.get, default=None)


def assignments(seed, count):
    source = Random(f'shared-event-trials:{seed}')
    trials = min(MAX_PATTERNS, count) * SCREEN_EPISODES
    return tuple(source.randrange(count) for _ in range(trials))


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
    baseline, log, challenged = [], [], []
    if policies:
        scheduled = scheduled_program(reference, program)
        baseline = [checked_return(window, scheduled, floor, score, True)[1] for _ in range(SCREEN_EPISODES)]
        for assigned in assignments(seed, len(policies)):
            trial, value = checked_return(window, policies[assigned], floor, score, True)
            log.append((assigned, reveal(trial), value))
    estimates = estimate(policies, log, horizon)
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

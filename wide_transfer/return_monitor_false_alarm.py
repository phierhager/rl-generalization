"""Compute first-lease alarms after positive audits in a stationary task."""

import argparse
import csv
from functools import cache
from math import ceil, log
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

from online_study.learning import ALPHA, BET_FRACTIONS


AUDIT = 1024
LEASE = 1024
REFERENCE_COST = 8
ATTEMPT = 32769
TAIL = ALPHA / (2 * ATTEMPT * (ATTEMPT + 1))
RETURN_TAIL = .01
FLOOR = .25
BUFFER = .15 / (1 - FLOOR)
PRECISION = 2. ** -24
LOG_INACTIVE = np.log1p(-BET_FRACTIONS)


@cache
def evidence(trials, hits, null):
    log_active = np.log(1 - BET_FRACTIONS + BET_FRACTIONS / null)
    return logsumexp(hits * log_active + (trials - hits) * LOG_INACTIVE) - log(len(BET_FRACTIONS))


@cache
def proofs(success, episodes):
    """Return (episode count, successes, probability) at each first proof."""
    remaining = np.zeros(episodes + 1)
    remaining[0] = 1.
    completed = []
    for trials in range(1, episodes + 1):
        next_remaining = np.zeros(episodes + 1)
        for hits in np.flatnonzero(remaining):
            mass = remaining[hits]
            next_remaining[hits] += mass * (1 - success)
            # The frozen bisection has a positive endpoint exactly when its
            # test rejects at the first positive point of its dyadic grid.
            if evidence(trials, hits + 1, PRECISION) > -log(TAIL):
                completed.append((trials, hits + 1, mass * success))
            else:
                next_remaining[hits + 1] += mass * success
        remaining = next_remaining
    return completed


@cache
def alarm_probability(success, episodes, required_success):
    """Remove paths that cross the return threshold at each possible alarm time."""
    if required_success == 0.:
        return 0.
    remaining = np.zeros(episodes + 1)
    remaining[0] = 1.
    for trials in range(1, episodes + 1):
        updated = remaining * success
        updated[1:] += remaining[:-1] * (1 - success)
        for failures in range(1, trials + 1):
            if evidence(trials, failures, 1 - required_success) > -log(RETURN_TAIL):
                updated[failures] = 0.
        remaining = updated
    return float(np.clip(1 - remaining.sum(), 0., 1.))


def report(output):
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("episode_cost", "previous_success", "next_success", "proof_probability",
                         "optimistic_anchor_given_proof", "alarm_given_proof", "known_mean_anchor_alarm"))
        for cost in (16, 32, 82):
            for success in (.20, .40, .60, .80, .92):
                distribution = proofs(success, (AUDIT - REFERENCE_COST) // cost)
                certified = sum(mass for _, _, mass in distribution)
                anchors = [(max(0., hits / trials - BUFFER), mass) for trials, hits, mass in distribution]
                optimistic = sum(mass for rate, mass in anchors if rate > success + 1e-12) / certified
                length = ceil(LEASE / cost)
                for next_success in (success, round(success - .15, 2)):
                    alarm = sum(mass * alarm_probability(next_success, length, rate)
                                for rate, mass in anchors) / certified
                    calibrated = alarm_probability(next_success, length, max(0., success - BUFFER))
                    writer.writerow((cost, success, next_success, *(f"{value:.12f}" for value in
                                    (min(1., certified), optimistic, alarm, calibrated))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    report(parser.parse_args().output)

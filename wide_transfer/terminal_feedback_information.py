"""Compare terminal-only and decision-level feedback in an exact finite experiment."""

import argparse
from itertools import product
from math import ceil, log, sqrt
from pathlib import Path

from scipy.stats import binom

from confirmatory.study import write_csv


SIGNAL, TARGET = .25, .80


def binary_kl(first, second):
    return first * log(first / second) + (1. - first) * log((1. - first) / (1. - second))


def neighboring_information(decisions):
    pairs = ((.5 + SIGNAL * score / decisions, .5 + SIGNAL * (score + 2) / decisions)
             for score in range(-decisions, decisions, 2))
    return max(max(binary_kl(first, second), binary_kl(second, first)) for first, second in pairs)


def signed_majority(success, episodes):
    midpoint = episodes // 2
    error = binom.cdf((episodes - 1) // 2, episodes, success)
    if not episodes % 2:
        error += .5 * binom.pmf(midpoint, episodes, success)
    return 1. - 2. * error


def sufficient_episodes(success):
    low, high = 0, 1
    while signed_majority(success, high) < TARGET:
        high *= 2
    while high - low > 1:
        middle = (high + low) // 2
        if signed_majority(success, middle) >= TARGET:
            high = middle
        else:
            low = middle
    return high


def evaluate(decisions, episodes):
    information = neighboring_information(decisions)
    upper = min(1., sqrt(.5 * episodes * information))
    terminal = signed_majority(.5 + SIGNAL / decisions, episodes)
    revealed = signed_majority(.5 + SIGNAL, episodes)
    if terminal > upper + 1.e-12:
        raise ValueError('the explicit terminal estimator violated the information upper bound')
    return dict(decisions=decisions, episodes=episodes, signal=SIGNAL, max_neighbor_kl=information,
                terminal_oracle_fraction_upper=upper, randomized_terminal_gain=terminal, action_feedback_gain=revealed,
                terminal_80_episode_lower=ceil(2. * TARGET ** 2 / information),
                randomized_terminal_80_episodes=sufficient_episodes(.5 + SIGNAL / decisions),
                action_feedback_80_episodes=sufficient_episodes(.5 + SIGNAL))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    measures = [evaluate(decisions, episodes) for decisions, episodes in product((2, 4, 8, 16, 32, 64), (24, 48, 96, 256, 1024))]
    write_csv(args.output, measures)

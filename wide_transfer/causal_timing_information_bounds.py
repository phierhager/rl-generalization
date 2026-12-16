"""Exact information calculations for the controlled queue and resource matching."""

import argparse
from fractions import Fraction
from math import comb
from pathlib import Path

from confirmatory.study import write_csv


LOTS = 7
FLIP_AFTER_COMMIT = Fraction(32, 100)
REPLY_ERROR = Fraction(6, 1000)
ITEMS = 8


def queue_credit(first_correct, later_correct):
    """Expected terminal credit when six of seven commitments are required."""
    none_wrong = later_correct ** (LOTS - 1)
    one_later_wrong = (LOTS - 1) * later_correct ** (LOTS - 2) * (1 - later_correct)
    return first_correct * (none_wrong + Fraction(LOTS - 1, LOTS) * one_later_wrong) + (
        1 - first_correct
    ) * Fraction(LOTS - 1, LOTS) * none_wrong


def orientation_error(episodes):
    """Minimax orientation error with six forced-command links per complete reset."""
    links = episodes * (LOTS - 1)
    probability = FLIP_AFTER_COMMIT * (1 - REPLY_ERROR) + (1 - FLIP_AFTER_COMMIT) * REPLY_ERROR

    def mass(positive):
        return comb(links, positive) * probability ** positive * (1 - probability) ** (links - positive)

    return sum(mass(positive) for positive in range(links // 2 + 1, links + 1)) + mass(links // 2) / 2


def matching_probabilities():
    """Compute feasibility without observing graph edges or weights."""
    derangements = [1, 0]
    for count in range(2, ITEMS + 1):
        derangements.append((count - 1) * (derangements[-1] + derangements[-2]))
    feasible = [Fraction(value, (ITEMS - 1) ** count) for count, value in enumerate(derangements)]
    half = ITEMS // 2

    def fixed(left):
        return sum(Fraction(comb(left, overlap) * comb(ITEMS - left, half - overlap), comb(ITEMS, half))
                   * feasible[half + left - 2 * overlap]
                   for overlap in range(max(0, left - half), min(left, half) + 1))

    balanced = max(map(fixed, range(ITEMS + 1)))
    uniform = sum(Fraction(comb(ITEMS, count), 2 ** ITEMS) * value for count, value in enumerate(feasible))
    return balanced, uniform


def evidence():
    balanced, uniform = matching_probabilities()
    gain = dict(
        reply_presence_known_law=queue_credit(Fraction(1, 2), 1 - FLIP_AFTER_COMMIT),
        reply_timing_known_law=queue_credit(1 - REPLY_ERROR, 1 - REPLY_ERROR),
        worst_objective_before_terminal_returns=Fraction(1, 2),
        matching_best_blind_feasibility=balanced,
        matching_uniform_blind_feasibility=uniform,
    )
    yield from (dict(quantity=name, episodes=None, links=None, value=float(value)) for name, value in gain.items())
    for episodes in range(1, 9):
        yield dict(quantity='forced_command_orientation_error', episodes=episodes,
                   links=episodes * (LOTS - 1), value=float(orientation_error(episodes)))
    yield dict(quantity='matching_uniform_no_feasible_scout', episodes=12, links=None, value=float((1 - uniform) ** 12))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    write_csv(args.output, list(evidence()))

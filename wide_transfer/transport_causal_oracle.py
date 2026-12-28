"""Calculate causal oracle bounds without changing the sealed qualification."""

import argparse
from functools import cache
from math import ceil, floor as round_down
from pathlib import Path
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from wide_transfer.panel import REGIMES
from wide_transfer.transport_panel_bargaining import (ROUNDS, acceptance, counteroffer, leftover, objective, offers,
                                                    reservation, setup, utility)
from wide_transfer.transport_panel_cache import FOLLOWING, MISSES, PAGES, REQUESTS, SET_INDEX, SETS, payout
from wide_transfer.transport_response_panel import FAMILIES, lock


TASKS = ("hidden_workload_cache", "open_spiel_bargaining")
HOT_PAGES = ((0, 2, 4, 7), (1, 3, 5, 6))
HOT_MASS = np.array((5, 3, 2, 1), dtype=float) / 11
RESOLUTIONS = (8, 16)


def requests(law):
    concentration = .79 if law == "dynamics" else .92
    distribution = np.full((2, PAGES), (1 - concentration) / PAGES)
    for mode, hot in enumerate(HOT_PAGES):
        distribution[mode, list(hot)] += concentration * HOT_MASS
    return distribution


def delay_bins(page, law, units, conservative):
    weight = (.55 if page in (0, 3, 5, 7) else 1.45) if law == "objective" else 1.
    left, right = .88 * weight * units, 1.12 * weight * units
    shifts = []
    for i in range(round_down(left), ceil(right)):
        overlap = min(right, i + 1) - max(left, i)
        if overlap > 0:
            shifts.append((i + int(conservative), overlap / (right - left)))
    return tuple(shifts)


def cache_value(law, units, conservative, steps=REQUESTS):
    """Augment public observations with the current workload mode and paid latency."""
    floor = FAMILIES["hidden_workload_cache"].baseline
    last = ceil(.86 * REQUESTS * units)
    bins = np.arange(last + 1)
    terminal = np.asarray([payout(index / units, floor) for index in bins])
    value = np.broadcast_to(terminal, (2, len(SETS), len(bins))).copy()
    probabilities = requests(law)
    flip = .17 if law == "dynamics" else .07
    offsets = [[(np.minimum(last, bins + shift), weight) for shift, weight in delay_bins(page, law, units, conservative)]
               for page in range(PAGES)]
    for _ in range(steps):
        by_arrived_mode = np.zeros_like(value)
        for page, legal in enumerate(FOLLOWING):
            following = value[:, legal].max(axis=2)
            if_miss = sum(weight * following[:, :, positions] for positions, weight in offsets[page])
            selected = np.where(MISSES[page, None, :, None], if_miss, following)
            by_arrived_mode += probabilities[:, page, None, None] * selected
        value = (1 - flip) * by_arrived_mode + flip * by_arrived_mode[::-1]
    return float(value[:, SET_INDEX[0], 0].mean())


@cache
def bargaining_value(pool, parties, law):
    """Let the evaluator see private values and remove random early termination."""
    first, second = parties
    value = 0.
    potential = [(utility(second, leftover(pool, allocation)),
                  objective(utility(first, allocation), utility(second, leftover(pool, allocation)), law))
                 for allocation in offers(pool)]
    for turn in range(ROUNDS, 0, -1):
        minimum = reservation(turn, law)
        accepted = [reward for other, reward in potential if other >= minimum]
        propose = acceptance(law) * max(accepted) + (1. - acceptance(law)) * value if accepted else value
        take = 0.
        if turn > 1:
            pending = counteroffer(pool, second, reservation(turn - 1, law))
            take = objective(utility(first, leftover(pool, pending)), utility(second, pending), law)
        value = max(value, propose, take)
    return value


def study(family, output):
    seal = lock()
    rows = []
    floor = FAMILIES[family].baseline
    for law in REGIMES:
        if family == "hidden_workload_cache":
            for units in RESOLUTIONS:
                lower, upper = (cache_value(law, units, conservative) for conservative in (True, False))
                if not floor <= lower <= upper <= 1. + 1e-12:
                    raise ValueError("rounded cache values did not form an oracle bracket")
                rows.append(dict(family=family, regime=law, cost_resolution=1 / units, lower=lower, upper=min(1., upper), lock=seal))
        else:
            _, types, _, _ = setup()
            values = [bargaining_value(pool, parties, law) for pool, choices in types.items() for parties in choices]
            upper = floor + (1. - floor) * mean(values)
            if not floor <= upper <= 1.:
                raise ValueError("the negotiation oracle upper bound exceeds its real payout scale")
            rows.append(dict(family=family, regime=law, cost_resolution=None, lower=None, upper=upper, lock=seal))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "causal-oracle.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=TASKS, required=True)
    parser.add_argument("--output", type=Path, required=True)
    study(**vars(parser.parse_args()))

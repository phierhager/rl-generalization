"""Solve the registered Yacht payoff exactly under each public information law."""

import argparse
from functools import cache
from itertools import combinations_with_replacement
from pathlib import Path

import numpy as np

from confirmatory.study import write_csv
from wide_transfer.adaptive_novel_panel import lock
from wide_transfer.adaptive_panel_yacht import CATEGORIES, COMBINATIONS, DICE, FACES, POINTS, dice_weights, score_table
from wide_transfer.panel import REGIMES


FAMILY = "open_spiel_yacht"


@cache
def multisets(size):
    return tuple(combinations_with_replacement(FACES, size))


def rerolls(width, masses):
    live = multisets(width)
    kept = tuple(item for count in range(width) for item in multisets(count))
    kept_index = {values: index for index, values in enumerate(kept)}
    live_index = {values: index for index, values in enumerate(live)}
    frequency = {}
    for count in range(1, width + 1):
        mass = {values: 0. for values in multisets(count)}
        for values, probability in frequency.get(count - 1, {(): 1.}).items():
            for face, chance in zip(FACES, masses, strict=True):
                mass[tuple(sorted((*values, face)))] += probability * chance
        frequency[count] = mass
    transition = np.zeros((len(kept), len(live)))
    for i, values in enumerate(kept):
        for added, probability in frequency[width - len(values)].items():
            transition[i, live_index[tuple(sorted((*values, *added)))]] = probability
    choices = np.asarray([[kept_index[tuple(dice for i, dice in enumerate(values) if mask & (1 << i))]
                           for mask in range((1 << width) - 1)] for values in live], dtype=np.intp)
    if not np.allclose(transition.sum(axis=1), 1., atol=1e-14, rtol=0.):
        raise ValueError("the public dice transition is not stochastic")
    return live, transition, choices


def available_scores(live, masked, combinations):
    hidden = FACES if masked else (None,)
    scores = np.asarray([[score_table(values if face is None else tuple(sorted((*values, face)))) for face in hidden]
                         for values in live], dtype=np.int16)
    if combinations:
        scores[:, :, :6] = 0
    if scores.min() < 0:
        raise ValueError("a native Yacht score was missing from the solved game")
    return scores


def solve(law):
    if law not in REGIMES:
        raise ValueError("the Yacht comparator requires a registered pure law")
    masked = law == "observation"
    limit = COMBINATIONS if law == "objective" else POINTS
    needed = np.arange(limit + 1, dtype=np.int16)
    weights = dice_weights(law)
    masses = tuple(weight / sum(weights) for weight in weights)
    live, transition, choices = rerolls(DICE - int(masked), masses)
    scores = available_scores(live, masked, law == "objective")
    score_index = np.maximum(0, needed - scores[..., None])
    subsets = 1 << CATEGORIES
    chance_to_win = np.zeros((subsets, limit + 1))
    chance_to_win[0, 0] = 1.
    for mask in range(1, subsets):
        choose_score = np.zeros((len(live), limit + 1))
        for category in range(CATEGORIES):
            bit = 1 << category
            if mask & bit:
                continuation = chance_to_win[mask ^ bit][score_index[:, :, category]]
                np.maximum(choose_score, continuation.mean(axis=1), out=choose_score)
        second_roll = np.maximum(choose_score, (transition @ choose_score)[choices].max(axis=1))
        first_roll = np.maximum(choose_score, (transition @ second_roll)[choices].max(axis=1))
        chance_to_win[mask] = transition[0] @ first_roll
    if (not np.allclose(chance_to_win[:, 0], 1., atol=1e-12, rtol=0.)
            or np.any(np.diff(chance_to_win, axis=1) > 1e-12)
            or not np.all((-1e-12 <= chance_to_win) & (chance_to_win <= 1. + 1e-12))):
        raise ValueError("the exact Yacht recursion violated its boundary or monotonicity")
    return float(chance_to_win[-1, limit])


def study(law, output):
    seal = lock()
    solved_law = "stationary" if law == "actions" else law
    probability = solve(solved_law)
    probability = round(probability, 12)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "oracle.csv", [dict(family=FAMILY, regime=law, visible_dice=DICE - int(law == "observation"),
                                           score_threshold=COMBINATIONS if law == "objective" else POINTS,
                                           public_success=probability, expected_payout=.25 + .75 * probability, lock=seal)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--law", choices=REGIMES, required=True)
    parser.add_argument("--output", type=Path, required=True)
    study(**vars(parser.parse_args()))

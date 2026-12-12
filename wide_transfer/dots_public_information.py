"""Compute a same-information oracle for masked Dots and Boxes."""

import argparse
from collections import defaultdict
from fractions import Fraction
from functools import cache
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer.certified_feedback_switch_study import WITNESS_DRAWS
from wide_transfer.panel import REGIMES
from wide_transfer.temporal_portfolio_dots import ACTIONS, BOARD, COLS, exact_payout, legal, step, won
from wide_transfer.temporal_portfolio_panel import FAMILIES, NativeEpisodes, feasible_values, lock
from wide_transfer.transport_learner import CheckedTrials


REGIME = "observation"
START = (((0, 0, 0, 0), Fraction(1)),)
VISIBLE_EDGES = sum(1 << edge for edge in ACTIONS if edge % 3 != 1)


def observed(position):
    board, first, second, _ = position
    return board & VISIBLE_EDGES, first, second


@cache
def opponent_rollout(position):
    board, _, _, player = position
    if board == BOARD or player == 0:
        return ((position, Fraction(1)),)
    probabilities = defaultdict(Fraction)
    commands = legal(board)
    for command in commands:
        for following, mass in opponent_rollout(step(*position, command)):
            probabilities[following] += mass / len(commands)
    return tuple(sorted(probabilities.items()))


@cache
def branch(belief, command):
    states = defaultdict(lambda: defaultdict(Fraction))
    rewarded = Fraction()
    for position, probability in belief:
        if command not in legal(position[0]):
            continue
        for following, chance in opponent_rollout(step(*position, command)):
            mass = probability * chance
            if following[0] == BOARD:
                rewarded += mass * won(*following[1:3], REGIME)
            else:
                states[observed(following)][following] += mass
    outputs = []
    for cue, positions in sorted(states.items()):
        total = sum(positions.values())
        posterior = tuple((state, p / total) for state, p in sorted(positions.items()))
        outputs.append((cue, total, posterior))
    return rewarded, tuple(outputs)


@cache
def optimum(belief):
    choices = set(command for position, _ in belief for command in legal(position[0]))
    results = []
    for command in sorted(choices):
        immediate, continuations = branch(belief, command)
        value = immediate + sum(probability * optimum(next_belief)[0] for _, probability, next_belief in continuations)
        results.append((value, command))
    return max(results)


def public_fields(readout):
    edges, first, second = readout[:len(ACTIONS)], readout[len(ACTIONS):len(ACTIONS) + COLS], readout[-COLS:]
    return tuple(sum(1 << index for index, value in enumerate(part) if value == 1.) for part in (edges, first, second))


def replay(world, task):
    world.reset()
    belief = START
    while True:
        _, command = optimum(belief)
        _, outcome = world.step(command)
        if outcome.done:
            return outcome.reward
        cue = public_fields(task.encoder.previous)
        _, updates = branch(belief, command)
        belief = next(next_belief for response, _, next_belief in updates if response == cue)


def study(output):
    seal = lock()
    family = "dots_and_boxes"
    floor = FAMILIES[family].baseline
    success, first = optimum(START)
    exact = floor + (1 - floor) * float(success)
    privileged = exact_payout(REGIME, floor)
    if exact > privileged + 1e-14:
        raise ValueError("the public oracle exceeded the full-state optimum")
    rows = []
    for draw in WITNESS_DRAWS:
        native = NativeEpisodes(family, REGIME, 0, f"temporal-native-witness:{family}:{draw}")
        try:
            value = replay(CheckedTrials(native), native.task)
            if native.blocked or value not in (floor, 1.) or native.spent > native.interface.horizon + 1:
                raise ValueError("the masked same-information policy exceeded the registered interface")
            rows.append(dict(draw=draw, family=family, regime=REGIME, value=value, lock=seal))
        finally:
            native.close()
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    write_csv(output / "public-oracle.csv", [dict(family=family, regime=REGIME, draws=len(rows), exact=exact, state_oracle=privileged,
                                                 win_numerator=success.numerator, win_denominator=success.denominator,
                                                 first_action=first, value=mean(r["value"] for r in rows), lock=seal)])
    by_law = []
    for regime in REGIMES:
        value = exact_payout(regime, floor)
        if regime == REGIME:
            public, scores = exact, [r["value"] for r in rows]
        else:
            public = value
            scores = [feasible_values(family, regime, f"temporal-native-witness:{family}:{draw}", 1)[0] for draw in WITNESS_DRAWS]
        by_law.append(dict(family=family, regime=regime, draws=len(scores), expected_payout=public, state_oracle=value,
                           native_mean=mean(scores), lock=seal))
    write_csv(output / "public-oracle-by-law.csv", by_law)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    study(**vars(parser.parse_args()))

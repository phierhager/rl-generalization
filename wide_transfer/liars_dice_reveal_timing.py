"""Compute the value of knowing hidden rolls at different decision ages."""

import argparse
from collections import defaultdict
from functools import cache
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer.certified_feedback_switch_study import WITNESS_DRAWS
from wide_transfer.panel import REGIMES
from wide_transfer.structural_portfolio_liars_dice import ACTIONS, REMAP, SIDES, exact_payout, initial, opponent_weights, posterior, won
from wide_transfer.structural_portfolio_panel import FAMILIES, NativeEpisodes, lock
from wide_transfer.transport_learner import CheckedTrials


REVEALS = (0, 1, 2, 3, None)


@cache
def full_information(own, other, history, regime):
    state = initial(own, other)
    for action in history:
        state = state.child(action)
    if state.is_terminal():
        return float(won(state, regime)), None
    if state.current_player() == 1:
        value = sum(probability * full_information(own, other, (*history, action), regime)[0]
                    for action, probability in opponent_weights(state, regime))
        return value, None
    return max((full_information(own, other, (*history, action), regime)[0], action) for action in state.legal_actions())


@cache
def delayed_information(visible, history, regime, reveal):
    beliefs = posterior(visible, history, regime)
    exemplar = beliefs[0][0]
    if exemplar.is_terminal():
        return sum(probability * won(state, regime) for state, probability in beliefs), None
    if exemplar.current_player() == 0:
        if reveal is not None and len(history) // 2 >= reveal:
            return sum(probability * full_information(*state.history()[:2], history, regime)[0]
                       for state, probability in beliefs), None
        return max((delayed_information(visible, (*history, action), regime, reveal)[0], action)
                   for action in exemplar.legal_actions())
    choices = defaultdict(float)
    for state, mass in beliefs:
        for action, probability in opponent_weights(state, regime):
            choices[action] += mass * probability
    return sum(mass * delayed_information(visible, (*history, action), regime, reveal)[0]
               for action, mass in choices.items()), None


def expected_payout(regime, reveal, floor):
    observed = (None,) if regime == "observation" else tuple(range(SIDES))
    wins = mean(delayed_information(own, (), regime, reveal)[0] for own in observed)
    return floor + (1 - floor) * wins


def play(world, task, regime, reveal):
    world.reset()
    while not task.state.is_terminal():
        first, second, *history = task.state.history()
        visible = None if regime == "observation" else first
        if reveal is not None and len(history) // 2 >= reveal:
            _, action = full_information(first, second, tuple(history), regime)
        else:
            _, action = delayed_information(visible, tuple(history), regime, reveal)
        command = (action - REMAP) % len(ACTIONS) if regime == "actions" else action
        _, outcome = world.step(command)
        if outcome.done:
            return outcome.reward
    raise ValueError("the native information replay ended without a paid outcome")


def study(regime, output):
    seal = lock()
    family = "liars_dice"
    floor = FAMILIES[family].baseline
    values = tuple(expected_payout(regime, reveal, floor) for reveal in REVEALS)
    if any(left + 1e-14 < right for left, right in zip(values, values[1:])) or abs(values[-1] - exact_payout(regime, floor)) > 1e-14:
        raise ValueError("the timing comparison disagreed with information monotonicity or the sealed public oracle")
    rows, cells = [], []
    for reveal, exact in zip(REVEALS, values, strict=True):
        group = []
        for draw in WITNESS_DRAWS:
            environment = NativeEpisodes(family, regime, 0, f"structural-native-witness:{family}:{draw}")
            try:
                payout = play(CheckedTrials(environment), environment.task, regime, reveal)
                if environment.blocked or not floor <= payout <= 1 or environment.spent > environment.interface.horizon + 1:
                    raise ValueError("a comparison exceeded the native protected command envelope")
                group.append(dict(draw=draw, family=family, regime=regime, reveal=reveal, value=payout, exact=exact, lock=seal))
            finally:
                environment.close()
        rows.extend(group)
        cells.append(dict(family=family, regime=regime, reveal=reveal, draws=len(group), exact=exact,
                          value=mean(r["value"] for r in group), lock=seal))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    write_csv(output / "reveal.csv", cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--regime", choices=REGIMES, required=True)
    parser.add_argument("--output", type=Path, required=True)
    study(**vars(parser.parse_args()))

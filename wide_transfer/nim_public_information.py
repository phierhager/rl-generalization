"""Bound the value of the sealed sensor-masked Nim task under its public information."""

import argparse
from collections import Counter, defaultdict
from functools import cache, lru_cache
from itertools import product
from math import gcd, lcm
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer.checked_command_native_games import MAX_PILE, PILES, nim_after, nim_moves, nim_oracle
from wide_transfer.checked_command_panel import NativeEpisodes
from wide_transfer.checked_command_panel_lock import lock
from wide_transfer.public_readout_development import expose_public
from wide_transfer.transport_learner import CheckedTrials


FAMILY, REGIME = "open_spiel_nim", "observation"
DEPTHS = (0, 1, 2, 3)
POLICY_DEPTHS = (1, 2)
DRAWS = range(1057400, 1057464)


def view(piles):
    return piles[1::2]


def posterior(weighted):
    common = gcd(*weighted.values())
    return tuple(sorted((piles, weight // common) for piles, weight in weighted.items()))


@cache
def priors():
    groups = defaultdict(Counter)
    for piles in product(range(1, MAX_PILE + 1), repeat=PILES):
        groups[view(piles)][piles] += 1
    return {visible: posterior(weights) for visible, weights in groups.items()}


@lru_cache(maxsize=100_000)
def public_step(belief, command):
    playable = [(nim_after(piles, command), weight) for piles, weight in belief if command in nim_moves(piles)]
    scale = lcm(*(len(nim_moves(piles)) or 1 for piles, _ in playable))
    mass = scale * sum(weight for _, weight in belief)
    wins = 0
    unseen = defaultdict(Counter)
    for after, weight in playable:
        replies = nim_moves(after)
        if not replies:
            wins += scale * weight
            continue
        share = scale * weight // len(replies)
        for reply in replies:
            following = nim_after(after, reply)
            if any(following):
                unseen[view(following)][following] += share
    next_views = tuple((visible, sum(counts.values()), posterior(counts)) for visible, counts in sorted(unseen.items()))
    return wins, mass, next_views


@lru_cache(maxsize=300_000)
def relaxed(belief, public_turns):
    if public_turns == 0:
        total = sum(weight for _, weight in belief)
        return sum(weight * nim_oracle(piles, 0, False, False)[0] for piles, weight in belief) / total, None
    choices = sorted({command for piles, _ in belief for command in nim_moves(piles)})

    def value(command):
        wins, denominator, follow = public_step(belief, command)
        continuation = sum(weight * relaxed(next_belief, public_turns - 1)[0] for _, weight, next_belief in follow)
        return (wins + continuation) / denominator

    payoff, negative_command = max((value(command), -command) for command in choices)
    return payoff, -negative_command


@lru_cache(maxsize=150_000)
def public_policy_value(belief, depth):
    _, command = relaxed(belief, depth)
    wins, denominator, follow = public_step(belief, command)
    continuation = sum(weight * public_policy_value(next_belief, depth) for _, weight, next_belief in follow)
    return (wins + continuation) / denominator


def sample(draw, depth):
    environment = expose_public(NativeEpisodes(FAMILY, REGIME, 0, f"nim-public-information:{draw}"))
    try:
        world = CheckedTrials(environment)
        observation = world.reset()

        def read_public(obs):
            return tuple(map(int, obs.public[1:PILES:2]))

        visible = read_public(observation)
        belief = priors()[visible]
        initial_bound = relaxed(belief, DEPTHS[-1])[0]
        initial_value = public_policy_value(belief, depth)
        for _ in range(world.interface.horizon - 1):
            _, command = relaxed(belief, depth)
            _, outcome = world.step(command)
            if outcome.done:
                break
            visible = read_public(outcome.observation)
            _, _, follow = public_step(belief, command)
            belief = next(item for key, _, item in follow if key == visible)
        if not outcome.done or environment.blocked:
            raise ValueError("the public belief policy left the sealed native action horizon")
        return dict(family=FAMILY, regime=REGIME, draw=draw, policy_depth=depth, value=outcome.reward,
                    expected_public=.25 + .75 * initial_value, expected_upper=.25 + .75 * initial_bound,
                    success=outcome.reward > .25)
    finally:
        environment.close()


def study(output):
    seal = lock()
    prior = priors()
    # Each observed pair has the same number of uniformly drawn hidden initial pairs.
    policies = {}
    for depth in POLICY_DEPTHS:
        policies[depth] = mean(public_policy_value(belief, depth) for belief in prior.values())
        print(f"Expected public-policy win rate at depth {depth}: {policies[depth]:.9f}", flush=True)
    preferred = max(policies, key=policies.__getitem__)
    lower = policies[preferred]
    brackets = []
    for depth in DEPTHS:
        upper = mean(relaxed(belief, depth)[0] for belief in prior.values())
        if upper + 1e-12 < lower or (brackets and upper > brackets[-1]["win_upper"] + 1e-12):
            raise ValueError("revealing fewer hidden states increased the oracle bound")
        brackets.append(dict(family=FAMILY, regime=REGIME, public_turns=depth, policy_depth=preferred,
                             win_lower=lower, win_upper=upper,
                             payout_lower=.25 + .75 * lower, payout_upper=.25 + .75 * upper, lock=seal))
    rows = [sample(draw, preferred) for draw in DRAWS]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "nim-public-bracket.csv", brackets)
    write_csv(output / "policies.csv", [dict(depth=depth, win=value, payout=.25 + .75 * value) for depth, value in policies.items()])
    write_csv(output / "draws.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    study(**vars(parser.parse_args()))

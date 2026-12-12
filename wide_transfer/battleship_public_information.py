"""Compute the native Battleship optimum under the same public readout as the learner."""

import argparse
from collections import Counter, defaultdict
from functools import cache, lru_cache
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer.public_readout_development import expose_public
from wide_transfer.relative_feedback_battleship import CELLS, SHOTS, possible_fleets
from wide_transfer.relative_feedback_native_panel import NativeEpisodes, lock
from wide_transfer.transport_learner import CheckedTrials


FAMILY = "battleship"
MODES = ("stationary", "dynamics", "objective", "observation", "actions")
DRAWS = range(1058300, 1058364)
FLOOR = .25
SLIP = .15


def mask(values):
    return sum(1 << value for value in values)


def coordinates(bits):
    while bits:
        cell = bits & -bits
        yield cell.bit_length() - 1
        bits ^= cell


@cache
def placements():
    return tuple((mask(pair), mask(singleton)) for pair, singleton in possible_fleets())


@cache
def own_configurations():
    groups = defaultdict(set)
    for pair, singleton in placements():
        groups[pair | singleton].add(pair)
    return {total: tuple(sorted(pairs)) for total, pairs in groups.items()}


def own_shape(occupied):
    pairs = own_configurations()[occupied]
    if len(pairs) == 1:
        pair, = pairs
        order = (*coordinates(pair), *coordinates(occupied ^ pair))
        return (3,), order
    first, second = pairs
    order = (*coordinates(first ^ (first & second)), *coordinates(first & second), *coordinates(second ^ (first & second)))
    return (3, 6), order


@lru_cache(maxsize=60000)
def reports(shots, command, masked):
    target = 1 << command
    following = shots | target
    branches = Counter()
    for index, (pair, singleton) in enumerate(placements()):
        occupied = pair | singleton
        if following & occupied == occupied:
            branch = "win"
        elif masked:
            branch = "hidden"
        elif not target & occupied:
            branch = "W"
        elif target == singleton or following & pair == pair:
            branch = "S"
        else:
            branch = "H"
        branches[branch] |= 1 << index
    return tuple(branches.items())


@lru_cache(maxsize=4000)
def any_sunk(shots):
    return mask(index for index, (pair, singleton) in enumerate(placements())
                if shots & pair == pair or shots & singleton)


def own_intact(graph, struck):
    return sum(struck & pair != pair and not (struck & (7 ^ pair)) for pair in graph) / len(graph)


class PublicOracle:
    def __init__(self, regime):
        self.regime = regime
        self.masked = regime == "observation"
        self.full_goal = regime == "objective"
        self.slip = SLIP if regime == "dynamics" else 0.0
        self.plan = lru_cache(maxsize=280000)(self.optimize)

    def optimize(self, positions, belief, shots, struck):
        # At the start of turn t, the opponent has also used t distinct shots.
        remaining = CELLS - shots.bit_count()
        unhit = 7 ^ struck
        chance = [(struck | (1 << i), 1) for i in coordinates(unhit)]
        outside = remaining - unhit.bit_count()
        if outside:
            chance.append((struck, outside))
        chance = [(state, count / remaining) for state, count in chance if state != 7]
        final = shots.bit_count() + 1 == SHOTS
        total = belief.bit_count()
        candidates = []
        for command in coordinates(((1 << CELLS) - 1) ^ shots):
            following = shots | (1 << command)
            wins = 0.0
            for symbol, possible in reports(shots, command, self.masked):
                consistent = possible & belief
                if not consistent:
                    continue
                if symbol == "win":
                    wins += consistent.bit_count()
                elif final:
                    if not self.full_goal:
                        intact = sum(prob * own_intact(positions, state) for state, prob in chance)
                        wins += intact * (any_sunk(following) & consistent).bit_count()
                else:
                    wins += consistent.bit_count() * sum(prob * self.plan(positions, consistent, following, state)[0]
                                                         for state, prob in chance)
            candidates.append((wins / total, command))
        highest, command = max(candidates, key=lambda pair: (pair[0], -pair[1]))
        expected = (1 - self.slip) * highest + self.slip * mean(p[0] for p in candidates)
        return expected, command

    @staticmethod
    def prior():
        return (1 << len(placements())) - 1

    def population(self):
        shape_mass = Counter()
        for occupied, pairs in own_configurations().items():
            shape_mass[own_shape(occupied)[0]] += len(pairs)
        assert sum(shape_mass.values()) == len(placements())
        return sum(count * self.plan(shape, self.prior(), 0, 0)[0] for shape, count in shape_mass.items()) / len(placements())

    def replay(self, draw):
        environment = expose_public(NativeEpisodes(FAMILY, self.regime, 0, f"battleship-public-information:{draw}"))
        try:
            world = CheckedTrials(environment)
            visible = world.reset().public
            own = mask(cell for cell in range(CELLS) if visible[CELLS + cell] == 1)
            shape, order = own_shape(own)
            shots, struck, belief = 0, 0, self.prior()
            start_probability = self.plan(shape, belief, shots, struck)[0]
            for turn in range(SHOTS):
                physical = self.plan(shape, belief, shots, struck)[1]
                command = (physical - 3) % CELLS if self.regime == "actions" else physical
                _, outcome = world.step(command)
                if outcome.done:
                    break
                visible = outcome.observation.public
                updated = mask(i for i in range(CELLS) if visible[i] > 0)
                actual, = coordinates(updated ^ shots)
                symbol = "hidden" if self.masked else {1: "W", 2: "H", 3: "S"}[visible[actual]]
                belief &= dict(reports(shots, actual, self.masked))[symbol]
                if not belief:
                    raise ValueError("the native public reports contradicted the enumerated layout prior")
                shots = updated
                struck = mask(i for i, cell in enumerate(order) if visible[2 * CELLS + cell] == 1)
            if not outcome.done or environment.blocked:
                raise ValueError("the public-information witness left the protected native horizon")
            return dict(family=FAMILY, regime=self.regime, draw=draw, steps=turn + 1, success=outcome.reward > FLOOR,
                        payout=outcome.reward, expected=FLOOR + (1 - FLOOR) * start_probability)
        finally:
            environment.close()


def study(regime, output, smoke):
    seal = lock()
    oracle = PublicOracle(regime)
    probability = oracle.population()
    print(f"{regime} public-information optimal win probability {probability:.9f}", flush=True)
    rows = [oracle.replay(draw) for draw in (DRAWS[:4] if smoke else DRAWS)]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    write_csv(output / "battleship-public-information.csv", [dict(
        family=FAMILY, regime=regime, lock=seal, expected_win=probability,
        expected_payout=FLOOR + (1 - FLOOR) * probability, draws=len(rows),
        wins=sum(row["success"] for row in rows), mean_payout=mean(row["payout"] for row in rows),
        mean_steps=mean(row["steps"] for row in rows),
    )])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--regime", choices=MODES, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    study(**vars(parser.parse_args()))

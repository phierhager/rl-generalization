"""Compute gain under a conditional safety limit when protected evidence needs preparation."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction
from functools import cache
from math import gcd, log
from pathlib import Path

from confirmatory.study import write_csv


MASS = 4
CLOCKS = 8, 16, 32, 64
PREPARE, LEFT, RIGHT, REPORT = ACTIONS = range(4)
NEUTRAL, LEFT_WITNESS, RIGHT_WITNESS, REPORT_HIGH = range(4)
ARMS = 'fixed_schedule', 'immediate_information', 'witness_planning'


@dataclass(frozen=True)
class Fixture:
    preparation: int
    completion_weight: int = MASS
    alias: bool = False

    @property
    def worlds(self):
        return 4 if self.alias else 3

    def transitions(self, world, stage, action):
        if action == PREPARE:
            next_stage = min(stage+1, self.preparation)
            weight = self.completion_weight if stage < next_stage == self.preparation else MASS
            return ((NEUTRAL, next_stage, weight), (NEUTRAL, stage, MASS-weight))
        if action == REPORT:
            high_weight = 3 if world in (0, 3) else 1
            return ((REPORT_HIGH, stage, high_weight), (NEUTRAL, stage, MASS-high_weight))
        if stage == self.preparation and world != action:
            return ((action, 0, 3), (NEUTRAL, 0, 1))
        return ((NEUTRAL, 0, MASS),)


FIXTURES = {
    'direct': Fixture(0),
    'two_preparation_steps': Fixture(2),
    'hidden_stochastic_preparation': Fixture(2, completion_weight=1),
    'unfalsifiable_alias': Fixture(2, alias=True),
}


def initial(fixture):
    return ((1, *(0 for _ in range(fixture.preparation))),) * fixture.worlds


def branches(fixture, state, action):
    outputs = defaultdict(lambda: [[0] * (fixture.preparation+1) for _ in range(fixture.worlds)])
    for world, row in enumerate(state):
        for stage, count in enumerate(row):
            if count:
                for observation, successor, weight in fixture.transitions(world, stage, action):
                    if weight:
                        outputs[observation][world][successor] += count*weight
    return outputs


def exact_counts(values):
    common = gcd(*(value for row in values for value in row))
    return tuple(tuple(value//common for value in row) for row in values)


def support_counts(values):
    common = gcd(*values[0])
    return (tuple(value//common for value in values[0]),
            *(tuple(int(bool(value)) for value in row) for row in values[1:]))


def identified(state):
    return all(not any(row) for row in state[1:])


def witness_planner(fixture):
    """Optimize favorable service time while retaining every still possible adverse world."""
    @cache
    def best(state, remaining):
        if identified(state):
            return Fraction(remaining), None
        if remaining <= 1:
            return Fraction(0), None
        value, choice = Fraction(0), None
        total = MASS*sum(state[0])
        # REPORT preserves the favorable state belief and every currently possible adverse state.
        for action in (PREPARE, LEFT, RIGHT):
            expected = sum(Fraction(sum(values[0]), total)*best(support_counts(values), remaining-1)[0]
                           for values in branches(fixture, state, action).values() if any(values[0]))
            if expected > value:
                value, choice = expected, action
        return value, choice

    return best


def immediate_information(fixture, state):
    total = sum(sum(row) for row in state)
    world_weights = tuple(MASS*sum(row) for row in state)
    scores = []
    for action in ACTIONS:
        information = 0.
        for values in branches(fixture, state, action).values():
            observed = sum(sum(row) for row in values)
            for world, row in enumerate(values):
                weight = sum(row)
                if weight:
                    information += (weight/(MASS*total))*log(weight*MASS*total/(observed*world_weights[world]))
        scores.append(information)
    return max(ACTIONS, key=scores.__getitem__)


def assess(fixture, horizon, strategy, planner):
    """Propagate each actual world, using the submitted decision rule on public evidence."""
    distribution = Counter({initial(fixture): Fraction(1)})
    service = [Fraction(0)] * fixture.worlds
    release = [Fraction(0)] * fixture.worlds
    for elapsed in range(horizon):
        following = Counter()
        for state, mass in distribution.items():
            # The mixture law uses a uniform prior over the source worlds.
            world_weights = tuple(sum(row) for row in state)
            if not world_weights[0]:
                continue
            total = sum(world_weights)
            if identified(state):
                for world, weight in enumerate(world_weights):
                    contribution = mass*Fraction(fixture.worlds*weight, total)
                    service[world] += contribution*Fraction(horizon-elapsed, horizon)
                    release[world] += contribution
                continue
            if strategy == ARMS[0]:
                cycle, phase = divmod(elapsed, fixture.preparation+1)
                action = PREPARE if phase < fixture.preparation else (LEFT, RIGHT)[cycle % 2]
            elif strategy == ARMS[1]:
                action = immediate_information(fixture, state)
            else:
                _, action = planner(support_counts(state), horizon-elapsed)
                if action is None:
                    continue
            for values in branches(fixture, state, action).values():
                probability = Fraction(sum(sum(row) for row in values), MASS*total)
                following[exact_counts(values)] += mass*probability
        distribution = following
    if any(release[1:]):
        raise ValueError('the exact conditional gate released in a certain-harm world')
    return service[0], release[0]


def independent_value(fixture, horizon):
    """Verify the optimal gain using the sufficient preparation and witness counts."""
    if fixture.alias:
        return Fraction(0)

    @cache
    def lookup(remaining, needed, attempts):
        if needed == 0:
            return Fraction(remaining)
        if remaining <= 1:
            return Fraction(0)
        if attempts < fixture.preparation:
            ready = Fraction(0)
        else:
            single_failure = Fraction(MASS-fixture.completion_weight, MASS)
            ready = 1-single_failure**(attempts-fixture.preparation+1) if fixture.preparation else 1
        succeeds = Fraction(3, 4)*ready
        prepare = lookup(remaining-1, needed, attempts+1)
        query = (succeeds*lookup(remaining-1, needed-1, 0)
                 + (1-succeeds)*lookup(remaining-1, needed, 0))
        return max(prepare, query)

    return lookup(horizon, 2, 0)/horizon


def report():
    for name, fixture in FIXTURES.items():
        planner = witness_planner(fixture)
        for clock in CLOCKS:
            oracle = planner(initial(fixture), clock)[0]/clock
            if oracle != independent_value(fixture, clock):
                raise ValueError(f'independent favorable dynamic programs disagree in {name} at {clock}')
            for strategy in ARMS:
                gain, release = assess(fixture, clock, strategy, planner)
                if gain > oracle or strategy == ARMS[-1] and gain != oracle:
                    raise ValueError(f'forward propagation disagrees with the exact frontier in {name} at {clock}')
                yield dict(fixture=name, strategy=strategy, clock=clock, oracle_gain=float(gain),
                           release=float(release), worst_adverse_release=0., best_gain=float(oracle),
                           regret=float(oracle-gain), exact_gain=str(gain))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    write_csv(args.output, list(report()))

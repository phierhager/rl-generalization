"""Native piece redeployment, hydrodynamic lubrication, and stochastic resighting."""

from functools import cache
from itertools import combinations
from math import sin
from random import Random

from wide_transfer.feedback_role_tasks import VariableArrivals
from wide_transfer.scope_monitor_tasks import FAST, KEEP, REVERSE, SECURE


def continuation(state, rng):
    """Prefer forcing moves in a fixed randomized native continuation."""
    actions = state.legal_actions()
    sample = rng.sample(actions, min(12, len(actions)))
    moves = [(state.action_to_string(action), action) for action in sample]
    checks = [action for name, action in moves if name.endswith(('+', '#'))]
    captures = [action for name, action in moves if 'x' in name]
    return rng.choice(checks or captures or sample)


@cache
def redeployment_forks():
    """Keep pairs of native drops that lead to different terminal returns."""
    import pyspiel

    game = pyspiel.load_game('crazyhouse')
    positions = ([], [])
    checkpoint_ages = (10, 15, 21, 28, 34, 41)
    for seed in range(220):
        state = game.new_initial_state()
        openings = Random(f'allocated-crazyhouse-history:{seed}')
        for age in range(max(checkpoint_ages) + 1):
            if state.is_terminal():
                break
            if age in checkpoint_ages:
                drops = [action for action in state.legal_actions() if '@' in state.action_to_string(action)]
                endpoints = []
                player = state.current_player()
                sampler = Random(f'allocated-crazyhouse-fork:{seed}:{age}')
                for action in sampler.sample(drops, min(5, len(drops))):
                    branch = state.clone()
                    branch.apply_action(action)
                    continuation_rng = Random(f'allocated-crazyhouse-line:{seed}:{age}')
                    while not branch.is_terminal() and branch.move_number() - age < 88:
                        branch.apply_action(continuation(branch, continuation_rng))
                    if branch.is_terminal():
                        endpoints.append((action, branch.returns()[player], branch.move_number()))
                fork = next(((left, right) for left, right in combinations(endpoints, 2) if left[1] != right[1]), None)
                if fork is not None:
                    preferred = int(fork[1][1] > fork[0][1])
                    if len(positions[preferred]) < 18:
                        positions[preferred].append((seed, age, *fork))
            state.apply_action(continuation(state, openings))
        if min(map(len, positions)) == 18:
            return tuple(tuple(group) for group in positions)
    raise ValueError('the native bank needs both terminal directions from legal piece drops')


class NativeRedeployment(VariableArrivals):
    """Score the legal redeployment of captured pieces under native Crazyhouse rules."""

    horizon = 43
    baseline = .243
    ceiling = baseline + sum(VariableArrivals.weights)
    ordinary = (.0086, .0023)
    aligned = (.54, .59)
    marker = 9
    feedback_tokens = (6, 12)

    def initialize(self):
        super().initialize()
        self.position_indices = self.rng.choices(range(18), k=5)
        _, opening, left, right = self.fork(2, self.orientation[2])
        plies = max(left[2], right[2]) - opening
        self.arrival = self.slots[-1] + (-4 if plies < 18 else 1 if plies < 32 else 4)

    def fork(self, index, direction):
        return redeployment_forks()[direction][self.position_indices[index]]

    def credit(self, index, command, direction):
        values = tuple(endpoint[1] for endpoint in self.fork(index, direction)[2:])
        chosen = max(values) if command == FAST else values[int(command == REVERSE)]
        return (chosen - min(values)) / (max(values) - min(values))

    def opportunity(self, command, direction):
        return 0. if command == KEEP else self.credit(self.phase, command, direction)

    def respond(self, command, direction, index):
        return self.credit(3 + index, command, direction) if command != KEEP else None

    @staticmethod
    def settle(credit):
        return credit

    def advance(self, _command):
        pass


class HydrodynamicLubrication(VariableArrivals):
    """Regulate complementary fluid-film pads with thermal and wear memory."""

    horizon = 44
    baseline = .248
    ceiling = baseline + sum(VariableArrivals.weights)
    ordinary = (.0091, .0025)
    aligned = (.56, .60)
    marker = 7
    feedback_tokens = (10, 11)

    def initialize(self):
        super().initialize()
        self.rotation = self.rng.uniform(.75, 1.20)
        self.load_phase = self.rng.uniform(0., 6.28)
        self.offset = self.rng.uniform(-.17, .17)
        self.film = [self.rng.uniform(.56, .78) for _ in range(2)]
        self.temperature = [self.rng.uniform(.11, .24) for _ in range(2)]
        self.feed = [0., 0.]
        self.wear = [0., 0.]
        self.arrival = self.limit

    def support(self, pad):
        return 1. - .09 * abs(self.film[pad] - .70) - .06 * self.temperature[pad] - .08 * self.wear[pad]

    def opportunity(self, command, direction):
        return self.support(direction) if self.settles_toward(command, direction) else 0.

    def respond(self, command, direction, _index):
        if not self.settles_toward(command, direction):
            return None
        self.feed[direction] += .34
        return direction, self.support(direction)

    def settle(self, response):
        direction, support_before = response
        return .35 * support_before + .65 * self.support(direction)

    def advance(self, command):
        target = self.orientation[self.phase] if command == FAST else command == REVERSE
        load = .22 * sin(self.load_phase + .15 * self.age)
        imbalance = self.film[1] - self.film[0]
        self.offset = .79 * self.offset + .22 * load - .10 * imbalance
        for pad, direction in enumerate((-1, 1)):
            clearance = .71 + direction * self.offset
            viscosity = 1. / (1. + 1.4 * self.temperature[pad])
            entrainment = self.rotation * viscosity * clearance
            supply = self.feed[pad] + .12 * (command in (FAST, SECURE, REVERSE) and pad == target)
            self.film[pad] = .71 * self.film[pad] + .29 * (entrainment + .16 + supply)
            drag = self.rotation * viscosity / max(.35, self.film[pad])
            self.temperature[pad] = .82 * self.temperature[pad] + .026 * drag
            self.wear[pad] += .07 * max(0., .54 - self.film[pad])
            self.feed[pad] *= .53
        if self.age == self.slots[1] + 4:
            self.arrival = self.slots[-1] + (-3 if self.offset < -.05 else 1 if self.offset < .05 else 4)


class LatentResighting(VariableArrivals):
    """Track two migrating cohorts from noisy delayed detections."""

    horizon = 45
    baseline = .245
    ceiling = baseline + sum(VariableArrivals.weights)
    ordinary = (.0094, .0026)
    aligned = (.55, .61)
    marker = 5
    feedback_tokens = (9, 12)

    def initialize(self):
        super().initialize()
        self.location = [[self.rng.randrange(3) for _ in range(8)] for _ in range(2)]
        self.corridor = [self.rng.randrange(3) for _ in range(2)]
        self.visibility = [self.rng.random() < .7 for _ in range(2)]
        self.field = [0., 0.]
        self.arrival = self.limit

    def rate(self, index):
        count = sum(place == self.corridor[index] for place in self.location[index])
        return .89 + .01 * count + .02 * self.visibility[index]

    def opportunity(self, command, direction):
        return self.rate(direction) if self.settles_toward(command, direction) else 0.

    def respond(self, command, direction, _index):
        if not self.settles_toward(command, direction):
            return None
        self.field[direction] += .46
        return direction, self.corridor[direction]

    def settle(self, response):
        direction, earlier = response
        retained = sum(place == earlier for place in self.location[direction])
        return .86 + .014 * retained + .025 * self.visibility[direction]

    def advance(self, command):
        target = self.orientation[self.phase] if command == FAST else command == REVERSE
        displaced = self.rng.random() < .075
        for index, agents in enumerate(self.location):
            weather, redirection = self.rng.random(), self.rng.randrange(1, 3)
            if weather < .14:
                self.visibility[index] = not self.visibility[index]
            if displaced:
                self.corridor[index] = (self.corridor[index] + redirection) % 3
            signal = self.field[index] + .09 * (command != KEEP and index == target)
            for agent, location in enumerate(agents):
                movement, route = self.rng.random(), self.rng.randrange(1, 3)
                if movement < .12 + .55 * signal:
                    agents[agent] = self.corridor[index]
                elif movement > .82:
                    agents[agent] = (location + route) % 3
            self.field[index] *= .65
        if self.age == self.slots[1] + 4:
            density = sum(place == self.corridor[0] for place in self.location[0])
            self.arrival = self.slots[-1] + (-4 if density <= 2 else 1 if density < 6 else 4)

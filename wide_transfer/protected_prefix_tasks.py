"""Native mill formation, partially shaded photovoltaic control, and block retention."""

from functools import cache
from itertools import combinations
from math import sin
from random import Random

from wide_transfer.feedback_role_tasks import VariableArrivals
from wide_transfer.scope_monitor_tasks import FAST, KEEP, REVERSE, SECURE


@cache
def morris_positions():
    """Find both directions of native legal fork under a fixed continuation rule."""
    import pyspiel

    native = pyspiel.load_game('nine_mens_morris')
    positions = ([], [])
    ages = (17, 25, 35, 45, 55, 65, 75)
    for seed in range(100):
        rng = Random(f'protected-native-morris-fixture:{seed}')
        state = native.new_initial_state()
        for age in range(max(ages) + 1):
            if state.is_terminal():
                break
            actions = state.legal_actions()
            if age in ages and len(actions) > 1:
                sampler = Random(f'morris-arms:{seed}:{age}')
                player = state.current_player()
                endpoints = []
                for action in sorted(sampler.sample(actions, min(3, len(actions)))):
                    branch = state.clone()
                    branch.apply_action(action)
                    continuation = Random(f'morris-continuation:{seed}:{age}')
                    while not branch.is_terminal():
                        branch.apply_action(continuation.choice(branch.legal_actions()))
                    endpoints.append((action, branch.returns()[player], branch.move_number()))
                fork = next(((left, right) for left, right in combinations(endpoints, 2) if left[1] != right[1]), None)
                if fork is not None:
                    preferred = int(fork[1][1] > fork[0][1])
                    if len(positions[preferred]) < 18:
                        positions[preferred].append((seed, age, *fork))
            state.apply_action(rng.choice(actions))
        if min(map(len, positions)) == 18:
            return tuple(tuple(group) for group in positions)
    raise ValueError('the native register needs both independently replayed terminal directions')


class MillFormation(VariableArrivals):
    """Credit native placement, mill formation and piece removal under real legal moves."""

    horizon = 42
    baseline = .240
    ceiling = baseline + sum(VariableArrivals.weights)
    ordinary = (.0082, .0023)
    aligned = (.53, .58)
    marker = 10
    feedback_tokens = (6, 9)

    def initialize(self):
        super().initialize()
        self.positions = self.rng.choices(range(18), k=5)
        state = morris_positions()[self.orientation[2]][self.positions[2]]
        self.arrival = self.slots[-1] + (-3, 1, 3)[state[1] % 3]

    def credit(self, index, command, direction):
        _, _, left, right = morris_positions()[direction][self.positions[index]]
        values = left[1], right[1]
        chosen = max(values) if command == FAST else values[int(command == REVERSE)]
        return (chosen - min(values)) / (max(values) - min(values))

    def opportunity(self, command, right):
        return 0. if command == KEEP else self.credit(self.phase, command, right)

    def respond(self, command, direction, index):
        return self.credit(3 + index, command, direction) if command != KEEP else None

    @staticmethod
    def settle(credit):
        return credit

    def advance(self, _command):
        pass


class ShadedPhotovoltaics(VariableArrivals):
    """Route bypass current through two unequally shaded cell strings with thermal memory."""

    horizon = 45
    baseline = .247
    ceiling = baseline + sum(VariableArrivals.weights)
    ordinary = (.0088, .0025)
    aligned = (.54, .59)
    marker = 6
    feedback_tokens = (8, 10)

    def initialize(self):
        super().initialize()
        self.light_phase = self.rng.uniform(0., 6.28)
        self.shade = self.rng.uniform(.55, .85)
        self.voltage = [self.rng.uniform(.53, .80) for _ in range(2)]
        self.heat = [self.rng.uniform(.10, .26) for _ in range(2)]
        self.bypass = [0., 0.]
        self.damage = [0., 0.]
        self.arrival = self.limit

    def opportunity(self, command, right):
        if not self.settles_toward(command, right):
            return 0.
        return 1. - .10 * abs(self.voltage[right] - .73) - .045 * self.heat[right] - .04 * self.damage[right]

    def respond(self, command, direction, _index):
        if not self.settles_toward(command, direction):
            return None
        self.bypass[direction] += .48
        return direction

    def settle(self, direction):
        return 1. - .11 * abs(self.voltage[direction] - .78) - .055 * self.heat[direction] - .06 * self.damage[direction]

    def advance(self, command):
        side = int(command == REVERSE or command == FAST and self.orientation[self.phase])
        total_voltage = sum(self.voltage)
        for string in range(2):
            sunlight = self.shade + .16 * sin(self.light_phase + .18 * self.age + 1.3 * string)
            voltage, heat = self.voltage[string], self.heat[string]
            current = max(0., sunlight - .42 * voltage**3) / (1. + .22 * heat)
            bypass = self.bypass[string] + .23 * (command != KEEP and string == side)
            load = .21 + .15 * total_voltage
            self.voltage[string] = min(.95, max(.32, voltage + .23 * (current - load + bypass)))
            self.heat[string] = .83 * heat + .21 * voltage * max(0., load - current) + .028 * sunlight
            self.damage[string] += .10 * max(0., self.heat[string] - .23)
            self.bypass[string] *= .60
        if self.age == self.slots[1] + 4:
            self.arrival = self.slots[-1] + (-3 if total_voltage < 1.25 else 1 if total_voltage < 1.52 else 3)


class CorrelatedRetention(VariableArrivals):
    """Refresh coded blocks with latent burst faults, wear, and delayed readback."""

    horizon = 44
    baseline = .246
    ceiling = baseline + sum(VariableArrivals.weights)
    ordinary = (.0093, .0027)
    aligned = (.55, .61)
    marker = 8
    feedback_tokens = (6, 11)

    def initialize(self):
        super().initialize()
        self.symbols = [[self.rng.random() < .88 for _ in range(6)] for _ in range(2)]
        self.burst = self.rng.random() < .28
        self.refresh_until = [-1, -1]
        self.pulses = [0, 0]
        self.arrival = self.limit

    def opportunity(self, command, right):
        return (.94 + .01 * sum(self.symbols[right])) if self.settles_toward(command, right) else 0.

    def respond(self, command, direction, _index):
        if not self.settles_toward(command, direction):
            return None
        self.refresh_until[direction] = self.age + 4
        return direction

    def settle(self, direction):
        return .88 + .02 * sum(self.symbols[direction])

    def advance(self, command):
        if self.rng.random() < .08:
            self.burst = not self.burst
        if command != KEEP:
            side = int(command == REVERSE or command == FAST and self.orientation[self.phase])
            self.pulses[side] += 1
        batch = self.rng.random() < (.22 if self.burst else .02)
        for side, block in enumerate(self.symbols):
            for index, present in enumerate(block):
                protected = index < 3 and self.age < self.refresh_until[side]
                threshold = .014 + .035 * batch + .004 * self.pulses[side]
                alive = self.rng.random() >= threshold
                block[index] = protected or present and alive
        if self.age == self.slots[1] + 4:
            count = sum(self.symbols[0])
            self.arrival = self.slots[-1] + (-3 if count <= 3 else 1 if count <= 4 else 3)

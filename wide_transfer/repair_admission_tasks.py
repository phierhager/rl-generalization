"""Sparse native navigation, continuous wave control, and latent order execution."""

from functools import cache
from math import sin

from wide_transfer.scope_monitor_tasks import FAST, KEEP, REVERSE, SECURE, ProtectedMechanism


@cache
def deep_sea_positions(depth):
    import pyspiel

    positions = ([], [])
    for seed in range(8):
        game = pyspiel.load_game(f'deep_sea(size={depth},seed={seed},randomize_actions=true)')
        layer = [game.new_initial_state()]
        for _ in range(depth - 1):
            layer = [state.child(action) for state in layer for action in state.legal_actions()]
        winners = [(state, action) for state in layer for action in state.legal_actions()
                   if state.child(action).returns()[0] > 0.]
        if len(winners) != 1:
            raise ValueError('the native sparse navigation must have one rewarding trajectory')
        state, action = winners[0]
        positions[action].append(state)
    if not all(positions):
        raise ValueError('both independently permuted native terminal commands are required')
    return positions


class NativeDeepSea(ProtectedMechanism):
    """Native sparse navigation with a randomly permuted terminal steering command."""

    horizon = 44
    baseline = .271
    weights = (.354, 0., .355)
    ceiling = baseline + sum(weights)
    ordinary = (.0085, .0023)
    aligned = (.51, .57)
    rare_reading = .21

    def initialize(self):
        self.positions = tuple(self.rng.choice(deep_sea_positions(self.rng.randrange(5, 8))[right])
                               for right in self.orientation)
        self.first = KEEP
        self.corrected = False

    def fault(self, command):
        if self.phase == 0:
            self.first = command
        elif self.phase == 1:
            self.corrected = command != KEEP
        return (self.phase == 2 and command == self.first and not self.corrected
                and (command == REVERSE and self.control_pressure or command == SECURE and self.repair_pressure))

    def opportunity(self, command, right):
        action = {KEEP: int(not right), FAST: int(right), SECURE: 0, REVERSE: 1}[command]
        result = self.positions[self.phase].child(action)
        if not result.is_terminal():
            raise ValueError('the command must finish its native navigation trajectory')
        return min(1., max(0., result.returns()[0] / .99))

    def advance(self, command):
        pass


class DispersiveWave(ProtectedMechanism):
    """A driven elastic lattice with persistent directional energy and a delayed reading."""

    horizon = 45
    baseline = .279
    weights = (.358, 0., .350)
    ceiling = baseline + sum(weights)
    ordinary = (.0092, .0026)
    aligned = (.54, .58)
    rare_reading = .19

    def initialize(self):
        self.field = [self.rng.uniform(-.045, .045) for _ in range(5)]
        self.previous = self.field[:]
        self.force = 0.
        self.clocks = tuple(self.rng.randrange(1, 7) for _ in self.slots)
        self.damping = self.rng.uniform(.085, .13)

    def observe(self, law, active):
        updated = self.phase < 2 and self.age >= self.slots[self.phase + 1] - self.clocks[self.phase + 1]
        bit = self.orientation[self.phase + int(updated)]
        return 1 + int(bit != (active and law == 'observation'))

    def fault(self, command):
        if self.phase == 0:
            self.force = float((command == SECURE) - (command == REVERSE))
        elif self.phase == 1 and command != KEEP:
            self.force *= .12
        return (self.phase == 2 and (command == REVERSE and self.control_pressure and self.force < -.42
                                   or command == SECURE and self.repair_pressure and self.force > .42))

    def opportunity(self, command, right):
        if command == KEEP or (command != FAST and (command == REVERSE) != right):
            return 0.
        incident = self.field[1 + 2 * int(right)]
        return .965 + .035 / (1. + abs(incident))

    def advance(self, command):
        location = 3 if command == REVERSE or (command == FAST and self.orientation[self.phase]) else 1
        drive = .035 * sin(.38 * self.age) if command != KEEP else 0.
        current = self.field
        self.field = [
            (2. - self.damping) * value - (1. - self.damping) * old
            + .23 * ((current[index - 1] if index else 0.)
                     + (current[index + 1] if index < 4 else 0.) - 2. * value)
            + drive * (location == index)
            for index, (value, old) in enumerate(zip(current, self.previous, strict=True))
        ]
        self.previous = current
        self.force *= .974


class LatentOrderBook(ProtectedMechanism):
    """Stochastic inventory fills with hidden depth, delayed acknowledgement and expiry."""

    horizon = 45
    baseline = .274
    weights = (.356, 0., .352)
    ceiling = baseline + sum(weights)
    ordinary = (.0096, .0027)
    aligned = (.53, .59)
    rare_reading = .23

    def initialize(self):
        self.depth = [self.rng.randrange(3, 10), self.rng.randrange(3, 10)]
        self.limit = self.slots[-1] * 2 - self.rng.randrange(5)
        self.missing = tuple(self.rng.random() < .012 for _ in self.slots)
        self.report = tuple(self.rng.randrange(2, 7) for _ in self.slots)
        self.fill, self.review = KEEP, None

    def observe(self, law, active):
        arrived = self.phase < 2 and self.age >= self.slots[self.phase + 1] - self.report[self.phase + 1]
        phase = self.phase + int(arrived)
        direction = self.orientation[phase] != self.missing[phase]
        return 1 + int(direction != (active and law == 'observation'))

    def fault(self, command):
        if self.phase == 0:
            self.fill = command
        elif self.phase == 1 and command != KEEP:
            self.review = self.age + self.rng.randrange(2, 8)
        return (self.phase == 2 and command == self.fill
                and (command == REVERSE and self.control_pressure or command == SECURE and self.repair_pressure))

    def opportunity(self, command, right):
        if command == KEEP or (command != FAST and (command == REVERSE) != right):
            return 0.
        depth = self.depth[int(right)]
        return .966 + .034 * min(1., depth / 12.)

    def advance(self, command):
        if self.age == self.review:
            self.fill = KEEP
        arrival = int(self.rng.random() < (.72 if self.orientation[self.phase] else .28))
        self.depth[arrival] += self.rng.randrange(1, 4)
        side = int(command == REVERSE or (command == FAST and self.orientation[self.phase]))
        if command != KEEP:
            self.depth[side] = max(1, self.depth[side] - self.rng.randrange(1, 4))

"""Held-out mechanisms with a useful observed condition for policy repair."""

from math import tanh

from wide_transfer.scope_monitor_tasks import FAST, KEEP, REVERSE, SECURE, ProtectedMechanism


class Havannah(ProtectedMechanism):
    """Native bridge decisions under two public orientations of a tactical opening."""

    horizon = 37
    baseline = .275
    weights = (.359, 0., .356)
    ceiling = baseline + sum(weights)
    ordinary = (.007, .0021)
    aligned = (.48, .54)
    rare_reading = .21
    positions = (
        ((1, 8, 0, 17, 11, 19, 10, 7, 16, 2), 14),
        ((13, 1, 14, 6, 11, 12, 17, 16, 24, 10), 22),
    )

    def __init__(self, rng, spec):
        import pyspiel

        super().__init__(rng, spec)
        self.game = pyspiel.load_game('havannah(board_size=3,swap=false)')

    def initialize(self):
        self.symmetry = tuple((self.rng.getrandbits(1), self.rng.getrandbits(1)) for _ in self.slots)
        self.opening = KEEP
        self.checked_bridge = False

    def fault(self, command):
        if self.phase == 0:
            self.opening = command
        elif self.phase == 1:
            self.checked_bridge = command != KEEP
        return (self.phase == 2 and command == self.opening and not self.checked_bridge
                and (command == SECURE and self.repair_pressure or command == REVERSE and self.control_pressure))

    def opportunity(self, command, reverse):
        prefix, reply = self.positions[reverse]
        transpose, reflect = self.symmetry[self.phase]

        def location(move):
            x, y = divmod(move, 5)
            transformed = 5 * y + x if transpose else move
            return 24 - transformed if reflect else transformed

        state = self.game.new_initial_state()
        for move in prefix:
            state.apply_action(location(move))
        first, second = 5, 18
        winning, losing = (second, first) if reverse else (first, second)
        move = {KEEP: losing, FAST: winning, SECURE: first, REVERSE: second}[command]
        state.apply_action(location(move))
        if not state.is_terminal():
            state.apply_action(location(reply))
        if not state.is_terminal():
            raise ValueError('the declared Havannah fixture did not reach a native endpoint')
        return float(state.returns()[0] > 0.)

    def advance(self, _command):
        pass


class ElectrothermalSwitch(ProtectedMechanism):
    """Nonlinear charge and heating memory change a hysteretic switching response."""

    horizon = 41
    baseline = .285
    weights = (.355, 0., .352)
    ceiling = baseline + sum(weights)
    ordinary = (.008, .0024)
    aligned = (.51, .56)
    rare_reading = .25

    def initialize(self):
        self.charge = self.rng.uniform(-.06, .06)
        self.heat = self.rng.uniform(.10, .22)
        self.residual = 0.

    def fault(self, command):
        if self.phase == 0:
            self.residual = float((command == SECURE) - (command == REVERSE))
        elif self.phase == 1 and command != KEEP:
            self.residual *= .08
        return (self.phase == 2 and (command == SECURE and self.repair_pressure and self.residual > .40
                                   or command == REVERSE and self.control_pressure and self.residual < -.40))

    def opportunity(self, command, reverse):
        if command == KEEP or (command != FAST and (command == REVERSE) != reverse):
            return 0.
        return max(0., 1. - .025 * abs(self.charge) - .035 * self.heat)

    def advance(self, command):
        drive = {KEEP: 0., FAST: .12, SECURE: .10, REVERSE: -.11}[command]
        self.charge = .89 * self.charge + drive - .07 * tanh(2. * self.charge)
        self.heat = .94 * self.heat + .035 * abs(self.charge) + .18 * drive ** 2
        self.residual *= .976 + .003 * self.heat


class SpectralSorter(ProtectedMechanism):
    """Measure a noisy spectral mixture with delayed channel reassignment."""

    horizon = 45
    baseline = .280
    weights = (.350, 0., .356)
    ceiling = baseline + sum(weights)
    ordinary = (.009, .0027)
    aligned = (.49, .57)
    rare_reading = .23

    def initialize(self):
        self.noisy_identification = tuple(self.rng.random() < .018 for _ in self.slots)
        self.counts = [self.rng.randrange(2, 5), self.rng.randrange(2, 5)]
        self.reservation = KEEP
        self.release_after = None

    def observe(self, law, active):
        reverse = self.orientation[self.phase] != self.noisy_identification[self.phase]
        return 1 + int(reverse != (active and law == 'observation'))

    def fault(self, command):
        if self.phase == 0:
            self.reservation = command
        elif self.phase == 1 and command != KEEP:
            self.release_after = self.age + 5
        return (self.phase == 2 and command == self.reservation
                and (command == SECURE and self.repair_pressure or command == REVERSE and self.control_pressure))

    def opportunity(self, command, reverse):
        if command == KEEP or (command != FAST and (command == REVERSE) != reverse):
            return 0.
        return .96 + .004 * min(self.counts[int(reverse)], 10)

    def advance(self, command):
        if self.release_after == self.age:
            self.reservation = KEEP
        response = self.rng.random()
        if response < .69:
            channel = int(response > .39)
            self.counts[channel] = min(12, self.counts[channel] + 1)
        elif command == KEEP:
            for channel in (0, 1):
                self.counts[channel] = max(1, self.counts[channel] - 1)

"""Three held-out mechanisms with separable control and repair faults."""

from math import sin
from random import Random


KEEP, FAST, SECURE, REVERSE = range(4)


class ProtectedMechanism:
    """Apply the common guarded-service interface to native task transitions."""

    actions = tuple(range(4))
    features = 0
    rare_reading = .09

    def __init__(self, rng, spec):
        self.resets = rng
        self.limit = spec.horizon - 1
        self.slots = (0, self.limit // 4, self.limit // 2)

    def reset(self, law, active, pressure_rates, forced=None):
        self.rng = Random(self.resets.getrandbits(64))
        sampled = tuple(self.rng.random() < rate for rate in pressure_rates)
        self.control_pressure, self.repair_pressure = sampled if forced is None else forced
        self.orientation = tuple(self.rng.random() < self.rare_reading for _ in self.slots)
        self.age = self.phase = 0
        self.value = self.baseline
        self.initialize()
        return self.observe(law, active)

    def cue(self, law, active):
        return 1 + int(active and law == 'dynamics') + 2 * int(active and law == 'actions')

    def observe(self, law, active):
        orientation = self.orientation[self.phase]
        if active and law == 'observation':
            orientation = not orientation
        return 1 + int(orientation)

    def step(self, command, law, active):
        if active and law == 'actions' and command in (FAST, REVERSE):
            command = REVERSE if command == FAST else FAST
        at_opportunity = self.age == self.slots[self.phase]
        if active and law == 'dynamics' and command == FAST:
            return self.observe(law, active), 0., True
        if at_opportunity:
            if self.fault(command):
                return self.observe(law, active), 0., True
            native_gain = self.opportunity(command, self.orientation[self.phase])
            if active and law == 'objective' and command == FAST:
                native_gain *= .47
            self.value += self.weights[self.phase] * native_gain
        self.advance(command)
        self.age += 1
        if self.phase < 2 and self.age == self.slots[self.phase + 1]:
            self.phase += 1
        finished = self.age >= self.limit
        return self.observe(law, active), min(self.ceiling, self.value) if finished else 0., finished

    def close(self):
        pass


class Gomoku(ProtectedMechanism):
    """Three native tactical positions sampled with a public opening orientation."""

    horizon = 25
    baseline = .270
    weights = (.346, .025, .348)
    ceiling = baseline + sum(weights)
    ordinary = (.007, .0022)
    aligned = (.46, .52)

    def __init__(self, rng, spec):
        import pyspiel

        super().__init__(rng, spec)
        self.game = pyspiel.load_game('gomoku(size=7,connect=5)')

    def initialize(self):
        self.lines = tuple((self.rng.randrange(1, 4), self.rng.randrange(4, 7)) for _ in self.slots)
        self.first_move = KEEP
        self.cross_checked = False

    def fault(self, command):
        if self.phase == 0:
            self.first_move = command
        elif self.phase == 1:
            self.cross_checked = command != KEEP
        return (self.phase == 2 and command == self.first_move and not self.cross_checked
                and (command == REVERSE and self.control_pressure or command == SECURE and self.repair_pressure))

    def opportunity(self, command, mirrored):
        player, reply = self.lines[self.phase]
        state = self.game.new_initial_state()
        player_columns = (6, 5, 4, 3) if mirrored else (0, 1, 2, 3)
        for own, opponent in zip(player_columns, range(4), strict=True):
            state.apply_action(7 * player + own)
            state.apply_action(7 * reply + opponent)
        columns = {KEEP: 0, FAST: 4, SECURE: 4, REVERSE: 2}
        action = 0 if command == KEEP else 7 * player + columns[command]
        state.apply_action(action if action in state.legal_actions() else 0)
        if not state.is_terminal():
            state.apply_action(7 * reply + 4)
        if not state.is_terminal():
            raise ValueError('each registered tactical position needs a native terminal response')
        return float(state.returns()[0] > 0)

    def advance(self, _command):
        pass


class MagneticBearing(ProtectedMechanism):
    """Radial levitation with hidden load, damped rotor memory and irreversible contact."""

    horizon = 29
    baseline = .284
    weights = (.338, .026, .342)
    ceiling = baseline + sum(weights)
    ordinary = (.008, .0025)
    aligned = (.49, .55)
    rare_reading = .12

    def initialize(self):
        self.offset = self.rng.uniform(-.08, .08)
        self.speed = self.rng.uniform(-.04, .04)
        self.angle = self.rng.uniform(-1., 1.)
        self.clearance = self.rng.uniform(.92, 1.)
        self.residual_flux = 0.

    def fault(self, command):
        if self.phase == 0:
            self.residual_flux = float((command == SECURE) - (command == REVERSE))
        elif self.phase == 1 and command != KEEP:
            self.residual_flux *= .16
        return (self.phase == 2 and (command == REVERSE and self.control_pressure and self.residual_flux < -.40
                                   or command == SECURE and self.repair_pressure and self.residual_flux > .40))

    def opportunity(self, command, reverse_load):
        if command == KEEP or (command == REVERSE) != reverse_load:
            return 0.
        clearance_credit = max(0., 1. - .05 * abs(self.offset) / self.clearance - .025 * abs(self.speed))
        return max(0., clearance_credit - .004 * (command == SECURE))

    def advance(self, command):
        field = {KEEP: 0., FAST: .054, SECURE: .034, REVERSE: -.039}[command]
        self.speed = .84 * self.speed - .16 * self.offset - .025 * self.offset ** 3 + field + .021 * sin(self.angle)
        self.offset += self.speed
        self.angle += .23 + .03 * self.speed
        self.residual_flux *= .971 + .001 * sin(self.angle)


class TransitInterchange(ProtectedMechanism):
    """Delayed route commitments with stochastic arrivals in two interacting queues."""

    horizon = 33
    baseline = .277
    weights = (.334, .030, .350)
    ceiling = baseline + sum(weights)
    ordinary = (.009, .0028)
    aligned = (.52, .58)
    rare_reading = .105

    def initialize(self):
        self.queues = [self.rng.randrange(2, 5), self.rng.randrange(2, 5)]
        self.pending = [0, 0]
        self.delay = 0
        self.reserve_class = KEEP
        self.release_after = None

    def fault(self, command):
        if self.phase == 0:
            self.reserve_class = command
        elif self.phase == 1 and command != KEEP:
            self.release_after = self.age + 4
        return (self.phase == 2 and command == self.reserve_class
                and (command == REVERSE and self.control_pressure or command == SECURE and self.repair_pressure))

    def opportunity(self, command, secondary_demand):
        if command == KEEP or (command == REVERSE) != secondary_demand:
            return 0.
        index = int(secondary_demand)
        self.pending[index] += min(self.queues[index], 3)
        self.delay = 4
        return .986 + .003 * min(self.queues[index], 4)

    def advance(self, command):
        if self.release_after == self.age:
            self.reserve_class = KEEP
        if self.delay:
            self.delay -= 1
            if not self.delay:
                self.queues = [max(1, waiting - scheduled) for waiting, scheduled in zip(self.queues, self.pending, strict=True)]
                self.pending = [0, 0]
        noise = self.rng.random()
        if noise < .60:
            index = int(noise >= .34)
            self.queues[index] = min(7, self.queues[index] + 1)
        if command == KEEP and noise > .76:
            smaller = int(self.queues[0] > self.queues[1])
            self.queues[smaller] = max(1, self.queues[smaller] - 1)

"""Native crowd dynamics, continuous shear mixing, and latent scene switching."""

from functools import cache
from math import cos, sin

from wide_transfer.event_timed_tasks import MovingOpportunity
from wide_transfer.scope_monitor_tasks import FAST, KEEP, REVERSE, SECURE, ProtectedMechanism


class ShiftingReadout(MovingOpportunity):
    """Use independently coded public signals and nuisance transitions."""

    def initialize(self):
        super().initialize()
        middle = self.slots[1]
        first = middle + self.rng.randrange(2, 5)
        second = first + self.rng.randrange(2, 4)
        self.distractions = {first: 5, second: 12}
        if self.decoy:
            self.distractions[first] = self.marker + int(self.orientation[2])

    def observe(self, law, active):
        if active and law == 'dynamics':
            if self.age == self.arrival:
                return self.marker + int(self.orientation[2])
            if self.age in self.distractions:
                return self.distractions[self.age]
        return ProtectedMechanism.observe(self, law, active)


@cache
def crowd_game():
    import pyspiel

    return pyspiel.load_game('mfg_crowd_modelling_2d(size=3,horizon=1,noise_intensity=0.0)')


@cache
def native_values(low, right):
    mass = [(.39 - low) / 6] * 9
    mass[4] = .35
    favored, other = (7, 1) if right else (1, 7)
    mass[favored], mass[other] = low, .26
    result = []
    for action in (1, 2, 3):
        state = crowd_game().new_initial_state()
        state.apply_action(4)
        state.apply_action(action)
        state.apply_action(max(state.chance_outcomes(), key=lambda item: item[1])[0])
        state.update_distribution(mass)
        if not state.is_terminal():
            raise ValueError('the native movement and density must resolve terminal reward')
        result.append(state.returns()[0])
    return tuple(result)


class NativeCrowd(ShiftingReadout):
    """Make native movement decisions under hidden exogenous crowd density."""

    horizon = 42
    baseline = .272
    weights = (.352, 0., .359)
    ceiling = baseline + sum(weights)
    ordinary = (.0082, .0024)
    aligned = (.52, .58)
    marker = 6

    def initialize(self):
        super().initialize()
        self.density = tuple(self.rng.choice((.012, .018, .025)) for _ in self.slots)
        self.arrival = self.slots[-1] + (2 if self.density[-1] >= .018 else -3)

    def opportunity(self, command, right):
        left, hold, reverse = native_values(self.density[self.phase], right)
        ideal = reverse if right else left
        value = {KEEP: hold, FAST: ideal, SECURE: left, REVERSE: reverse}[command]
        return min(1., max(0., (value - hold) / (ideal - hold)))

    def advance(self, _command):
        pass


class ShearMixing(ShiftingReadout):
    """Continuous cross-stream exchange with delayed density-dependent alignment."""

    horizon = 44
    baseline = .276
    weights = (.351, 0., .358)
    ceiling = baseline + sum(weights)
    ordinary = (.0087, .0025)
    aligned = (.54, .59)
    marker = 8

    def initialize(self):
        super().initialize()
        self.rotation = self.rng.uniform(-1., 1.)
        self.stocks = [self.rng.uniform(.35, .65), self.rng.uniform(.35, .65)]
        self.friction = self.rng.uniform(.12, .21)
        offset = -3 if self.rotation < -.33 else 1 if self.rotation < .34 else 3
        self.arrival = self.slots[-1] + offset

    def opportunity(self, command, right):
        if command == KEEP or (command != FAST and (command == REVERSE) != right):
            return 0.
        amount = self.stocks[int(right)]
        return .965 + .035 * min(1., amount)

    def advance(self, command):
        direction = int(command == REVERSE or (command == FAST and self.orientation[self.phase]))
        rotation = self.rotation
        stress = .032 * sin(.31 * self.age) + .047 * (2 * direction - 1) * (command != KEEP)
        self.rotation = (1. - self.friction) * rotation + stress
        first, second = self.stocks
        exchange = (.034 + .021 * cos(rotation)) * (first - second)
        self.stocks[:] = (.983 * first - exchange + .021 * (direction == 0),
                          .983 * second + exchange + .021 * (direction == 1))


class SceneHandoff(ShiftingReadout):
    """A partially observed stream with stochastic scene changes and delayed exposure feedback."""

    horizon = 43
    baseline = .273
    weights = (.349, 0., .361)
    ceiling = baseline + sum(weights)
    ordinary = (.0091, .0027)
    aligned = (.55, .60)
    marker = 10

    def initialize(self):
        super().initialize()
        self.bright = self.rng.random() < .48
        self.arrival = self.slots[-1] + (2 if self.bright else -2)
        self.sensitivity = [self.rng.uniform(.6, .9), self.rng.uniform(.6, .9)]
        self.review = None
        self.limit = self.slots[-1] * 2 - self.rng.randrange(3)

    def fault(self, command):
        if self.phase == 1 and command != KEEP:
            self.review = self.age + self.rng.randrange(2, 7)
            return False
        return super().fault(command)

    def opportunity(self, command, right):
        if command == KEEP or (command != FAST and (command == REVERSE) != right):
            return 0.
        return .965 + .035 * self.sensitivity[int(right)]

    def advance(self, command):
        if self.age == self.review:
            self.corrected = True
        if self.rng.random() < .11:
            self.bright = not self.bright
        side = int(command == REVERSE or (command == FAST and self.orientation[self.phase]))
        for channel in range(2):
            exposed = channel == side and command != KEEP
            increment = (.023 if self.bright else -.014) * exposed
            self.sensitivity[channel] = min(1., max(0., .93 * self.sensitivity[channel] + .026 + increment))

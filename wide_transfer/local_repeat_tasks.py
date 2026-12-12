"""New native signaling, continuous stress memory, and stochastic urn mechanisms."""

from functools import cache
from math import tanh

from wide_transfer.scope_monitor_tasks import FAST, KEEP, REVERSE, SECURE, ProtectedMechanism


@cache
def signaling_game():
    import pyspiel

    return pyspiel.load_game('lewis_signaling')


class Signaling(ProtectedMechanism):
    """Native cooperation with an earlier signal available to later decoding."""

    horizon = 39
    baseline = .275
    weights = (.355, 0., .359)
    ceiling = baseline + sum(weights)
    ordinary = (.009, .0025)
    aligned = (.55, .62)
    rare_reading = .21

    def initialize(self):
        self.game = signaling_game()
        self.first, self.sent = KEEP, 0
        self.acknowledged = False
        self.relay = self.rng.random() < .28

    def fault(self, command):
        if self.phase == 0:
            self.first = command
        elif self.phase == 1:
            self.acknowledged = command != KEEP
        return (self.phase == 2 and self.first == command and not self.acknowledged
                and (command == REVERSE and self.control_pressure or command == SECURE and self.repair_pressure))

    def opportunity(self, command, high):
        sound = {KEEP: 0, FAST: 1 + int(high), SECURE: 1, REVERSE: 2}[command]
        if self.phase == 0:
            self.sent = sound
        response = self.sent if self.phase == 2 and command == KEEP and self.relay else sound
        message = self.sent if self.phase == 2 else sound
        native = self.game.new_initial_state().child(1 + int(high)).child(message).child(response)
        if not native.is_terminal():
            raise ValueError('the native signal and action did not reach a payoff')
        return float(native.returns()[0])

    def advance(self, _command):
        pass


class ViscoelasticPress(ProtectedMechanism):
    """Continuous loads act on fast stress and a slowly relaxing strain."""

    horizon = 43
    baseline = .282
    weights = (.353, 0., .354)
    ceiling = baseline + sum(weights)
    ordinary = (.008, .0028)
    aligned = (.56, .58)
    rare_reading = .24

    def initialize(self):
        self.fast = self.rng.uniform(-.04, .04)
        self.strain = self.rng.uniform(-.08, .08)
        self.loaded = 0.
        self.marks = tuple(self.rng.randrange(1, 5) for _ in self.slots)

    def observe(self, law, active):
        ahead = self.phase < 2 and self.age + self.marks[self.phase + 1] >= self.slots[self.phase + 1]
        direction = self.orientation[self.phase + int(ahead)]
        return 1 + int(direction != (active and law == 'observation'))

    def fault(self, command):
        if self.phase == 0:
            self.loaded = float((command == SECURE) - (command == REVERSE))
        elif self.phase == 1 and command != KEEP:
            self.loaded *= .05
            self.fast *= .35
        stress = self.loaded + .05 * self.strain
        return (self.phase == 2 and (command == SECURE and self.repair_pressure and stress > .4
                                   or command == REVERSE and self.control_pressure and stress < -.4))

    def opportunity(self, command, reverse):
        if command == KEEP or (command != FAST and (command == REVERSE) != reverse):
            return 0.
        return max(0., 1. - .04 * abs(self.fast - self.strain) - .03 * abs(self.strain))

    def advance(self, command):
        pressure = {KEEP: 0., FAST: .13, SECURE: .09, REVERSE: -.10}[command]
        self.fast = .78 * self.fast + .20 * tanh(pressure - .23 * self.strain)
        self.strain = .987 * self.strain + .085 * self.fast
        self.loaded *= .979 + .004 * abs(self.strain)


class ReinforcedUrn(ProtectedMechanism):
    """Stochastic reinforcement and delayed clearing of a reserved sample."""

    horizon = 45
    baseline = .280
    weights = (.351, 0., .356)
    ceiling = baseline + sum(weights)
    ordinary = (.010, .0027)
    aligned = (.54, .60)
    rare_reading = .23

    def initialize(self):
        self.counts = [self.rng.randrange(3, 7), self.rng.randrange(3, 7)]
        self.sensor = tuple(self.rng.random() < .02 for _ in self.slots)
        self.offsets = tuple(self.rng.randrange(1, 6) for _ in self.slots)
        self.reserved, self.flush = KEEP, None

    def observe(self, law, active):
        ahead = self.phase < 2 and self.age + self.offsets[self.phase + 1] >= self.slots[self.phase + 1]
        phase = self.phase + int(ahead)
        read = self.orientation[phase] != self.sensor[phase]
        return 1 + int(read != (active and law == 'observation'))

    def fault(self, command):
        if self.phase == 0:
            self.reserved = command
        elif self.phase == 1 and command != KEEP:
            self.flush = self.age + self.rng.randrange(2, 9)
        return (self.phase == 2 and self.reserved == command
                and (command == REVERSE and self.control_pressure or command == SECURE and self.repair_pressure))

    def opportunity(self, command, reverse):
        if command == KEEP or (command != FAST and (command == REVERSE) != reverse):
            return 0.
        return .974 + .025 * self.counts[int(reverse)] / sum(self.counts)

    def advance(self, command):
        if self.age == self.flush:
            self.reserved = KEEP
        color = int(self.rng.random() * sum(self.counts) >= self.counts[0])
        self.counts[color] = min(32, self.counts[color] + 1 + int(command in (SECURE, REVERSE)))
        if command == KEEP and self.rng.random() < .3:
            other = 1 - color
            self.counts[other] = max(1, self.counts[other] - 1)

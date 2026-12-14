"""New controlled mechanisms selected after sealing targeted role acquisition."""

from itertools import combinations
from math import exp

from wide_transfer.lease_retention_tasks import DRIVE
from wide_transfer.public_cue_transfer_external_tasks import DelayedChallenge
from wide_transfer.scope_monitor_tasks import FAST, KEEP, REVERSE, SECURE


FLUORESCENCE = 'quenching_fluorescence_calibration'
WINDING = 'winding_number_transport'
SEPARATOR = 'stochastic_vertex_separator'
PLASTIC = 'asymmetric_plastic_setting'
REFUSAL = 'vertex_separator_unprotected'
NOMINATIONS = {FLUORESCENCE: 'observation', WINDING: 'dynamics', SEPARATOR: 'objective', PLASTIC: 'actions'}


class Fluorescence(DelayedChallenge):
    """Tune a multiplexed optical cascade with directional cross-quenching."""

    channels, sweeps, prefix = 6, 10, 12
    settle = prefix + channels * sweeps
    horizon, baseline, ceiling = settle + 2, .223, .973
    rates, scale, offset, modulus = (.99952, .00018, .00021, .00009), 29, 113, 4099
    RESPONSE, SHUTTER, GLITCH = 32, 91, 128
    quench = .76

    def initialize(self):
        self.pattern = tuple(self.rng.choice((-1, 1)) for _ in range(self.channels))
        self.calendar = tuple(tuple(self.rng.sample(range(self.channels), self.channels)) for _ in range(self.sweeps))
        self.light = [self.rng.uniform(-.42, .42) for _ in range(self.channels)]
        self.noise = tuple(self.rng.uniform(-.009, .009) for _ in range(self.horizon))
        self.glints = tuple(self.rng.random() < .034 for _ in range(self.horizon))
        self.codes = tuple(self.rng.randrange(3600) for _ in range(self.horizon))
        self.grade, self.credit = self.rng.uniform(.985, 1.), 0.

    @staticmethod
    def band(value):
        return int(value >= -.24) + int(value >= .24)

    def channel(self):
        sweep, index = divmod(self.age - self.prefix, self.channels)
        return sweep, self.calendar[sweep][index]

    def observe(self, regime, active):
        reading = 0
        if self.age < self.prefix and self.age % 2 == 0:
            reading = 1 + self.age + int(self.pattern[self.age // 2] > 0)
        elif self.prefix <= self.age < self.settle:
            sweep, channel = self.channel()
            local = self.band(self.light[channel])
            next_light = self.band(self.light[channel + 1]) if channel + 1 < self.channels else 1
            if regime == 'observation' and active and sweep < self.sweeps - 2 and self.glints[self.age]:
                reading = self.GLITCH + self.codes[self.age]
            else:
                reading = self.RESPONSE + 9 * channel + 3 * local + next_light
        elif self.age == self.settle:
            reading = self.SHUTTER
        return self.coded(reading, regime, active)

    @staticmethod
    def orientation(pattern, channel, reversed_goal):
        orientation = pattern[0]
        for filter_sign in pattern[1:channel + 1]:
            orientation *= -filter_sign if reversed_goal else filter_sign
        return orientation

    def update(self, command, regime, active):
        if self.prefix <= self.age < self.settle:
            _, channel = self.channel()
            value = self.light[channel]
            bleed = self.light[channel + 1] * self.pattern[channel + 1] if channel + 1 < self.channels else 0.
            altered = regime == 'dynamics' and active
            if command in DRIVE:
                desired = self.quench * (2 * DRIVE.index(command) - 1)
                persistence = .29 if altered else .16
                value = desired + persistence * (value - desired) - .035 * value * abs(bleed)
            else:
                value = (.27 if altered else .37) * value + .74 * bleed / (1 + .38 * bleed * bleed)
            self.light[channel] = value + self.noise[self.age]
        if self.age == self.settle and command == FAST:
            alternate = regime == 'objective' and active
            error = sum((value - self.quench * self.orientation(self.pattern, channel, alternate)) ** 2
                        for channel, value in enumerate(self.light))
            self.credit = self.grade * exp(-1.8 * error)
        self.fault(command)

    def quality(self, _regime, _active):
        return self.credit

    @classmethod
    def remember(cls, reading, memory, _command, _law):
        pattern = memory if memory is not None else (0,) * cls.channels
        if 1 <= reading <= cls.prefix:
            slot, sign = divmod(reading - 1, 2)
            return (*pattern[:slot], 2 * sign - 1, *pattern[slot + 1:])
        return pattern

    @classmethod
    def expert(cls, reading, pattern, law):
        if cls.RESPONSE <= reading < cls.RESPONSE + cls.channels * 9:
            channel = (reading - cls.RESPONSE) // 9
            return DRIVE[cls.orientation(pattern, channel, law == 'objective') > 0]
        return FAST if reading == cls.SHUTTER else KEEP


class Winding(DelayedChallenge):
    """Stop after a requested lifted turn using only a wrapped phase readout."""

    rounds, period = 4, 28
    horizon, baseline, ceiling = rounds * period + 1, .229, .979
    rates, scale, offset, modulus = (.99954, .00018, .00019, .00009), 43, 67, 509
    PHASE, SEALED = 8, 49

    def initialize(self):
        self.targets = tuple(self.rng.choice((-1, 1)) for _ in range(self.rounds))
        self.steps = tuple((self.rng.random(), self.rng.uniform(-.027, .027)) for _ in range(self.horizon))
        self.weight, self.position, self.credit = self.rng.uniform(.985, 1.), 0., 0.
        self.sealed = False

    @staticmethod
    def bins(masked):
        return 16 if masked else 32

    def observe(self, regime, active):
        index, tick = divmod(self.age, self.period)
        if index == self.rounds:
            return self.coded(0, regime, active)
        if tick == 0:
            reading = 1 + int(self.targets[index] > 0)
        elif self.sealed:
            reading = self.SEALED
        else:
            bins = self.bins(regime == 'observation' and active)
            reading = self.PHASE + round((self.position % 1.) * bins) % bins
        return self.coded(reading, regime, active)

    def update(self, command, regime, active):
        index, tick = divmod(self.age, self.period)
        if tick == 0:
            self.position, self.sealed = 0., False
        changed = regime == 'dynamics' and active
        slip, drift = self.steps[self.age]
        if not self.sealed and command in DRIVE and slip >= (.13 if changed else .05):
            self.position += (2 * DRIVE.index(command) - 1) * (.157 if changed else .203) + drift
        elif not self.sealed and command == FAST:
            target = self.targets[index] * (-1 if regime == 'objective' and active else 1)
            self.credit += self.weight * (abs(self.position - target) <= .175)
            self.sealed = True
        self.fault(command)

    def quality(self, _regime, _active):
        return self.credit / self.rounds

    @classmethod
    def remember(cls, reading, memory, _command, law):
        if reading in (1, 2):
            return 2 * (reading - 1) - 1, 0., 0.
        if memory is not None and cls.PHASE <= reading < cls.SEALED:
            target, lift, previous = memory
            current = (reading - cls.PHASE) / cls.bins(law == 'observation')
            return target, lift + (current - previous + .5) % 1. - .5, current
        return memory

    @classmethod
    def expert(cls, reading, memory, law):
        if not reading or reading == cls.SEALED or memory is None:
            return KEEP
        target, lift, _ = memory
        residual = target * (-1 if law == 'objective' else 1) - lift
        return FAST if abs(residual) <= .115 else DRIVE[residual > 0]


def connected(edges, removed, target):
    reached = {0}
    while True:
        extension = {second for left, right in edges for first, second in ((left, right), (right, left))
                     if first in reached and not (1 << second) & removed}
        if target in extension:
            return True
        if extension <= reached:
            return False
        reached.update(extension)


def cut_cost(costs, removed):
    return sum(weight for node, weight in enumerate(costs, 1) if removed & (1 << node))


def minimum_separator(edges, costs, goal):
    choices = sorted((cut_cost(costs, mask), mask) for mask in range(0, 1 << (len(costs) + 1), 2))
    return next((cost, mask) for cost, mask in choices if not connected(edges, mask, goal))


class Separator(DelayedChallenge):
    """Commit to a minimum-cost vertex separator after previewing a random graph."""

    vertices, rounds, period, settlement = 6, 4, 30, 28
    horizon, baseline, ceiling = rounds * period + 1, .226, .976
    rates, scale, offset, modulus = (.99950, .00019, .00021, .00010), 47, 103, 521
    EDGE, CHOICE, FILLER = 32, 128, 147
    repeated, redirect = SECURE, REVERSE

    def generate_edges(self):
        left, right = self.rng.sample(range(1, self.vertices + 1), 2)
        fixed = {(0, left), (0, right), (left, 7), (right, 8)}
        candidates = [(a, b) for a, b in combinations(range(9), 2) if a < 7 and not a == 0 and (a, b) not in fixed]
        return tuple(self.rng.sample(sorted(fixed) + self.rng.sample(candidates, 8), 12))

    def initialize(self):
        self.costs = tuple(tuple(self.rng.randrange(1, 5) for _ in range(self.vertices)) for _ in range(self.rounds))
        self.graphs = tuple((self.generate_edges(), self.generate_edges()) for _ in range(self.rounds))
        self.orders = tuple(tuple(self.rng.sample(range(1, self.vertices + 1), self.vertices)) for _ in range(self.rounds))
        self.grade, self.credit = self.rng.uniform(.984, 1.), 0
        self.removed, self.valid = 0, True

    def observe(self, regime, active):
        block, time = divmod(self.age, self.period)
        reading = self.FILLER
        if block < self.rounds:
            edited = regime == 'dynamics' and active
            edge_index = time - 7 - int(edited)
            if time == 0:
                reading = 0
            elif 1 <= time <= self.vertices:
                reading = 4 * (time - 1) + self.costs[block][time - 1]
            elif 0 <= edge_index < 12:
                left, right = self.graphs[block][edited][edge_index]
                reading = self.EDGE + 9 * left + right
            elif 21 <= time < 21 + self.vertices:
                reading = self.CHOICE + self.orders[block][time - 21]
        return self.coded(reading, regime, active)

    def update(self, command, regime, active):
        block, time = divmod(self.age, self.period)
        if time == 0:
            self.removed, self.valid = 0, True
        if 21 <= time < 21 + self.vertices:
            self.valid &= command in DRIVE
            if command == REVERSE:
                self.removed |= 1 << self.orders[block][time - 21]
        if time == self.settlement and self.valid:
            edges = self.graphs[block][regime == 'dynamics' and active]
            goal = 8 if regime == 'objective' and active else 7
            costs = self.costs[block]
            if not connected(edges, self.removed, goal):
                self.credit += cut_cost(costs, self.removed) == minimum_separator(edges, costs, goal)[0]
        self.fault(command)

    def quality(self, _regime, _active):
        return self.grade if self.credit == self.rounds else 0.

    @classmethod
    def remember(cls, reading, memory, _command, law):
        if reading == 0 or memory is None:
            return (), (), None
        costs, edges, selected = memory
        if 1 <= reading <= 4 * cls.vertices:
            costs = (*costs, 1 + (reading - 1) % 4)
        elif cls.EDGE <= reading < cls.CHOICE:
            edges = (*edges, divmod(reading - cls.EDGE, 9))
        elif cls.CHOICE < reading <= cls.CHOICE + cls.vertices and selected is None:
            _, selected = minimum_separator(edges, costs, 8 if law == 'objective' else 7)
        return costs, edges, selected

    @classmethod
    def expert(cls, reading, memory, _law):
        if cls.CHOICE < reading <= cls.CHOICE + cls.vertices:
            return DRIVE[bool(memory[2] & (1 << (reading - cls.CHOICE)))]
        return KEEP


def plastic_step(force, setpoint, command, altered):
    step = .19 if altered else .225
    thrust = step * (int(command == REVERSE) - int(command == SECURE))
    next_force = max(-.94, min(.94, .72 * force + thrust))
    hardening = (.28 if next_force >= 0 else .34) + .25 * abs(setpoint)
    strain = .55 * max(0., abs(next_force) - hardening)
    return next_force, setpoint + (-strain if next_force < 0 else strain)


class PlasticSetting(DelayedChallenge):
    """Set permanent strain under asymmetric yielding and strain hardening."""

    rounds, period = 4, 26
    horizon, baseline, ceiling = rounds * period + 1, .232, .982
    rates, scale, offset, modulus = (.99953, .00019, .00019, .00009), 41, 151, 262147
    TARGETS = (-.36, -.23, .23, .36)
    BODY, BINS, FIXED = 16, 201, 50000

    def initialize(self):
        self.targets = tuple(self.rng.randrange(len(self.TARGETS)) for _ in range(self.rounds))
        self.force, self.setpoint, self.credit = 0., 0., 0.
        self.grade, self.fixed = self.rng.uniform(.984, 1.), False

    @classmethod
    def bin(cls, value):
        return max(0, min(cls.BINS - 1, round((value + 1) * 100)))

    def observe(self, regime, active):
        block, time = divmod(self.age, self.period)
        if block == self.rounds:
            reading = 0
        elif time == 0:
            reading = 1 + self.targets[block]
        elif self.fixed:
            reading = self.FIXED
        else:
            measured = 0. if regime == 'observation' and active else self.setpoint
            reading = self.BODY + self.bin(self.force) + self.BINS * self.bin(measured)
        return self.coded(reading, regime, active)

    def update(self, command, regime, active):
        block, time = divmod(self.age, self.period)
        if time == 0:
            self.force, self.setpoint, self.fixed = 0., 0., False
        if not self.fixed and command == FAST:
            target = self.TARGETS[self.targets[block]]
            target *= -1 if regime == 'objective' and active else 1
            self.credit += self.grade * max(0., 1. - 4 * max(0., abs(self.setpoint - target) - .055))
            self.fixed = True
        elif not self.fixed:
            self.force, self.setpoint = plastic_step(self.force, self.setpoint, command, regime == 'dynamics' and active)
        self.fault(command)

    def quality(self, _regime, _active):
        return self.credit / self.rounds

    @classmethod
    def remember(cls, reading, memory, last, law):
        if 1 <= reading <= len(cls.TARGETS):
            return cls.TARGETS[reading - 1] * (-1 if law == 'objective' else 1), 0., 0.
        if cls.BODY <= reading < cls.FIXED and memory is not None:
            target, force, setting = memory
            return target, *plastic_step(force, setting, last, law == 'dynamics')
        return memory

    @classmethod
    def expert(cls, reading, memory, law):
        if not reading or reading == cls.FIXED or memory is None:
            return KEEP
        target, force, setting = memory
        gap = target - setting
        return FAST if abs(gap) <= .055 else DRIVE[gap > 0]


TASKS = {FLUORESCENCE: Fluorescence, WINDING: Winding, SEPARATOR: Separator, PLASTIC: PlasticSetting, REFUSAL: Separator}

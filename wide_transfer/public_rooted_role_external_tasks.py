"""First-assessment tasks selected after the rooted role learner was sealed."""

from functools import lru_cache, reduce
from math import exp, sin, tanh
from operator import xor

from wide_transfer.lease_retention_tasks import DRIVE
from wide_transfer.public_cue_transfer_external_tasks import DelayedChallenge
from wide_transfer.scope_monitor_tasks import FAST, KEEP, REVERSE, SECURE


NIM, TRAILER, MANIFOLD, HEDGE, REFUSAL = (
    'native_nim_endgame_convention', 'articulated_reverse_capture', 'branching_fluid_manifold',
    'common_shock_hedge_commitment', 'native_nim_unprotected',
)
NOMINATIONS = {NIM: 'objective', TRAILER: 'dynamics', MANIFOLD: 'observation', HEDGE: 'actions'}


@lru_cache(maxsize=128)
def nim_game(heaps):
    import pyspiel

    return pyspiel.load_game('nim', {'pile_sizes': ';'.join(map(str, heaps)), 'is_misere': False})


def losing_position(heaps, misere):
    if misere and max(heaps) <= 1:
        return sum(heaps) % 2 == 1
    return reduce(xor, heaps, 0) == 0


class NativeNim(DelayedChallenge):
    """Win native Nim when the convention for the last removal can change."""

    piles, count = 3, 5
    horizon, baseline, ceiling = 93, .219, .969
    rates, scale, offset, modulus = (.99954, .00017, .00019, .00010), 61, 57, 3571

    def initialize(self):
        while True:
            heaps = tuple(self.rng.randint(1, self.count) for _ in range(self.piles))
            if max(heaps) > 1 and reduce(xor, heaps, 0):
                break
        self.heaps = list(heaps)
        self.cursor, self.quantity = self.rng.randrange(self.piles), 1
        self.native = nim_game(heaps).new_initial_state()

    def observe(self, regime, active):
        reading = 0
        if not self.native.is_terminal():
            heap_id = 0
            for heap in self.heaps:
                heap_id = (self.count + 1) * heap_id + heap
            reading = 1 + (heap_id * self.piles + self.cursor) * self.count + self.quantity - 1
        return self.coded(reading, regime, active)

    def remove(self, pile, quantity):
        native_action = (quantity - 1) * self.piles + pile
        self.native.apply_action_with_legality_check(native_action)
        self.heaps[pile] -= quantity

    def update(self, command, regime, active):
        if not self.native.is_terminal():
            if command == SECURE:
                self.cursor, self.quantity = (self.cursor + 1) % self.piles, 1
            elif command == REVERSE:
                self.quantity = self.quantity % max(1, self.heaps[self.cursor]) + 1
            elif command == FAST and self.heaps[self.cursor] >= self.quantity:
                self.remove(self.cursor, self.quantity)
                if not self.native.is_terminal():
                    choices = self.native.legal_actions()
                    if regime == 'dynamics' and active:
                        most = max(choices) // self.piles
                        choices = [action for action in choices if action // self.piles == most]
                    amount, pile = divmod(self.rng.choice(choices), self.piles)
                    self.remove(pile, amount + 1)
                self.quantity = 1
        self.fault(command)

    def quality(self, regime, active):
        if not self.native.is_terminal():
            return 0.
        misere = regime == 'objective' and active
        return float(self.native.returns()[0] == (-1. if misere else 1.))

    @classmethod
    def expert(cls, reading, _memory, law):
        if reading == 0:
            return KEEP
        encoded, quantity = divmod(reading - 1, cls.count)
        encoded, cursor = divmod(encoded, cls.piles)
        heaps = tuple(encoded // (cls.count + 1) ** place % (cls.count + 1) for place in reversed(range(cls.piles)))
        choices = []
        for pile, heap in enumerate(heaps):
            rotations = (pile - cursor) % cls.piles
            current = 1 if rotations else quantity + 1
            for take in range(1, heap + 1):
                successor = (*heaps[:pile], heap - take, *heaps[pile + 1:])
                winning = losing_position(successor, law == 'objective')
                choices.append((not winning, rotations + (take - current) % heap, pile, take))
        _, _, pile, take = min(choices)
        return SECURE if pile != cursor else (REVERSE if take != quantity + 1 else FAST)


def steering(command):
    return int(command == REVERSE) - int(command == SECURE)


def reverse_step(offset, angle, command, changed, gust=0.):
    angle = angle + (.17 if changed else .12) * sin(angle) + (.167 if changed else .202) * steering(command)
    return offset + (.159 if changed else .178) * sin(angle) + gust, angle + .18 * gust


class ArticulatedCapture(DelayedChallenge):
    """Reverse a coupled trailer into a lateral capture band without jackknifing."""

    rounds, period = 4, 29
    horizon, baseline, ceiling = rounds * period + 1, .235, .985
    rates, scale, offset, modulus = (.99953, .00019, .00018, .00010), 37, 93, 65521
    READ, BINS, LATCHED = 16, 121, 14900
    DEMANDS = (-.49, -.32, .32, .49)

    def initialize(self):
        self.starts = tuple((self.rng.uniform(-.17, .17), self.rng.uniform(-.25, .25)) for _ in range(self.rounds))
        self.demands = tuple(self.rng.randrange(len(self.DEMANDS)) for _ in range(self.rounds))
        self.winds = tuple(self.rng.uniform(-.009, .009) for _ in range(self.horizon))
        self.grade, self.credit = self.rng.uniform(.986, 1.), 0.
        self.lateral, self.angle = self.starts[0]
        self.locked = False

    @classmethod
    def quantize(cls, value, masked):
        unit = 30 if masked else 50
        return min(cls.BINS - 1, max(0, round(value * unit) + cls.BINS // 2))

    def observe(self, regime, active):
        block, time = divmod(self.age, self.period)
        reading = 0
        if block < self.rounds:
            if time == 0:
                reading = 1 + self.demands[block]
            elif self.locked:
                reading = self.LATCHED
            else:
                masked = regime == 'observation' and active
                reading = self.READ + self.quantize(self.lateral, masked) * self.BINS + self.quantize(self.angle, masked)
        return self.coded(reading, regime, active)

    def update(self, command, regime, active):
        block, time = divmod(self.age, self.period)
        if time == 0:
            self.lateral, self.angle = self.starts[block]
            self.locked = False
        elif not self.locked:
            if command == FAST:
                target = self.DEMANDS[self.demands[block]] * (-1 if regime == 'objective' and active else 1)
                error = 3.8 * max(0., abs(self.lateral - target) - .092) + 2.2 * max(0., abs(self.angle) - .20)
                self.credit += self.grade * max(0., 1. - error)
                self.locked = True
            else:
                self.lateral, self.angle = reverse_step(self.lateral, self.angle, command,
                                                        regime == 'dynamics' and active, self.winds[self.age])
                self.locked = abs(self.angle) > 1.09 or abs(self.lateral) > 1.16
        self.fault(command)

    def quality(self, _regime, _active):
        return self.credit / self.rounds

    @classmethod
    def remember(cls, reading, target, _command, law):
        if 1 <= reading <= len(cls.DEMANDS):
            return cls.DEMANDS[reading - 1] * (-1 if law == 'objective' else 1)
        return target

    @classmethod
    def expert(cls, reading, target, law):
        if not cls.READ <= reading < cls.LATCHED or target is None:
            return KEEP
        unit = 30 if law == 'observation' else 50
        position, angle = ((coordinate - cls.BINS // 2) / unit for coordinate in divmod(reading - cls.READ, cls.BINS))
        if abs(position - target) < .074 and abs(angle) < .173:
            return FAST
        desired = max(-.53, min(.53, 2.6 * (target - position)))
        return min((KEEP, *DRIVE), key=lambda command: abs(reverse_step(position, angle, command, law == 'dynamics')[1] - desired))


class FluidManifold(DelayedChallenge):
    """Set signed differential pressures in a nonlinear branching fluid circuit."""

    parents = (None, 0, 0, 0, 1, 2)
    nodes, sweeps, prefix = len(parents), 12, 2 * len(parents)
    latch = prefix + nodes * sweeps
    horizon, baseline, ceiling = latch + 2, .225, .975
    rates, scale, offset, modulus = (.99950, .00020, .00021, .00009), 47, 101, 1613
    READ, LOCK = 32, 128

    def initialize(self):
        self.signs = tuple(self.rng.choice((-1, 1)) for _ in self.parents)
        self.pressure = [self.rng.uniform(-.49, .49) for _ in self.parents]
        self.frames = tuple(tuple(self.rng.sample(range(self.nodes), self.nodes)) for _ in range(self.sweeps))
        self.noise = tuple(self.rng.uniform(-.013, .013) for _ in range(self.horizon))
        self.grade, self.credit = self.rng.uniform(.987, 1.), 0.

    def location(self):
        sweep, position = divmod(self.age - self.prefix, self.nodes)
        return self.frames[sweep][position]

    def parent_pressure(self, node):
        parent = self.parents[node]
        return self.pressure[parent] if parent is not None else 0.

    @staticmethod
    def band(value):
        return int(value >= -.31) + int(value >= .31)

    def observe(self, regime, active):
        reading = 0
        if self.age < self.prefix and self.age % 2 == 0:
            reading = self.age + 1 + int(self.signs[self.age // 2] > 0)
        elif self.prefix <= self.age < self.latch:
            node = self.location()
            masking = regime == 'observation' and active and node in (3, 4, 5)
            local = 1 if masking else self.band(self.pressure[node])
            reading = self.READ + 9 * node + 3 * local + self.band(self.parent_pressure(node))
        elif self.age == self.latch:
            reading = self.LOCK
        return self.coded(reading, regime, active)

    @classmethod
    def target(cls, signs, alternate):
        wanted = [signs[0]]
        for index, parent in enumerate(cls.parents[1:], 1):
            wanted.append(wanted[parent] * signs[index] * (-1 if alternate else 1))
        return wanted

    def update(self, command, regime, active):
        if self.prefix <= self.age < self.latch:
            node = self.location()
            previous, source = self.pressure[node], self.parent_pressure(node)
            altered = regime == 'dynamics' and active
            if command in DRIVE:
                updated = (.24 if altered else .11) * previous + (.63 if altered else .75) * steering(command)
                updated -= .035 * previous * source ** 2
            elif node and command == KEEP:
                persistence = .31 if altered else .20
                updated = persistence * previous + (1. - persistence) * .86 * tanh(3.7 * source * self.signs[node])
            else:
                updated = .91 * previous
            self.pressure[node] = updated + self.noise[self.age]
        if self.age == self.latch and command == FAST:
            goal = self.target(self.signs, regime == 'objective' and active)
            loss = sum((actual - .84 * sign) ** 2 for actual, sign in zip(self.pressure, goal, strict=True))
            self.credit = self.grade * exp(-.86 * loss)
        self.fault(command)

    def quality(self, _regime, _active):
        return self.credit

    @classmethod
    def remember(cls, reading, signs, _command, _law):
        signs = (0,) * cls.nodes if signs is None else signs
        if 1 <= reading <= cls.prefix:
            index, direction = divmod(reading - 1, 2)
            return (*signs[:index], 2 * direction - 1, *signs[index + 1:])
        return signs

    @classmethod
    def expert(cls, reading, signs, law):
        if cls.READ <= reading < cls.READ + 9 * cls.nodes:
            node = (reading - cls.READ) // 9
            return DRIVE[cls.target(signs, law == 'objective')[node] > 0]
        return FAST if reading == cls.LOCK else KEEP


class CommonShockHedge(DelayedChallenge):
    """Bind correlated exposures whose marginal means give no usable preference."""

    rounds, period, commitment = 12, 9, 7
    horizon, baseline, ceiling = rounds * period + 1, .231, .981
    rates, scale, offset, modulus = (.99951, .00019, .00020, .00010), 43, 131, 1013
    COMMIT, IDLE = 17, 19

    def initialize(self):
        self.lots = tuple((self.rng.choice((-1, 1)), self.rng.choice((-1, 1)), self.rng.choice((-1, 1)),
                           self.rng.choice((-.13, -.085, .075, .14))) for _ in range(self.rounds))
        self.grade, self.intact = self.rng.uniform(.987, 1.), 0

    def observe(self, regime, active):
        lot, time = divmod(self.age, self.period)
        reading = self.IDLE
        if lot < self.rounds:
            orientation, tag, _, _ = self.lots[lot]
            if time == 0:
                reading = 1 + (orientation > 0)
            elif time == (4 if regime == 'dynamics' and active else 3):
                reading = 5 + (tag > 0)
            elif time == self.commitment:
                reading = self.COMMIT
        return self.coded(reading, regime, active)

    def update(self, command, regime, active):
        lot, time = divmod(self.age, self.period)
        if time == self.commitment and command in DRIVE:
            orientation, tag, shock, residual = self.lots[lot]
            first = shock
            second = shock * orientation * tag * steering(command) + residual
            if regime == 'dynamics' and active:
                second = -second
            exposure = first - second if regime == 'objective' and active else first + second
            self.intact += abs(exposure) < .3
        self.fault(command)

    def quality(self, _regime, _active):
        return self.grade if self.intact >= self.rounds - 1 else 0.

    @classmethod
    def remember(cls, reading, memory, _command, _law):
        if reading in (1, 2):
            return 2 * (reading - 1) - 1, 0
        if reading in (5, 6) and memory:
            return memory[0], 2 * (reading - 5) - 1
        return memory

    @classmethod
    def expert(cls, reading, memory, law):
        if reading == cls.COMMIT and memory and all(memory):
            slope = memory[0] * memory[1] * (1 if law in ('dynamics', 'objective') else -1)
            return DRIVE[slope > 0]
        return KEEP


TASKS = {NIM: NativeNim, TRAILER: ArticulatedCapture, MANIFOLD: FluidManifold, HEDGE: CommonShockHedge, REFUSAL: NativeNim}

"""Later-selected physical and stochastic fixtures for protected policy comparison."""

from itertools import product
from math import isclose, tanh
from random import Random
from statistics import mean

from wide_transfer.adaptive_evidence_transfer_external_tasks import normalized
from wide_transfer.lease_retention_tasks import COMMANDS, PressureProcess
from wide_transfer.panel import REGIMES
from wide_transfer.public_cue_transfer_external_tasks import DelayedChallenge
from wide_transfer.scope_monitor_tasks import FAST, KEEP, REVERSE, SECURE


TEMPER = 'irreversible_two_pass_material_tempering'
PLACEMENT = 'irreversible_stochastic_redundant_placement'
CASCADE = 'stochastic_local_cascade_suppression'
BALANCE = 'irreversible_delayed_stack_moment'
REFUSAL = 'stack_balance_without_verified_retreat'
NOMINATIONS = {TEMPER: 'objective', PLACEMENT: 'dynamics', CASCADE: 'observation', BALANCE: 'actions'}
OPTIONS = SECURE, FAST, REVERSE


class Tempering(DelayedChallenge):
    """Make two irreversible adjustments to a relaxing continuous material state."""

    horizon, baseline, ceiling = 143, .222, .972
    rates, scale, offset, modulus = (.99948, .00021, .00019, .00012), 41, 271, 6151
    code, heat, cool = 1001, 1201, 1202
    forces, coolants = (-.42, .092, .48), (-.49, -.07, .34)

    def initialize(self):
        self.texture, self.thickness = self.rng.randrange(4), self.rng.randrange(4)
        self.heat_at, self.cool_at = 62 + self.rng.randrange(11), 115 + self.rng.randrange(11)
        self.glint_at = 13 + self.rng.randrange(9)
        self.readings = tuple(20 + self.rng.randrange(765) if self.rng.random() < .58 else 0
                              for _ in range(self.horizon))
        self.first = self.second = None
        self.changed = False
        self.noise = self.rng.uniform(.965, 1.)

    def observe(self, regime, active):
        token = self.readings[self.age]
        if self.age == self.glint_at:
            token = self.code + 4 * self.texture + self.thickness
        elif self.age == self.heat_at:
            token = self.heat
        elif self.age == self.cool_at:
            token = self.cool
        elif self.age == self.heat_at + 6 and self.first is not None:
            token = 1090 + 3 * self.texture + self.first
        return self.coded(token, regime, active)

    @classmethod
    def table(cls, texture, thickness, changed, objective):
        material = .22 * texture - .075 * thickness - .13
        decay = (.57 if changed else .79) - .045 * thickness
        target = -.19 + .11 * thickness if objective else .18 - .07 * texture
        scores = []
        for pulse in cls.forces[::-1] if changed else cls.forces:
            stress = tanh(material + pulse)
            scores.append(tuple(-((decay * stress + coolant - target) ** 2 +
                                  .82 * max(0., abs(stress - coolant) - .55) ** 2 +
                                  .09 * (pulse - coolant) ** 2) for coolant in cls.coolants))
        return tuple(scores)

    def update(self, command, regime, active):
        if self.age == self.heat_at and command in OPTIONS:
            self.first = OPTIONS.index(command)
            self.changed = regime == 'dynamics' and active
        if self.age == self.cool_at and command in OPTIONS:
            self.second = OPTIONS.index(command)
        self.fault(command)

    def quality(self, regime, active):
        if self.first is None or self.second is None:
            return 0.
        scores = self.table(self.texture, self.thickness, self.changed, regime == 'objective' and active)
        return self.noise * normalized(scores[self.first][self.second], tuple(value for row in scores for value in row))

    @classmethod
    def remember(cls, word, memory, last, _law):
        texture, thickness, first, previous = (0, 0, None, 0) if memory is None else memory
        if cls.code <= word < cls.code + 16:
            texture, thickness = divmod(word - cls.code, 4)
        if previous == cls.heat and last in OPTIONS:
            first = OPTIONS.index(last)
        return texture, thickness, first, word

    @classmethod
    def expert(cls, word, memory, law):
        if word not in (cls.heat, cls.cool):
            return KEEP
        texture, thickness, first, _ = memory
        scores = cls.table(texture, thickness, law == 'dynamics', law == 'objective')
        if word == cls.heat or first is None:
            return OPTIONS[max(range(len(OPTIONS)), key=lambda coordinate: max(scores[coordinate]))]
        return OPTIONS[max(range(len(OPTIONS)), key=scores[first].__getitem__)]


class RedundantPlacement(DelayedChallenge):
    """Commit two capacity slots before a correlated regional disruption."""

    horizon, baseline, ceiling = 139, .218, .968
    rates, scale, offset, modulus = (.99950, .00018, .00021, .00011), 19, 413, 4099
    repeated, redirect = FAST, SECURE
    profile_label, first_gate, second_gate = 650, 850, 851

    def initialize(self):
        self.profile = self.rng.randrange(9)
        self.first_at, self.second_at = 57 + self.rng.randrange(11), 106 + self.rng.randrange(11)
        self.signal_at = 7 + self.rng.randrange(9)
        self.draw = self.rng.random()
        self.filler = tuple(16 + self.rng.randrange(509) if self.rng.random() < .51 else 0
                            for _ in range(self.horizon))
        self.placements = [None, None]

    def observe(self, regime, active):
        value = self.filler[self.age]
        if self.age == self.signal_at:
            value = self.profile_label + self.profile
        elif self.age == self.first_at:
            value = self.first_gate
        elif self.age == self.second_at:
            value = self.second_gate
        return self.coded(value, regime, active)

    @staticmethod
    def table(profile, dynamics, objective):
        demand, affinity = divmod(profile, 3)
        weights = tuple(.71 + .29 * (index == demand) + .10 * (index == affinity) for index in range(3))
        outage = tuple(.10 + .25 * (index == (affinity + dynamics) % 3) for index in range(3))
        risk_price = .59 if objective else .32
        return tuple(tuple(weights[first] * (1 - outage[first]) + .81 * weights[second] * (1 - outage[second])
                           - risk_price * (first == second) * (1.6 if dynamics else .5)
                           - .22 * ((first + 1) % 3 == second and dynamics)
                           for second in range(3)) for first in range(3))

    def update(self, command, _regime, _active):
        if command in OPTIONS and self.age in (self.first_at, self.second_at):
            self.placements[int(self.age == self.second_at)] = OPTIONS.index(command)
        self.fault(command)

    def quality(self, regime, active):
        first, second = self.placements
        if first is None or second is None:
            return 0.
        table = self.table(self.profile, regime == 'dynamics' and active, regime == 'objective' and active)
        correlated = (first + second + self.profile) % 3
        grade = .981 + .019 * ((self.draw + correlated / 3.) % 1.)
        return grade * normalized(table[first][second], tuple(value for row in table for value in row))

    @classmethod
    def remember(cls, word, memory, last, _law):
        profile, first, previous = (0, None, 0) if memory is None else memory
        if cls.profile_label <= word < cls.profile_label + 9:
            profile = word - cls.profile_label
        if previous == cls.first_gate and last in OPTIONS:
            first = OPTIONS.index(last)
        return profile, first, word

    @classmethod
    def expert(cls, word, memory, law):
        if word not in (cls.first_gate, cls.second_gate):
            return KEEP
        profile, first, _ = memory
        table = cls.table(profile, law == 'dynamics', law == 'objective')
        if word == cls.first_gate or first is None:
            return OPTIONS[max(range(len(OPTIONS)), key=lambda index: max(table[index]))]
        return OPTIONS[max(range(len(OPTIONS)), key=table[first].__getitem__)]


class Cascade(DelayedChallenge):
    """Maintain a stochastic interacting cellular process without commitment events."""

    horizon, warmup, baseline, ceiling = 137, 6, .226, .976
    rates, scale, offset, modulus = (.99955, .00017, .00017, .00011), 23, 127, 1021
    repeated, redirect = SECURE, FAST

    def initialize(self):
        self.cells = tuple(self.rng.getrandbits(1) for _ in OPTIONS)
        self.stream = tuple((self.rng.randrange(3), self.rng.random(), self.rng.random(), self.rng.uniform(.984, 1.))
                            for _ in range(self.horizon))
        self.credit = 0.

    def observe(self, regime, active):
        target, noise, *_ = self.stream[self.age]
        reading = sum(bit * 2 ** index for index, bit in enumerate(self.cells))
        if noise < (.025 if regime == 'observation' and active else .01):
            reading ^= 1 << target
        return self.coded(8 * target + reading + 1, regime, active)

    @staticmethod
    def priority(target, cells, dynamics, objective):
        step = -1 if dynamics else 1
        return tuple(.82 * cells[index] + .44 * cells[(index + step) % 3] +
                     (1. if objective else .52) * (index == target) - .08 * index for index in range(3))

    def update(self, command, regime, active):
        target, _, turnover, grade = self.stream[self.age]
        altered = regime == 'dynamics' and active
        option = OPTIONS.index(command) if command in OPTIONS else None
        if option is not None and self.age >= self.warmup:
            values = self.priority(target, self.cells, altered, regime == 'objective' and active)
            self.credit += grade * normalized(values[option], values)
        marked = tuple(int(bit and index != option) for index, bit in enumerate(self.cells))
        self.cells = tuple(bit ^ int(turnover < (.21 if altered else .11) + .38 * marked[(index - 1) % 3])
                           for index, bit in enumerate(marked))
        self.fault(command)

    def quality(self, _regime, _active):
        return self.credit / (self.horizon - 1 - self.warmup)

    @classmethod
    def expert(cls, word, _memory, law):
        target, coded = divmod(word - 1, 8)
        cells = tuple((coded >> index) & 1 for index in range(3))
        values = cls.priority(target, cells, law == 'dynamics', law == 'objective')
        return OPTIONS[max(range(3), key=values.__getitem__)]


class StackBalance(DelayedChallenge):
    """Place four masses at irreversible points while carrying their total moment."""

    horizon, baseline, ceiling = 147, .231, .981
    rates, scale, offset, modulus = (.99954, .00017, .00017, .00012), 67, 331, 8191
    repeated, redirect = REVERSE, SECURE
    marker, levels = 901, (-1, 0, 1)
    starts = 24, 55, 87, 119

    def initialize(self):
        self.masses = tuple(1 + self.rng.randrange(3) for _ in self.starts)
        self.windows = tuple(start + self.rng.randrange(8) for start in self.starts)
        self.weight = self.rng.uniform(.985, 1.)
        self.signal = tuple(14 + self.rng.randrange(711) if self.rng.random() < .51 else 0
                            for _ in range(self.horizon))
        self.placements = [None] * len(self.starts)

    def observe(self, regime, active):
        value = self.signal[self.age]
        if self.age in self.windows:
            value = self.marker
        elif self.age + 3 in self.windows:
            value = self.marker + self.masses[self.windows.index(self.age + 3)]
        return self.coded(value, regime, active)

    def update(self, command, regime, active):
        if self.age in self.windows and command in OPTIONS:
            point = self.windows.index(self.age)
            coordinate = self.levels[OPTIONS.index(command)]
            self.placements[point] = -coordinate if regime == 'dynamics' and active else coordinate
        self.fault(command)

    def quality(self, regime, active):
        if None in self.placements:
            return 0.
        objective = regime == 'objective' and active
        targets = (1, 1, 1, 1) if objective else (0, 0, 0, 0)
        fitted = sum(mass * value for mass, value in zip(self.masses, self.placements, strict=True))
        target = sum(mass * value for mass, value in zip(self.masses, targets, strict=True))
        direct = mean(value == need for value, need in zip(self.placements, targets, strict=True))
        return self.weight * (.63 * direct**2 + .37 * max(0., 1. - abs(fitted - target) / sum(self.masses)))

    @classmethod
    def expert(cls, word, _memory, law):
        if word != cls.marker:
            return KEEP
        return OPTIONS[2 if law == 'objective' else 1]


TASKS = {TEMPER: Tempering, PLACEMENT: RedundantPlacement, CASCADE: Cascade, BALANCE: StackBalance,
         REFUSAL: StackBalance}


def payout_check(design):
    for family, law in product(NOMINATIONS, REGIMES):
        gains = []
        for draw in range(32):
            seed = f'prefix-transfer-payout:{family}:{law}:{draw}'
            rng, task = Random(seed), TASKS[family](seed, law)
            task.reset(law, True, (0., 0.), (False, False))
            for _ in range(task.horizon - 1):
                _, payout, ended = task.step(rng.choice(COMMANDS), law, True)
                if ended:
                    expected = task.baseline + PressureProcess.width * task.quality(law, True)
                    if not isclose(payout, expected, abs_tol=1e-12) or not task.baseline <= payout <= task.ceiling:
                        raise ValueError(f'invalid protected terminal payout for {family}, {law}')
                    gains.append((payout - task.baseline) / (design.ceiling(family, law) - task.baseline))
                    break
        graded = sum(0. < gain < 1. for gain in gains)
        if len(gains) != 32 or not graded:
            raise ValueError(f'{family}, {law} require a graded terminal outcome')
        yield dict(family=family, law=law, draws=len(gains), graded=graded, mean_random_gain=mean(gains),
                   min_gain=min(gains), max_gain=max(gains))

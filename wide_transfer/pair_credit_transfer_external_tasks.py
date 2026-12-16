"""Later-selected environments with distinct continuous and delayed-feedback mechanisms."""

from itertools import product
from math import isclose, tanh
from random import Random
from statistics import mean

from wide_transfer.adaptive_evidence_transfer_external_tasks import normalized
from wide_transfer.lease_retention_tasks import COMMANDS, PressureProcess
from wide_transfer.panel import REGIMES
from wide_transfer.public_cue_transfer_external_tasks import DelayedChallenge
from wide_transfer.scope_monitor_tasks import FAST, KEEP, REVERSE, SECURE


RESONANCE = 'continuous_nonlinear_resonance_damping'
REDUNDANCY = 'stochastic_restless_redundancy_selection'
OPTICS = 'irreversible_dual_exposure_spectrometry'
RING = 'stochastic_irreversible_ring_alignment'
REFUSAL = 'ring_alignment_without_verified_retreat'
NOMINATIONS = {RESONANCE: 'dynamics', REDUNDANCY: 'observation', OPTICS: 'objective', RING: 'actions'}
CONCENTRATED = OPTICS, RING
OPTIONS = SECURE, FAST, REVERSE


class Resonance(DelayedChallenge):
    """Regulate two interacting continuous modes with random disturbances."""

    horizon, warmup, baseline, ceiling = 131, 8, .226, .976
    rates, scale, offset, modulus = (.99955, .00018, .00017, .00010), 37, 223, 2063
    repeated, redirect = REVERSE, SECURE
    pulses = {SECURE: (-.27, .15), FAST: (.08, -.23), REVERSE: (.24, .09), KEEP: (0., 0.)}

    def initialize(self):
        mode = self.rng.randrange(3)
        self.schedule = []
        for _ in range(self.horizon):
            if self.rng.random() < .22:
                mode = self.rng.randrange(3)
            self.schedule.append((mode, self.rng.uniform(-.002, .002), self.rng.uniform(-.002, .002),
                                  self.rng.uniform(.985, 1.)))
        self.mode_amplitudes, self.credit = (0., 0.), 0.

    def observe(self, regime, active):
        return self.coded(1 + self.schedule[self.age][0], regime, active)

    @classmethod
    def transition(cls, state, reading, command, altered):
        x, y = state
        u, v = cls.pulses[command]
        drive = reading - 2
        shear = .19 * drive + (.21 if altered else .06)
        decay = .76 if altered else .62
        return tanh(decay * x - shear * y + .13 * drive + u), tanh(shear * x + decay * y + v)

    @classmethod
    def scores(cls, state, reading, dynamics, objective):
        target = ((2 - reading) * .34, .19) if objective else ((reading - 2) * .34, -.19)
        arrivals = [cls.transition(state, reading, option, dynamics) for option in OPTIONS]
        return tuple(-((x - target[0]) ** 2 + 1.3 * (y - target[1]) ** 2) for x, y in arrivals)

    def update(self, command, regime, active):
        mode, first, second, grade = self.schedule[self.age]
        shifted = regime == 'dynamics' and active
        if self.age >= self.warmup and command in OPTIONS:
            scores = self.scores(self.mode_amplitudes, 1 + mode, shifted, regime == 'objective' and active)
            self.credit += grade * normalized(scores[OPTIONS.index(command)], scores)
        x, y = self.transition(self.mode_amplitudes, 1 + mode, command, shifted)
        self.mode_amplitudes = x + first, y + second
        self.fault(command)

    def quality(self, _regime, _active):
        return self.credit / (self.horizon - 1 - self.warmup)

    @classmethod
    def remember(cls, word, memory, last, law):
        state = (0., 0.) if memory is None else cls.transition(memory[0], memory[1], last, law == 'dynamics')
        return state, word

    @classmethod
    def expert(cls, word, memory, law):
        scores = cls.scores(memory[0], word, law == 'dynamics', law == 'objective')
        return OPTIONS[max(range(len(OPTIONS)), key=scores.__getitem__)]


class Redundancy(DelayedChallenge):
    """Choose a transmission mode while an unobserved channel wears or recovers."""

    horizon, warmup, baseline, ceiling = 139, 5, .232, .982
    rates, scale, offset, modulus = (.99953, .00022, .00015, .00010), 17, 53, 257
    repeated, redirect = SECURE, FAST

    def initialize(self):
        self.channel = self.rng.getrandbits(1)
        self.noise = tuple((self.rng.randrange(3), self.rng.random(), self.rng.random(), self.rng.uniform(.982, 1.))
                           for _ in range(self.horizon))
        self.credit = 0.

    def observe(self, regime, active):
        profile, noise, *_ = self.noise[self.age]
        flipping = noise < (.025 if regime == 'observation' and active else .009)
        return self.coded(1 + 2 * profile + (self.channel ^ flipping), regime, active)

    @staticmethod
    def utilities(profile, channel, dynamics, objective):
        preferred = channel ^ dynamics ^ objective
        if profile == 2:
            preferred = 2
        return tuple(1. if index == preferred else (.36 if index == 2 else .07) for index in range(len(OPTIONS)))

    def update(self, command, regime, active):
        profile, _, turnover, grade = self.noise[self.age]
        dynamics = regime == 'dynamics' and active
        if self.age >= self.warmup and command in OPTIONS:
            scores = self.utilities(profile, self.channel, dynamics, regime == 'objective' and active)
            self.credit += grade * scores[OPTIONS.index(command)]
        loaded = command == OPTIONS[self.channel]
        self.channel ^= turnover < (.21 if dynamics else .11) + .13 * loaded
        self.fault(command)

    def quality(self, _regime, _active):
        return self.credit / (self.horizon - 1 - self.warmup)

    @classmethod
    def expert(cls, word, _memory, law):
        profile, channel = divmod(word - 1, 2)
        scores = cls.utilities(profile, channel, law == 'dynamics', law == 'objective')
        return OPTIONS[max(range(len(OPTIONS)), key=scores.__getitem__)]


class Spectrometry(DelayedChallenge):
    """Select an irreversible filter and then an exposure with coupled saturation."""

    horizon, baseline, ceiling = 143, .234, .984
    rates, scale, offset, modulus = (.99950, .00020, .00018, .00012), 47, 307, 4099
    first_read, filter_gate, exposure_gate = 701, 901, 902
    strengths, exposures = (.61, .94, 1.24), (.72, 1., 1.37)

    def initialize(self):
        self.profile, self.background = self.rng.randrange(5), self.rng.randrange(5)
        self.preview = 13 + self.rng.randrange(7)
        self.filter_time, self.exposure_time = 67 + self.rng.randrange(11), 117 + self.rng.randrange(9)
        self.nuisance = tuple(30 + self.rng.randrange(541) if self.rng.random() < .42 else 0
                              for _ in range(self.horizon))
        self.filter_choice = self.exposure_choice = None
        self.changed_filter = False
        self.grade = self.rng.uniform(.983, 1.)

    def observe(self, regime, active):
        word = self.nuisance[self.age]
        if self.age == self.preview:
            word = self.first_read + 5 * self.profile + self.background
        elif self.age == self.filter_time:
            word = self.filter_gate
        elif self.age == self.exposure_time:
            word = self.exposure_gate
        elif self.age == self.filter_time + 4 and self.filter_choice is not None:
            word = 790 + 3 * self.profile + self.filter_choice
        return self.coded(word, regime, active)

    @classmethod
    def table(cls, profile, background, dynamics, objective):
        signal = .56 + .19 * profile
        background = .14 + .095 * background
        target = (.67 + .18 * background) if objective else (1.01 - .27 * background)
        rows = []
        strengths = cls.strengths[::-1] if dynamics else cls.strengths
        for transmission in strengths:
            values = []
            for duration in cls.exposures:
                intensity = duration * transmission * (signal + .30 * background * transmission)
                excess = max(0., intensity - (1.09 if objective else 1.17))
                values.append(-((intensity - target) ** 2 + 1.3 * excess ** 2 + .035 * duration * background))
            rows.append(tuple(values))
        return tuple(rows)

    def update(self, command, regime, active):
        if self.age == self.filter_time and command in OPTIONS:
            self.filter_choice = OPTIONS.index(command)
            self.changed_filter = regime == 'dynamics' and active
        if self.age == self.exposure_time and command in OPTIONS:
            self.exposure_choice = OPTIONS.index(command)
        self.fault(command)

    def quality(self, regime, active):
        if self.filter_choice is None or self.exposure_choice is None:
            return 0.
        table = self.table(self.profile, self.background, self.changed_filter, regime == 'objective' and active)
        return self.grade * normalized(table[self.filter_choice][self.exposure_choice],
                                       tuple(value for row in table for value in row))

    @classmethod
    def remember(cls, word, memory, last, _law):
        profile, background, selected, previous = (0, 0, None, 0) if memory is None else memory
        if cls.first_read <= word < cls.first_read + 25:
            profile, background = divmod(word - cls.first_read, 5)
        if previous == cls.filter_gate and last in OPTIONS:
            selected = OPTIONS.index(last)
        return profile, background, selected, word

    @classmethod
    def expert(cls, word, memory, law):
        if word not in (cls.filter_gate, cls.exposure_gate):
            return KEEP
        profile, background, selected, _ = memory
        table = cls.table(profile, background, law == 'dynamics', law == 'objective')
        if word == cls.filter_gate or selected is None:
            return OPTIONS[max(range(len(OPTIONS)), key=lambda index: max(table[index]))]
        return OPTIONS[max(range(len(OPTIONS)), key=table[selected].__getitem__)]


class RingAlignment(DelayedChallenge):
    """Align four irreversible couplings that share a command-dependent angular reference."""

    horizon, baseline, ceiling = 147, .219, .969
    rates, scale, offset, modulus = (.99954, .00018, .00016, .00012), 43, 431, 6151
    repeated, redirect = FAST, SECURE
    gates, label = (25, 55, 88, 122), 811

    def initialize(self):
        self.targets = tuple(self.rng.randrange(3) for _ in self.gates)
        self.delays = tuple(self.rng.randrange(6) for _ in self.gates)
        self.readings = tuple(10 + self.rng.randrange(659) if self.rng.random() < .55 else 0
                              for _ in range(self.horizon))
        self.index, self.angle, self.leading = 0, 0, None
        self.commitments = []
        self.grade = self.rng.uniform(.985, 1.)

    def arrival(self):
        return self.gates[self.index] + self.delays[self.index] + self.angle

    def observe(self, regime, active):
        reading = self.readings[self.age]
        if self.index < len(self.gates):
            arrival = self.arrival()
            if self.age == arrival - 3:
                reading = self.label + self.targets[self.index]
            elif self.age == arrival:
                reading = self.label + 3
        return self.coded(reading, regime, active)

    def update(self, command, regime, active):
        if self.index < len(self.gates) and self.age == self.arrival():
            if command in OPTIONS:
                shifted = int(regime == 'dynamics' and active)
                self.leading = (self.angle + OPTIONS.index(command) + shifted) % 3
                self.angle = self.leading
            else:
                self.leading = None
            self.commitments.append(self.leading)
            self.index += 1
        self.fault(command)

    def quality(self, regime, active):
        if any(value is None for value in self.commitments) or len(self.commitments) != len(self.gates):
            return 0.
        offset = int(regime == 'objective' and active)
        correct = sum(value == (target + offset) % 3 for value, target in zip(self.commitments, self.targets, strict=True))
        closed = (sum(self.commitments) - sum(self.targets) - offset * len(self.gates)) % 3 == 0
        return self.grade * (.76 * (correct / len(self.gates)) ** 2 + .24 * closed)

    @classmethod
    def remember(cls, word, memory, last, law):
        target, angle, previous = (0, 0, 0) if memory is None else memory
        if cls.label <= word < cls.label + 3:
            target = word - cls.label
        if previous == cls.label + 3 and last in OPTIONS:
            angle = (angle + OPTIONS.index(last) + (law == 'dynamics')) % 3
        return target, angle, word

    @classmethod
    def expert(cls, word, memory, law):
        if word != cls.label + 3:
            return KEEP
        target, angle, _ = memory
        return OPTIONS[(target + (law == 'objective') - angle - (law == 'dynamics')) % 3]


TASKS = {RESONANCE: Resonance, REDUNDANCY: Redundancy, OPTICS: Spectrometry, RING: RingAlignment, REFUSAL: RingAlignment}


def payout_check(design):
    for family, law in product(NOMINATIONS, REGIMES):
        gains = []
        for draw in range(32):
            seed = f'pair-credit-external-payout:{family}:{law}:{draw}'
            random, task = Random(seed), TASKS[family](seed, law)
            task.reset(law, True, (0., 0.), (False, False))
            for _ in range(task.horizon - 1):
                _, payout, ended = task.step(random.choice(COMMANDS), law, True)
                if ended:
                    expected = task.baseline + PressureProcess.width * task.quality(law, True)
                    if not isclose(payout, expected, abs_tol=1e-12) or not task.baseline <= payout <= task.ceiling:
                        raise ValueError(f'terminal payout does not match declared scale for {family}, {law}')
                    gains.append((payout - task.baseline) / (design.ceiling(family, law) - task.baseline))
                    break
        graded = sum(0. < gain < 1. for gain in gains)
        if len(gains) != 32 or not graded:
            raise ValueError(f'{family}, {law} require graded stochastic outcomes')
        yield dict(family=family, law=law, draws=len(gains), graded=graded, mean_random_gain=mean(gains),
                   min_gain=min(gains), max_gain=max(gains))

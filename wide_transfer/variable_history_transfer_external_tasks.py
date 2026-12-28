"""External stochastic stopping, membrane control, changing signals and interval allocation."""

from collections import Counter
from functools import cache
from math import sin

from wide_transfer.public_cue_transfer_external_tasks import DelayedChallenge
from wide_transfer.scope_monitor_tasks import FAST, KEEP, REVERSE, SECURE


PIG = 'native_pig_streak_banking'
MEMBRANE = 'nonlinear_osmotic_membrane_control'
TELEMETRY = 'within_episode_switching_beacon'
INTERVALS = 'irreversible_online_interval_coloring'
REFUSAL = 'interval_coloring_unprotected'
NOMINATIONS = {PIG: 'objective', MEMBRANE: 'dynamics', TELEMETRY: 'observation', INTERVALS: 'actions'}
CHOICES = FAST, SECURE, REVERSE


@cache
def pig():
    import pyspiel

    return pyspiel.load_game('pig', {'winscore': 120, 'horizon': 1000})


def pig_state(state):
    scores, total = str(state).splitlines()[0].split(', Turn total: ')
    return int(scores.split()[1]), int(total)


class NativePigBanking(DelayedChallenge):
    """Stop and bank a native stochastic streak before losing its unbanked value."""

    horizon, baseline, ceiling = 121, .219, .969
    rates, scale, offset, modulus = (.99946, .00021, .00022, .00011), 17, 13, 509

    def initialize(self):
        self.opens = self.rng.randint(21, 43)
        self.dice = [self.rng.random() for _ in range(self.horizon)]
        self.native = pig().new_initial_state()
        self.bank = self.streak = 0

    def observe(self, regime, active):
        reading = 0 if self.age < self.opens else 100 + min(self.streak, 99)
        return self.coded(reading, regime, active)

    def update(self, command, regime, active):
        if self.age >= self.opens and command in (SECURE, REVERSE) and not self.native.is_terminal():
            self.native.apply_action(1 if command == SECURE else 0)
            if self.native.is_chance_node():
                unit = self.dice[self.age]
                bust = .26 if active and regime == 'dynamics' else 1 / 6
                outcome = 0 if unit < bust else min(5, 1 + int(5 * (unit - bust) / (1 - bust)))
                self.native.apply_action(outcome)
            if self.native.current_player() == 1:
                self.native.apply_action(1)
            self.bank, self.streak = pig_state(self.native)
        self.fault(command)

    def quality(self, regime, active):
        return float(self.bank >= (34 if active and regime == 'objective' else 25))

    @classmethod
    def expert(cls, reading, _memory, law):
        if reading < 100:
            return KEEP
        return SECURE if reading - 100 >= (9 if law == 'objective' else 7) else REVERSE


def membrane_step(left, right, command, altered):
    difference = left - right
    permeability = .12 if altered else .064
    flux = permeability * difference * (1 + .8 * difference**2)
    added, removed = {KEEP: (0., 0.), FAST: (.11, .11), SECURE: (.157, -.059), REVERSE: (-.059, .157)}[command]
    a = left + added - flux - .058 * left - .021 * left**2
    b = right + removed + flux - .053 * right - .019 * right**2
    return min(1.4, max(a, 0.)), min(1.4, max(b, 0.))


def membrane_error(left, right, alternate):
    target = (.4, .95) if alternate else (.95, .4)
    return (left - target[0])**2 + (right - target[1])**2


class OsmoticMembrane(DelayedChallenge):
    """Keep an asymmetric concentration gradient under nonlinear cross-membrane flux."""

    horizon, start_credit, baseline, ceiling = 102, 24, .223, .973
    rates, scale, offset, modulus = (.99946, .00021, .00021, .00012), 57, 421, 8191
    width_bin, bins = .025, 57

    def initialize(self):
        self.left, self.right = self.rng.uniform(.13, .44), self.rng.uniform(.11, .39)
        phase = self.rng.uniform(0., 6.283)
        self.influx = [(self.rng.uniform(-.009, .009) + .005*sin(phase + step / 8), self.rng.uniform(-.012, .012))
                       for step in range(self.horizon)]
        self.errors = [0., 0.]
        self.powered = False

    def observe(self, regime, active):
        left, right = (min(self.bins-1, max(0, round(value / self.width_bin))) for value in (self.left, self.right))
        return self.coded(left * self.bins + right, regime, active)

    def update(self, command, regime, active):
        left, right = membrane_step(self.left, self.right, command, active and regime == 'dynamics')
        inflow, outflow = self.influx[self.age]
        self.left = max(0., min(1.4, left + inflow))
        self.right = max(0., min(1.4, right + outflow))
        self.powered |= command != KEEP
        if self.age >= self.start_credit:
            for index in range(2):
                self.errors[index] += membrane_error(self.left, self.right, bool(index))
        self.fault(command)

    def quality(self, regime, active):
        scaled = self.errors[active and regime == 'objective'] / (self.horizon - 1 - self.start_credit)
        return max(0., 1. - 1.15 * scaled) if self.powered else 0.

    @classmethod
    def expert(cls, reading, _memory, law):
        a, b = divmod(reading, cls.bins)
        return min(cls.actions, key=lambda command: membrane_error(
            *membrane_step(a * cls.width_bin, b * cls.width_bin, command, law == 'dynamics'), law == 'objective'))


class SwitchingBeacon(DelayedChallenge):
    """A persistent public sensor outlives an unannounced change in the latent source."""

    horizon, baseline, ceiling = 127, .216, .966
    rates, scale, offset, modulus = (.99950, .00018, .00021, .00011), 69, 78, 263
    REQUEST = 13

    def initialize(self):
        first = self.rng.randrange(3)
        self.sources = first, (first + self.rng.randrange(1, 3)) % 3
        self.switches = self.rng.randint(20, 52)
        self.request = self.rng.randint(91, 113)
        self.noise = [(self.rng.random(), self.rng.random(), self.rng.randrange(1, 3)) for _ in range(self.horizon)]
        self.reply, self.success = 0, False

    def observe(self, regime, active):
        word = self.REQUEST if self.age >= self.request else self.reply
        return self.coded(word, regime, active)

    def update(self, command, regime, active):
        source = self.sources[self.age >= self.switches]
        self.reply = 0
        if self.age == self.request:
            goal = (source + int(active and regime == 'objective')) % 3
            self.success = command == CHOICES[goal]
        elif self.age < self.request:
            erased, noisy, alternate = self.noise[self.age]
            detector = SECURE if active and regime == 'dynamics' else FAST
            if command == detector and erased >= .12:
                self.reply = 2 + (source + (alternate if noisy < .09 else 0)) % 3
        self.fault(command)

    def quality(self, _regime, _active):
        return float(self.success)

    @classmethod
    def remember(cls, reading, history, _command, _law):
        history = history or ()
        return (history + (reading,))[-13:] if 2 <= reading <= 4 else history

    @classmethod
    def expert(cls, reading, memory, law):
        if reading == cls.REQUEST and memory:
            recent = Counter(memory).most_common(1)[0][0] - 2
            return CHOICES[(recent + (law == 'objective')) % 3]
        return SECURE if law == 'dynamics' else FAST


class IntervalColoring(DelayedChallenge):
    """Irrevocably assign overlapping jobs to three labeled resources as they arrive."""

    horizon, baseline, ceiling = 121, .224, .974
    rates, scale, offset, modulus = (.99947, .00020, .00020, .00013), 53, 61, 353
    count, timeout, demand = 12, 3, 21

    def initialize(self):
        self.arrivals = [self.rng.randint(11, 26)]
        for _ in range(self.count - 1):
            self.arrivals.append(self.arrivals[-1] + self.rng.randint(5, 7))
        self.durations = [self.rng.randint(5, 10) for _ in self.arrivals]
        self.busy, self.assigned = [0, 0, 0], set()
        self.credit, self.alternate_credit = 0, 0

    def event(self):
        return next((index for index, opening in enumerate(self.arrivals)
                     if index not in self.assigned and opening <= self.age < opening + self.timeout), None)

    def available(self):
        return tuple(index for index, ending in enumerate(self.busy) if ending <= self.age)

    def observe(self, regime, active):
        word = self.demand + sum(1 << index for index in self.available()) if self.event() is not None else 0
        return self.coded(word, regime, active)

    def update(self, command, regime, active):
        job = self.event()
        if job is not None and command in CHOICES:
            self.assigned.add(job)
            free, lane = self.available(), CHOICES.index(command)
            if lane in free:
                duration = self.durations[job] + (3 if active and regime == 'dynamics' else 0)
                self.busy[lane] = self.age + duration
                self.credit += 1
                self.alternate_credit += lane == max(free)
        self.fault(command)

    def quality(self, regime, active):
        done = self.alternate_credit if active and regime == 'objective' else self.credit
        return float(done == self.count)

    @classmethod
    def expert(cls, reading, _memory, law):
        if reading <= cls.demand:
            return KEEP
        free = [command for index, command in enumerate(CHOICES) if (reading - cls.demand) & (1 << index)]
        return (free[-1] if law == 'objective' else free[0]) if free else KEEP


TASKS = {PIG: NativePigBanking, MEMBRANE: OsmoticMembrane, TELEMETRY: SwitchingBeacon,
         INTERVALS: IntervalColoring, REFUSAL: IntervalColoring}

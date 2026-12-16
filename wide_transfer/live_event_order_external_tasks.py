"""Later-selected pressure, nested language, native signalling and revocable reports."""

from functools import cache
from itertools import product
from math import ceil, exp, isclose, tanh
from random import Random
from statistics import mean

from wide_transfer.lease_retention_tasks import PressureProcess
from wide_transfer.panel import REGIMES
from wide_transfer.public_cue_transfer_external_tasks import DelayedChallenge
from wide_transfer.scope_monitor_tasks import FAST, KEEP, REVERSE, SECURE


WAVE = 'stochastic_water_hammer_valve_damping'
NEST = 'irreversible_nested_delimiter_commitments'
NATIVE = 'native_tiny_hanabi_changing_conventions'
REVOKE = 'stochastic_revocable_priority_reports'
REFUSAL = 'revocable_priority_without_attested_retreat'
NOMINATIONS = {WAVE: 'dynamics', NEST: 'objective', NATIVE: 'actions', REVOKE: 'observation'}
ACT = SECURE, FAST, REVERSE


def bounded(value, lower, upper):
    return min(upper, max(lower, value))


class WaterHammer(DelayedChallenge):
    """Damp a travelling pressure disturbance under a turbulent coupling edit."""

    horizon, baseline, ceiling = 99, .219, .969
    rates, scale, offset, modulus = (.99949, .00021, .00019, .00011), 73, 319, 65537
    drives = -.48, 0., .48
    bins, spacing = 17, .16

    def initialize(self):
        self.head, self.wave, self.returning = self.rng.uniform(-.4, .4), 0., 0.
        self.noise = tuple((self.rng.uniform(-.043, .043), self.rng.uniform(.975, 1.))
                           for _ in range(self.horizon))
        self.loads = []
        current = self.rng.randrange(3)
        for _ in self.noise:
            if self.rng.random() < .17:
                current = self.rng.randrange(3)
            self.loads.append(current)
        self.value = 0.

    @classmethod
    def number(cls, value):
        return bounded(round(value / cls.spacing) + cls.bins // 2, 0, cls.bins - 1)

    @classmethod
    def unbin(cls, index):
        return (index - cls.bins // 2) * cls.spacing

    def reading(self):
        return self.loads[self.age], self.number(self.head), self.number(self.wave)

    def observe(self, regime, active):
        demand, head, wave = self.reading()
        return self.coded((demand * self.bins + head) * self.bins + wave, regime, active)

    @classmethod
    def residuals(cls, context, altered, alternate):
        demand, head, wave = context
        target = .48 * (demand-1) * (-1 if alternate else 1)
        reflected = (.58 if altered else .29) * cls.unbin(wave)
        baseline = (.72 if altered else .36) * tanh(cls.unbin(head)) - reflected
        return tuple(abs(target - baseline - (.67 if altered else .86) * valve) for valve in cls.drives)

    def update(self, command, regime, active):
        disturbance, grade = self.noise[self.age]
        altered = regime == 'dynamics' and active
        alternate = regime == 'objective' and active
        incoming = self.drives[ACT.index(command)] if command in ACT else 0.
        if command in ACT:
            residuals = self.residuals(self.reading(), altered, alternate)
            regret = residuals[ACT.index(command)] ** 2 - min(residuals) ** 2
            self.value += grade * exp(-3.4 * regret)
        pressure_return = (.41 if altered else .22) * tanh(self.returning)
        self.returning = self.wave
        self.wave = (-.78 if altered else -.55) * self.wave + .36 * self.head - .47 * incoming + pressure_return
        self.head = (.64 if altered else .77) * self.head + .29 * min(.7, max(-.7, self.returning))
        self.head += incoming + disturbance
        self.fault(command)

    def quality(self, _regime, _active):
        return self.value / (self.horizon - 1)

    @classmethod
    def expert(cls, word, _memory, law):
        head_demand, wave = divmod(word, cls.bins)
        demand, head = divmod(head_demand, cls.bins)
        residuals = cls.residuals((demand, head, wave), law == 'dynamics', law == 'objective')
        return ACT[min(range(len(ACT)), key=residuals.__getitem__)]


class NestedDelimiters(DelayedChallenge):
    """Make irreversible typed closures in stochastic nested frames."""

    frames, horizon, baseline, ceiling = 7, 113, .241, .991
    rates, scale, offset, modulus = (.99948, .00021, .00018, .00013), 47, 907, 65537
    begin, close_word = 9, 10

    def initialize(self):
        self.words, self.weights = {}, {}
        cursor = 0
        for _ in range(self.frames):
            self.words[cursor] = self.begin
            symbols = [1 + self.rng.randrange(3) for _ in range(3)]
            pattern = (symbols[0], symbols[1], self.close_word, symbols[2], self.close_word, self.close_word)
            if self.rng.getrandbits(1):
                pattern = (*symbols, self.close_word, self.close_word, self.close_word)
            for word in pattern:
                cursor += self.rng.randrange(1, 3)
                self.words[cursor] = word
                if word == self.close_word:
                    self.weights[cursor] = self.rng.uniform(.981, 1.)
            cursor += self.rng.randrange(1, 4)
        self.pending, self.correct, self.value = [], 0, 0.

    def observation(self, regime, active):
        word = self.words.get(self.age, 0)
        if 1 <= word <= 3 and regime == 'dynamics' and active:
            word = 1 + word % 3
        return word

    def observe(self, regime, active):
        return self.coded(self.observation(regime, active), regime, active)

    def update(self, command, regime, active):
        word = self.words.get(self.age, 0)
        if 1 <= word <= 3:
            self.pending.append(word - 1)
        if word == self.close_word:
            target = self.pending.pop(0 if regime=='objective' and active else -1)
            if command == ACT[target]:
                self.correct += 1
                self.value += self.weights[self.age]
        self.fault(command)

    def quality(self, _regime, _active):
        return self.value / len(self.weights) if self.correct >= ceil(.80 * len(self.weights)) else 0.

    @classmethod
    def remember(cls, word, memory, previous, law):
        pending, closing = memory if memory is not None else ((), False)
        if closing:
            pending = pending[1:] if law == 'objective' else pending[:-1]
        if word == cls.begin:
            pending = ()
        if 1 <= word <= 3:
            pending = (*pending, (word - 1 - (law == 'dynamics')) % 3)
        return pending, word == cls.close_word

    @classmethod
    def expert(cls, word, memory, law):
        pending, _ = memory
        if word == cls.close_word and pending:
            return ACT[pending[0] if law=='objective' else pending[-1]]
        return KEEP


@cache
def hanabi():
    import pyspiel

    return pyspiel.load_game('tiny_hanabi')


@cache
def native_hanabi_value(private, partner, command):
    native = hanabi().new_initial_state()
    for action in (private, 1, partner, command):
        native.apply_action(action)
    if not native.is_terminal():
        raise ValueError('the two native turns must complete the cooperation game')
    return native.returns()[1] / 10


class NativeChangingConventions(DelayedChallenge):
    """Decode a partner's private signal before committing in native Tiny Hanabi."""

    rounds, horizon, baseline, ceiling = 8, 103, .223, .973
    rates, scale, offset, modulus = (.99952, .00019, .00017, .00012), 59, 1837, 65537
    start, close_word = 11, 12

    def initialize(self):
        self.readings, self.commitments, self.messages = {}, {}, {}
        cursor = 0
        for _ in range(self.rounds):
            private, convention = self.rng.getrandbits(1), self.rng.getrandbits(1)
            cursor += self.rng.randrange(1, 3)
            self.readings[cursor] = self.start
            cursor += self.rng.randrange(1, 3)
            self.readings[cursor] = 1 + convention
            cursor += self.rng.randrange(1, 4)
            self.messages[cursor] = private, convention
            cursor += self.rng.randrange(1, 4)
            self.readings[cursor] = self.close_word
            self.commitments[cursor] = private, convention, self.rng.uniform(.983, 1.)
        self.value = 0.

    def observe(self, regime, active):
        word = self.readings.get(self.age, 0)
        if self.age in self.messages:
            private, convention = self.messages[self.age]
            word = 5 + (private ^ convention ^ (regime=='dynamics' and active))
        return self.coded(word, regime, active)

    def update(self, command, regime, active):
        if command in ACT and self.age in self.commitments:
            private, convention, weight = self.commitments[self.age]
            partner = 2 * (private ^ convention ^ (regime=='dynamics' and active))
            action = ACT.index(command)
            if regime=='objective' and active and action != 1:
                action = 2 - action
            self.value += weight * native_hanabi_value(private, partner, action)
        self.fault(command)

    def quality(self, _regime, _active):
        return self.value / self.rounds

    @classmethod
    def remember(cls, word, memory, _previous, law):
        convention, private = memory if memory is not None else (0, None)
        if word in (1, 2):
            convention = word - 1
        elif word in (5, 6):
            private = (word - 5) ^ convention ^ (law=='dynamics')
        return convention, private

    @classmethod
    def expert(cls, word, memory, law):
        _, private = memory
        if word == cls.close_word and private is not None:
            return ACT[2 * (private ^ (law != 'objective'))]
        return KEEP


class RevocablePriority(DelayedChallenge):
    """Track the first still-valid report through optional stochastic cancellations."""

    rounds, horizon, baseline, ceiling = 8, 116, .229, .979
    rates, scale, offset, modulus = (.99947, .00023, .00017, .00013), 43, 1747, 65537
    start, close_word, cancel = 17, 18, 21

    def initialize(self):
        self.readings, self.targets = {}, {}
        cursor = 0
        for _ in range(self.rounds):
            rotation = self.rng.randrange(3)
            grade, cancellation = self.rng.uniform(.981, 1.), self.rng.random()
            cursor += self.rng.randrange(1, 4)
            self.readings[cursor] = self.start
            positions = sorted(self.rng.sample(range(cursor + 1, cursor + 8), 3))
            for offset, when in enumerate(positions):
                self.readings[when] = 1 + (rotation+offset) % 3
            cursor += 8
            self.readings[cursor] = self.cancel
            self.targets[cursor+1] = rotation, grade, cancellation
            cursor += 1
            self.readings[cursor] = self.close_word
        self.correct, self.value = 0, 0.

    def cancelled(self, age, regime, active):
        return self.targets[age][2] < (.12 if regime=='dynamics' and active else .045)

    def observe(self, regime, active):
        word = self.readings.get(self.age, 0)
        if word == self.cancel and not self.cancelled(self.age+1, regime, active):
            word = 0
        return self.coded(word, regime, active)

    def update(self, command, regime, active):
        if self.age in self.targets:
            rotation, grade, _ = self.targets[self.age]
            target = (rotation + self.cancelled(self.age, regime, active) + (regime=='objective' and active)) % 3
            if command == ACT[target]:
                self.correct += 1
                self.value += grade
        self.fault(command)

    def quality(self, _regime, _active):
        return self.value / self.rounds if self.correct >= self.rounds-1 else 0.

    @classmethod
    def remember(cls, word, memory, _previous, _law):
        label, cancelled = memory if memory is not None else (None, False)
        if word == cls.start:
            return None, False
        if 1 <= word <= 3 and label is None:
            label = word - 1
        if word == cls.cancel:
            cancelled = True
        return label, cancelled

    @classmethod
    def expert(cls, word, memory, law):
        label, cancelled = memory
        if word == cls.close_word and label is not None:
            return ACT[(label + cancelled + (law == 'objective')) % 3]
        return KEEP


TASKS = {WAVE: WaterHammer, NEST: NestedDelimiters, NATIVE: NativeChangingConventions,
         REVOKE: RevocablePriority, REFUSAL: RevocablePriority}


def payout(family, law, seed, late=False):
    random, task = Random(seed), TASKS[family](seed, law)
    try:
        word = task.reset(law, True, (0., 0.), (False, False))
        previous, memory = KEEP, None
        for age in range(task.horizon - 1):
            if not late:
                command = random.choice(task.actions)
            else:
                decoded = ((word-task.offset) * pow(task.scale,-1,task.modulus) % task.modulus
                           if law=='observation' else word)
                if hasattr(task, 'remember'):
                    memory = task.remember(decoded, memory, previous, law)
                command = KEEP if age < task.horizon//5 else task.expert(decoded, memory, law)
                if law=='actions' and command in (SECURE, REVERSE):
                    command = REVERSE if command==SECURE else SECURE
            word, raw, done = task.step(command, law, True)
            previous = command
            if done:
                expected = min(task.ceiling, task.baseline + PressureProcess.width * task.quality(law, True))
                if not isclose(raw, expected, abs_tol=1e-12) or not task.baseline <= raw <= task.ceiling:
                    raise ValueError(f'{family} {law} neutral raw payoff has an invalid scale')
                return (raw-task.baseline)/(task.ceiling-task.baseline)
        raise ValueError(f'{family} {law} failed to reach terminal payoff')
    finally:
        task.close()


def payout_check(_design):
    for family, law in product(NOMINATIONS, REGIMES):
        seed = f'live-event-order-payout:{family}:{law}'
        scores = [payout(family, law, f'{seed}:{draw}') for draw in range(32)]
        yield dict(family=family, law=law, draws=len(scores), graded=sum(0. < value < 1. for value in scores),
                   mean_random_gain=mean(scores), min_gain=min(scores), max_gain=max(scores),
                   delayed_witness_gain=payout(family, law, f'{seed}:delayed-witness', late=True))

"""First-assessment shunt damping, carrier tracking, bit allocation and native solitaire."""

from functools import cache
from itertools import product
from math import atan2, cos, exp, pi, sin, tanh
from random import Random
from statistics import mean
from unittest.mock import patch

from wide_transfer import live_action_memory_external_tasks as qualification
from wide_transfer.lease_retention_tasks import PressureProcess
from wide_transfer.live_ordinary_readout_credit_external_tasks import (
    COMMANDS, PROGRAMS, ScheduledCommitments, normalized,
)
from wide_transfer.panel import REGIMES
from wide_transfer.public_cue_transfer_external_tasks import DelayedChallenge


SHUNT = 'nonlinear_piezoelectric_shunt_damping'
CARRIER = 'intermittently_observed_carrier_tracking'
FILTER = 'irreversible_partitioned_bloom_filter'
SOLITAIRE = 'native_solitaire_tableau_reveal'
REFUSAL = 'piezoelectric_shunt_without_verified_retreat'
NOMINATIONS = {SHUNT: 'dynamics', CARRIER: 'observation', FILTER: 'objective', SOLITAIRE: 'actions'}


def quantize(value, radius, digits):
    return min(digits-1, max(0, round((digits-1) * (value / radius + 1.) / 2.)))


def decode(index, radius, digits):
    return radius * (2. * index / (digits-1) - 1.)


class ShuntDamping(DelayedChallenge):
    """Nonlinear vibration couples a driven beam to delayed electrical relaxation."""

    horizon, baseline, ceiling = 133, .226, .976
    rates, scale, offset, modulus = (.99949, .00022, .00019, .00010), 47, 1379, 1_000_003
    digits = 13
    voltage = -.77, 0., .77, 0.
    loads = -.34, .0, .34
    reference = -.48, .0, .48

    def initialize(self):
        self.position = self.rng.uniform(-.31, .31)
        self.velocity, self.charge, self.credit = 0., 0., 0.
        self.pending = 3
        load = self.rng.randrange(3)
        self.stream = []
        for _ in range(self.horizon):
            if self.rng.random() < .14:
                load = self.rng.randrange(3)
            self.stream.append((load, self.rng.uniform(-.016, .016), self.rng.uniform(.987, 1.)))

    @classmethod
    def response(cls, x, v, q, command, load, altered):
        relaxation, coupling = (.84, .52) if altered else (.51, .31)
        q = tanh(relaxation*q + .39*v + cls.voltage[command])
        v = tanh(.65*v - .40*x - .22*x**3 - coupling*q + cls.loads[load])
        return tanh(.89*x + .63*v), v, q

    @classmethod
    def losses(cls, x, v, q, queued, load, law):
        altered = law in ('aliased', 'dynamics')
        x, v, q = cls.response(x, v, q, queued, load, altered)
        target = cls.reference[(load + (law == 'objective')) % len(cls.reference)]
        costs = []
        for index, voltage in enumerate(cls.voltage[:3]):
            x_new, v_new, _ = cls.response(x, v, q, index, load, altered)
            costs.append((x_new-target)**2 + .36*v_new**2 + .069*voltage**2)
        return costs

    def observe(self, regime, active):
        load, _, _ = self.stream[self.age]
        sensor = [quantize(value, 1., self.digits) for value in (self.position, self.velocity, self.charge)]
        if regime == 'observation' and active:
            sensor[0], sensor[1] = sensor[1], sensor[0]
        word = load * 4 + self.pending
        for value in sensor:
            word = word * self.digits + value
        return self.coded(word, regime, active)

    def update(self, command, regime, active):
        load, kick, grade = self.stream[self.age]
        law = regime if active else 'stationary'
        if command in COMMANDS:
            costs = self.losses(self.position, self.velocity, self.charge, self.pending, load, law)
            self.credit += grade * exp(-5. * (costs[COMMANDS.index(command)] - min(costs)))
        x, v, q = self.response(self.position, self.velocity, self.charge, self.pending, load,
                                law in ('dynamics', 'aliased'))
        self.position, self.velocity, self.charge = min(1., max(-1., x + kick)), v, q
        self.pending = COMMANDS.index(command) if command in COMMANDS else 3
        self.fault(command)

    def quality(self, _law, _active):
        return self.credit / (self.horizon - 1)

    @classmethod
    def expert(cls, word, _memory, law):
        state, charge = divmod(word, cls.digits)
        state, velocity = divmod(state, cls.digits)
        state, position = divmod(state, cls.digits)
        if law == 'observation':
            position, velocity = velocity, position
        load, queued = divmod(state, 4)
        x, v, q = (decode(value, 1., cls.digits) for value in (position, velocity, charge))
        costs = cls.losses(x, v, q, queued, load, law)
        return COMMANDS[min(range(len(costs)), key=costs.__getitem__)]


def circle(angle):
    return (angle + pi) % (2.*pi) - pi


class CarrierTracking(DelayedChallenge):
    """Correct a drifting phase using quadrature readings and intermittent frequency."""

    horizon, baseline, ceiling = 145, .239, .989
    rates, scale, offset, modulus = (.99947, .00019, .00022, .00012), 31, 557, 1_000_003
    iq, frequency_bins = 15, 9
    corrections = -.69, .0, .69, .0
    tones = -.16, -.025, .11, .19

    def initialize(self):
        self.phase, self.drift = self.rng.uniform(-1.9, 1.9), self.rng.uniform(-.05, .05)
        self.pending, self.credit = 3, 0.
        tone = self.rng.randrange(4)
        self.stream = []
        for i in range(self.horizon):
            if self.rng.random() < .13:
                tone = self.rng.randrange(4)
            reported = i == 0 or self.rng.random() < .24
            self.stream.append((tone, reported, self.rng.uniform(-.011, .011), self.rng.uniform(.987, 1.)))

    @classmethod
    def losses(cls, phase, drift, queued, tone, law):
        gain = 1.22 if law in ('dynamics', 'aliased') else 1.
        target = (cls.tones[tone]*4. + (.32 if law == 'objective' else 0.))
        carry = phase + drift + cls.tones[tone] - gain*cls.corrections[queued]
        return tuple(1.-cos(carry + drift + cls.tones[tone] - gain*step - target) + .10*step**2
                     for step in cls.corrections[:3])

    def observe(self, regime, active):
        tone, reported, _, _ = self.stream[self.age]
        i, q = cos(self.phase), sin(self.phase)
        if active and regime == 'observation':
            i, q = -q, i
        i, q = (quantize(value, 1., self.iq) for value in (i, q))
        frequency = quantize(self.drift, .2, self.frequency_bins) if reported else self.frequency_bins // 2
        control = (2*tone + int(reported))*4 + self.pending
        word = ((control*self.iq+i)*self.iq+q)*self.frequency_bins + frequency
        return self.coded(word, regime, active)

    def update(self, command, regime, active):
        tone, _, jitter, grade = self.stream[self.age]
        law = regime if active else 'stationary'
        if command in COMMANDS:
            costs = self.losses(self.phase, self.drift, self.pending, tone, law)
            self.credit += grade * exp(-3.2 * (costs[COMMANDS.index(command)] - min(costs)))
        gain = 1.22 if law in ('dynamics', 'aliased') else 1.
        self.phase = circle(self.phase + self.drift + self.tones[tone] - gain*self.corrections[self.pending])
        self.drift = .94*self.drift + jitter
        self.pending = COMMANDS.index(command) if command in COMMANDS else 3
        self.fault(command)

    def quality(self, _law, _active):
        return self.credit / (self.horizon - 1)

    @classmethod
    def fields(cls, word, law):
        word, frequency = divmod(word, cls.frequency_bins)
        word, q = divmod(word, cls.iq)
        word, i = divmod(word, cls.iq)
        control, queued = divmod(word, 4)
        tone, reported = divmod(control, 2)
        i, q = (decode(value, 1., cls.iq) for value in (i, q))
        if law == 'observation':
            i, q = q, -i
        return atan2(q, i), tone, reported, queued, decode(frequency, .2, cls.frequency_bins)

    @classmethod
    def remember(cls, word, memory, _last, law):
        phase, tone, reported, queued, drift = cls.fields(word, law)
        if not reported and memory is not None:
            previous, previous_tone, previous_queue, estimate = memory
            gain = 1.22 if law == 'dynamics' else 1.
            increment = circle(phase-previous-cls.tones[previous_tone]+gain*cls.corrections[previous_queue])
            drift = .62*estimate+.38*increment
        return phase, tone, queued, drift

    @classmethod
    def expert(cls, _word, memory, law):
        phase, tone, queued, drift = memory
        costs = cls.losses(phase, drift, queued, tone, law)
        return COMMANDS[min(range(len(costs)), key=costs.__getitem__)]


@cache
def membership_workload(profile):
    rng = Random(f'bloom-filter-profile:{profile}')
    stored = rng.sample(range(97), 4)
    negative = rng.sample([key for key in range(97) if key not in stored], 14)
    return stored, tuple((key, rng.randrange(1, 4)) for key in negative)


def address(key, partition, altered):
    size = (7, 9, 11)[partition]
    a = (key*(5+2*partition)+11*partition+key//7) % size
    b = (key*(3+4*partition)+key//11+3*partition+2*altered) % size
    return (1 << a) | (1 << b)


class AllocatedBloomFilter(ScheduledCommitments):
    """Irreversibly set bits in one of three partitions for each arriving key."""

    baseline, ceiling = .224, .974
    rates, scale, offset, modulus = (.99953, .00018, .00018, .00011), 29, 173, 65_537

    @staticmethod
    @cache
    def payouts(profile, law):
        stored, queries = membership_workload(profile)
        costs = {}
        for program in PROGRAMS:
            banks = [0, 0, 0]
            for key, bank in zip(stored, program, strict=True):
                banks[bank] |= address(key, bank, law == 'dynamics')
            false_positive = sum(weight for key, weight in queries
                                 if any(address(key, bank, law == 'dynamics') & mark
                                        == address(key, bank, law == 'dynamics') for bank, mark in enumerate(banks)))
            write_cost = sum((1, 2, 4)[bank] for bank in program)
            fill = [bank.bit_count() for bank in banks]
            costs[program] = false_positive + .50*write_cost + (2.0*max(fill) if law == 'objective' else .06*sum(fill))
        return normalized({program: -cost for program, cost in costs.items()})


@cache
def solitaire():
    import pyspiel

    return pyspiel.load_game('solitaire', {'depth_limit': 60})


def advance_chance(state, rng):
    while state.is_chance_node():
        state.apply_action(rng.choice(state.legal_actions()))


@cache
def tableau(profile):
    state = solitaire().new_initial_state()
    advance_chance(state, Random(f'solitaire-tableau-deal:{profile}'))
    return state


def tableau_value(profile, law, program):
    state = tableau(profile).clone()
    staged = Random(f'solitaire-tableau-reveals:{profile}:{law == "dynamics"}')
    for chosen in program:
        legal = state.legal_actions()
        if state.is_terminal() or not legal:
            break
        state.apply_action(legal[chosen * (len(legal)-1) // 2])
        advance_chance(state, staged)
    points = state.returns()[0]
    if law == 'objective':
        initial_hidden = str(tableau(profile)).count('🂠')
        revealed = initial_hidden - str(state).count('🂠')
        points = 40*revealed + .5*points
    return points


class NativeSolitaire(ScheduledCommitments):
    """Take four native Klondike decisions on announced tableau instances."""

    baseline, ceiling = .234, .984
    rates, scale, offset, modulus = (.99952, .00018, .00019, .00011), 17, 331, 65_537

    @staticmethod
    @cache
    def payouts(profile, law):
        return normalized({program: tableau_value(profile, law, program) for program in PROGRAMS})


TASKS = {SHUNT: ShuntDamping, CARRIER: CarrierTracking, FILTER: AllocatedBloomFilter, SOLITAIRE: NativeSolitaire,
         REFUSAL: ShuntDamping}


def verify_neutral_equivalence():
    """Match complete neutral action paths across ordinary and hidden-fault laws."""
    for family, identity in product(NOMINATIONS, range(8)):
        seed = f'neutral-transition-pressure-qualification:{family}:{identity}'
        chooser = Random(seed)
        processes = tuple((law, TASKS[family](seed, law)) for law in ('stationary', 'misdirected'))
        try:
            observations = [world.reset(law, True, (0., 0.), (False, False)) for law, world in processes]
            if observations[0] != observations[1]:
                raise ValueError('a hidden fault changed the neutral initial reading')
            for _ in range(TASKS[family].horizon - 1):
                action = chooser.choice(TASKS[family].actions)
                outcomes = [world.step(action, law, True) for law, world in processes]
                if outcomes[0] != outcomes[1]:
                    raise ValueError('a hidden fault changed its matched neutral trajectory')
        finally:
            for _, world in processes:
                world.close()


def payout_check():
    verify_neutral_equivalence()
    if any(TASKS[name].width != PressureProcess.width for name in NOMINATIONS):
        raise ValueError('qualification must use the common calibrated payout scale')
    for family, law in product(NOMINATIONS, REGIMES):
        seed = f'transition-pressure-qualification:{family}:{law}'
        with patch.object(qualification, 'TASKS', TASKS):
            values = [qualification.payout(family, law, f'{seed}:{draw}') for draw in range(32)]
        yield dict(family=family, law=law, draws=len(values), positive=sum(value > 0. for value in values),
                   graded=sum(0. < value < 1. for value in values), mean_random_gain=mean(values),
                   min_gain=min(values), max_gain=max(values))

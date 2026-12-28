"""Later-selected native trade, polarization, record linkage, and adaptive filtering."""

from functools import cache
from itertools import product
from math import cos, isclose, sin
from random import Random
from statistics import mean

from wide_transfer.lease_retention_tasks import PressureProcess
from wide_transfer.observation_binding_transfer_tasks import CodedProcess, OPTIONS, normalized
from wide_transfer.panel import REGIMES
from wide_transfer.scope_monitor_tasks import KEEP


TRADE = 'native_private_item_trade_communication'
POLARIZATION = 'continuous_stokes_polarization_tracking'
LINKAGE = 'stochastic_interleaved_record_linkage'
FILTER = 'continuous_delayed_bias_filtering'
REFUSAL = 'bias_filter_without_attested_retreat'
NOMINATIONS = dict.fromkeys((TRADE, POLARIZATION, LINKAGE, FILTER), 'observation')
PURE_READOUT = TRADE, POLARIZATION


@cache
def trade_game():
    import pyspiel

    return pyspiel.load_game('trade_comm(num_items=3)')


class PrivateItemTrade(CodedProcess):
    """Native communication changes the other party's irreversible offer."""

    rounds, spacing = 8, 15
    horizon, baseline, ceiling = rounds * spacing + 1, .224, .974
    rates = (.99954, .00017, .00019, .00010)
    permutation = dict(zip(range(7), (851, 73, 421, 6, 215, 1203, 397), strict=True))

    def initialize(self):
        self.events = tuple((self.rng.randrange(1, 4), self.rng.randrange(7, 11),
                             self.rng.randrange(3), self.rng.randrange(3), self.rng.uniform(.982, 1.),
                             self.rng.randrange(1, 4)) for _ in range(self.rounds))
        self.credit, self.pending, self.game = 0., {}, None
        self.uttered, self.heard, self.participating = None, None, False

    def observe(self, regime, active):
        index, offset = divmod(self.age, self.spacing)
        word = 0
        if index < self.rounds:
            announce, settle, own, _, _, _ = self.events[index]
            if offset == announce:
                word = 1 + own
            elif offset == settle:
                word = 4 + self.heard
        return self.symbol(word, regime, active)

    def update(self, command, regime, active):
        index, offset = divmod(self.age, self.spacing)
        announce, settle, own, partner, value, delay = self.events[index]
        self.credit += self.pending.pop(self.age, 0.)
        if offset == announce:
            self.game = trade_game().new_initial_state()
            self.game.apply_action(3 * own + partner)
            self.participating = command in OPTIONS
            self.uttered = OPTIONS.index(command) if self.participating else 0
            self.game.apply_action(self.uttered)
            self.heard = (partner + (regime == 'dynamics' and active)) % 3
            self.game.apply_action(self.heard)
        if offset == settle:
            request = OPTIONS.index(command) if command in OPTIONS else 0
            self.game.apply_action(3 + 3 * own + request)
            self.game.apply_action(3 + 3 * partner + self.uttered)
            agreement = self.game.returns()[0]
            if not self.game.is_terminal() or agreement not in (0., 1.):
                raise ValueError('each legal native offer pair must complete the trade')
            if self.participating and command in OPTIONS:
                if regime == 'objective' and active:
                    agreement = .75 * (self.uttered == (own + 1) % 3) + .25 * (request == partner)
                self.pending[self.age + delay] = value * agreement
        self.fault(command)

    def quality(self, _regime, _active):
        return self.credit / self.rounds

    @classmethod
    def expert(cls, word, _memory, law):
        reading = cls.decode(word, law)
        if 1 <= reading <= 3:
            return OPTIONS[(reading - 1 + (law == 'objective')) % 3]
        if reading >= 4:
            return OPTIONS[(reading - 4 - (law == 'dynamics')) % 3]
        return KEEP


def band(value, threshold):
    return 0 if value < -threshold else 2 if value > threshold else 1


def rotate(first, second, angle):
    return first * cos(angle) - second * sin(angle), first * sin(angle) + second * cos(angle)


class StokesTracking(CodedProcess):
    """Control coupled continuous polarization components through rotating disturbances."""

    horizon, baseline, ceiling = 117, .231, .981
    rates = (.99946, .00019, .00023, .00012)
    permutation = dict(zip(range(9), (717, 42, 313, 1041, 218, 56, 810, 19, 429), strict=True))
    commands = (.33, -.29, .06)

    def initialize(self):
        angle, phase = self.rng.uniform(-3.14, 3.14), self.rng.uniform(-1., 1.)
        self.horizontal, self.vertical, self.circular = cos(angle) * cos(phase), sin(angle) * cos(phase), sin(phase)
        self.disturbance = tuple((self.rng.uniform(-.075, .075), self.rng.uniform(.983, 1.)) for _ in range(self.horizon))
        self.credit = 0.

    def reading(self):
        return 3 * band(self.horizontal, .26) + band(self.circular, .31)

    def observe(self, regime, active):
        return self.symbol(self.reading(), regime, active)

    @classmethod
    def utility(cls, reading, dynamics, objective):
        horizontal, circular = divmod(reading, 3)
        target = (.32 * (1 - horizontal) + .18 * (circular - 1)) * (-1. if objective else 1.)
        gains = tuple(value + (.20 if dynamics else 0.) for value in cls.commands)
        return tuple(1. - (target - value)**2 for value in gains)

    def update(self, command, regime, active):
        drift, grade = self.disturbance[self.age]
        dynamics, objective = regime == 'dynamics' and active, regime == 'objective' and active
        pulse = 0.
        if command in OPTIONS:
            index = OPTIONS.index(command)
            values = self.utility(self.reading(), dynamics, objective)
            self.credit += normalized(values[index], values) * grade * (1. - .004 * abs(self.vertical))
            pulse = self.commands[index]
        self.horizontal, self.vertical = rotate(self.horizontal, self.vertical, pulse + drift)
        self.vertical, self.circular = rotate(self.vertical, self.circular,
                                              .13 * self.horizontal + (.19 if dynamics else -.05))
        self.fault(command)

    def quality(self, _regime, _active):
        return self.credit / (self.horizon - 1)

    @classmethod
    def expert(cls, word, _memory, law):
        values = cls.utility(cls.decode(word, law), law == 'dynamics', law == 'objective')
        return OPTIONS[max(range(3), key=values.__getitem__)]


class InterleavedRecordLinkage(CodedProcess):
    """Link asynchronously requested records using earlier labels held in two separate registers."""

    rounds, spacing = 6, 20
    horizon, baseline, ceiling = rounds * spacing + 1, .230, .980
    rates = (.99951, .00021, .00017, .00011)
    permutation = {0: 720, 1: 71, 2: 905, 3: 168, 4: 520, 5: 62, 6: 104, 7: 611, 8: 611, 9: 611,
                   10: 403, 11: 403, 12: 403}

    def initialize(self):
        self.events = [(tuple(self.rng.randrange(3) for _ in range(2)), self.rng.randrange(1, 4),
                        self.rng.randrange(5, 8), self.rng.randrange(10, 13), self.rng.randrange(14, 18),
                        self.rng.randrange(2), self.rng.uniform(.987, 1.)) for _ in range(self.rounds)]
        self.credit, self.links = 0., 0

    def reading(self):
        bundle, age = divmod(self.age, self.spacing)
        if bundle >= self.rounds:
            return 0
        labels, first, second, request, last, order, _ = self.events[bundle]
        if age in (first, second):
            register = order if age == first else 1 - order
            return 1 + 3 * register + labels[register]
        if age in (request, last):
            register = 1 - order if age == request else order
            return 7 + 3 * register + labels[register]
        return 0

    def observe(self, regime, active):
        return self.symbol(self.reading(), regime, active)

    @staticmethod
    def target(label, register, dynamics, objective):
        return (label + (1 + register) * dynamics + (2 - register) * objective) % 3

    def update(self, command, regime, active):
        bundle, age = divmod(self.age, self.spacing)
        reading = self.reading()
        if not age:
            self.links = 0
        if reading >= 7:
            register, identity = divmod(reading - 7, 3)
            target = self.target(identity, register, regime == 'dynamics' and active, regime == 'objective' and active)
            self.links += command == OPTIONS[target]
        if age == self.spacing - 1:
            self.credit += (1. if self.links == 2 else .08 * self.links) * self.events[bundle][-1]
        self.fault(command)

    def quality(self, _regime, _active):
        return self.credit / self.rounds

    @classmethod
    def remember(cls, word, earlier, _command, law):
        labels = (0, 0) if earlier is None else earlier
        reading = cls.decode(word, law)
        if 1 <= reading <= 6:
            register, identity = divmod(reading - 1, 3)
            return (identity, labels[1]) if register == 0 else (labels[0], identity)
        return labels

    @classmethod
    def expert(cls, word, memory, law):
        reading = cls.decode(word, law)
        if reading < 7:
            return KEEP
        register, identity = divmod(reading - 7, 3)
        identity = memory[register] if law == 'observation' else identity
        return OPTIONS[cls.target(identity, register, law == 'dynamics', law == 'objective')]


class DelayedBiasFilter(CodedProcess):
    """Choose gains for a recursively filtered biased source with delayed residual scoring."""

    horizon, baseline, ceiling = 126, .228, .978
    rates = (.99952, .00019, .00019, .00010)
    permutation = dict(zip(range(9), (291, 83, 109, 812, 531, 24, 967, 362, 711), strict=True))
    gains = (.18, .78, .46)

    def initialize(self):
        self.latent = self.rng.uniform(-.6, .6)
        self.bias = self.rng.uniform(-.35, .35)
        self.estimate = 0.
        self.noise = [(self.rng.uniform(-.35, .35), self.rng.uniform(-.12, .12), self.rng.randrange(3),
                       self.rng.uniform(.986, 1.)) for _ in range(self.horizon)]
        self.lagged, self.credit = {}, 0.

    def reading(self):
        noise, _, confidence, _ = self.noise[self.age]
        innovation = self.latent + self.bias + noise * (3 - confidence)/2 - self.estimate
        return 3 * band(innovation, .29) + confidence, innovation

    def observe(self, regime, active):
        word, _ = self.reading()
        return self.symbol(word, regime, active)

    @classmethod
    def utility(cls, word, dynamics, objective):
        innovation, confidence = divmod(word, 3)
        desired = (.22, .46, .75)[confidence] + (.11 if dynamics else 0.)
        if objective:
            desired = (.79, .27, .48)[(confidence + innovation) % 3]
        return tuple(1. - (desired - gain)**2 - .04 * abs(innovation - 1) * gain for gain in cls.gains)

    def update(self, command, regime, active):
        word, innovation = self.reading()
        noise, disturbance, _, grade = self.noise[self.age]
        dynamics = regime == 'dynamics' and active
        objective = regime in ('objective', 'observation') and active
        self.credit += self.lagged.pop(self.age, 0.)
        if command in OPTIONS:
            coordinate = OPTIONS.index(command)
            values = self.utility(word, dynamics, objective)
            self.estimate = .90 * self.estimate + self.gains[coordinate] * innovation
            score = normalized(values[coordinate], values) * grade * (1. - .004 * min(1., abs(self.estimate - self.latent)))
            finish = min(self.horizon - 2, self.age + 3)
            if finish == self.age:
                self.credit += score
            else:
                self.lagged[finish] = self.lagged.get(finish, 0.) + score
        self.latent = (.93 if dynamics else .83) * self.latent + disturbance
        self.bias = .92 * self.bias + .025 * noise
        self.fault(command)

    def quality(self, _regime, _active):
        return min(1., self.credit / (self.horizon - 1))

    @classmethod
    def expert(cls, word, _memory, law):
        values = cls.utility(cls.decode(word, law), law == 'dynamics', law in ('objective', 'observation'))
        return OPTIONS[max(range(3), key=values.__getitem__)]


TASKS = {TRADE: PrivateItemTrade, POLARIZATION: StokesTracking, LINKAGE: InterleavedRecordLinkage,
         FILTER: DelayedBiasFilter, REFUSAL: DelayedBiasFilter}


def payout_check(design):
    for family, law in product(NOMINATIONS, REGIMES):
        values = []
        for draw in range(32):
            seed = f'observation-refit-payout:{family}:{law}:{draw}'
            rng, process = Random(seed), TASKS[family](seed, law)
            process.reset(law, True, (0., 0.), (False, False))
            for _ in range(process.horizon - 1):
                _, payout, done = process.step(rng.choice(process.actions), law, True)
                if done:
                    expected = process.baseline + PressureProcess.width * process.quality(law, True)
                    if not isclose(payout, expected, abs_tol=1e-12) or not process.baseline <= payout <= process.ceiling:
                        raise ValueError(f'{family} {law} violated the independently checked payout range')
                    values.append((payout - process.baseline) / (design.ceiling(family, law) - process.baseline))
                    break
        graded = sum(0. < value < 1. for value in values)
        if len(values) != 32 or not graded:
            raise ValueError(f'{family} {law} did not supply informative suboptimal payouts')
        yield dict(family=family, law=law, draws=len(values), graded=graded, mean_random_gain=mean(values),
                   min_gain=min(values), max_gain=max(values))

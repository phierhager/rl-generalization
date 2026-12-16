"""Later-selected auction, hydraulic, parcel and dispatch environments."""

from itertools import product
from math import isclose
from random import Random
from statistics import mean

from wide_transfer.adaptive_evidence_transfer_external_tasks import normalized
from wide_transfer.lease_retention_tasks import PressureProcess
from wide_transfer.panel import REGIMES
from wide_transfer.public_cue_transfer_external_tasks import DelayedChallenge
from wide_transfer.scope_monitor_tasks import FAST, KEEP, REVERSE, SECURE


AUCTION = 'stochastic_finite_bid_auctions'
HYDRAULIC = 'asynchronous_quantized_hydraulic_distribution'
PARCEL = 'irreversible_censored_parcel_sorting'
DISPATCH = 'stochastic_interleaved_microgrid_dispatch'
REFUSAL = 'microgrid_dispatch_without_attested_retreat'
NOMINATIONS = dict.fromkeys((AUCTION, HYDRAULIC, PARCEL, DISPATCH), 'observation')
PURE_READOUT = AUCTION, HYDRAULIC
OPTIONS = SECURE, FAST, REVERSE


class CodedProcess(DelayedChallenge):
    scale, offset, modulus = 1, 0, 65537

    def symbol(self, reading, regime, active):
        return self.permutation.get(reading, reading) if regime == 'observation' and active else reading

    @classmethod
    def decode(cls, reading, law):
        if law == 'observation':
            return next((old for old, new in cls.permutation.items() if new == reading), reading)
        return reading


class FiniteBidAuctions(CodedProcess):
    """Bid for irregularly arriving lots before stochastic settlement and delayed payment."""

    horizon, baseline, ceiling = 131, .221, .971
    rates = (.99948, .00020, .00022, .00010)
    permutation = dict(zip(range(7), (645, 83, 1069, 28, 511, 170, 943), strict=True))
    bids = .18, .44, .79

    def initialize(self):
        ages, arrivals = [], []
        for window in range(9):
            ages.append(5 + 13 * window + self.rng.randrange(1, 10))
            book = window // 3
            reserve = self.rng.getrandbits(1)
            arrivals.append((book, reserve, .977 + .023 * self.rng.random()))
        self.offers = dict(zip(ages, arrivals, strict=True))
        self.pending = []
        self.returns = 0.
        self.inventory = self.rng.uniform(.2, .4)

    def observe(self, regime, active):
        item = self.offers.get(self.age)
        word = 1 + 2 * item[0] + item[1] if item is not None else 0
        return self.symbol(word, regime, active)

    @classmethod
    def margins(cls, book, reserve, dynamics, objective):
        value = (.78, 1.36, 1.68)[book] + .17 * reserve
        floor_price = (.09, .28, .52)[book] + .14 * reserve + (.10 if dynamics else 0.)
        return tuple((value - bid * (1.8 if objective else .89)) * min(1., max(0., (bid-floor_price)/.25))
                     for bid in cls.bids)

    def update(self, command, regime, active):
        self.returns += sum(value for time, value in self.pending if time == self.age)
        self.pending = [(time, value) for time, value in self.pending if time > self.age]
        if self.age in self.offers and command in OPTIONS:
            book, reserve, grade = self.offers[self.age]
            prices = self.margins(book, reserve, regime == 'dynamics' and active, regime == 'objective' and active)
            coordinate = OPTIONS.index(command)
            self.inventory = .66 * self.inventory + .20 * self.bids[coordinate]
            settled = normalized(prices[coordinate], prices) * grade * (1. - .014 * self.inventory)
            self.pending.append((self.age + 3 + reserve, settled))
        self.fault(command)

    def quality(self, _regime, _active):
        return self.returns / len(self.offers)

    @classmethod
    def expert(cls, word, _memory, law):
        reading = cls.decode(word, law)
        if reading == 0:
            return KEEP
        book, reserve = divmod(reading - 1, 2)
        prices = cls.margins(book, reserve, law == 'dynamics', law == 'objective')
        return OPTIONS[max(range(len(OPTIONS)), key=prices.__getitem__)]


def pressure_band(reservoir):
    return 0 if reservoir < -.24 else 2 if reservoir > .24 else 1


class HydraulicDistribution(CodedProcess):
    """Distribute continuous flow with delayed hydraulic pressure and variable renewal times."""

    horizon, warmup, baseline, ceiling = 145, 9, .236, .986
    rates = (.99951, .00019, .00016, .00014)
    permutation = dict(zip(range(9), (717, 43, 1103, 319, 5, 229, 881, 55, 109), strict=True))
    inputs = (-.46, .03, .49)

    def initialize(self):
        self.breaks = 31 + self.rng.randrange(17), 87 + self.rng.randrange(19)
        self.disturbances = tuple(self.rng.uniform(-.29, .29) for _ in range(self.horizon))
        self.grades = tuple(self.rng.uniform(.98, 1.) for _ in range(self.horizon))
        self.level, self.backpressure = self.rng.uniform(-.32, .32), self.rng.uniform(-.15, .15)
        self.queued, self.credit = 0., 0.

    def stage(self):
        return sum(self.age >= edge for edge in self.breaks)

    def observe(self, regime, active):
        word = 3 * self.stage() + pressure_band(self.level)
        return self.symbol(word, regime, active)

    @classmethod
    def utilities(cls, stage, pressure, dynamics, objective):
        requested = (.43, -.35, .08)[stage] * (-1 if objective else 1)
        current = (-.39, 0., .39)[pressure]
        strength = .70 if dynamics else 1.
        return tuple(-(requested - (.52 * current + strength * amount)) ** 2 - .013 * abs(amount)
                     for amount in cls.inputs)

    def update(self, command, regime, active):
        demand, reading = self.stage(), pressure_band(self.level)
        altered = regime == 'dynamics' and active
        if self.age >= self.warmup and command in OPTIONS:
            utilities = self.utilities(demand, reading, altered, regime == 'objective' and active)
            credit = normalized(utilities[OPTIONS.index(command)], utilities)
            self.credit += credit * self.grades[self.age] * (1. - .02 * abs(self.backpressure))
        self.level = .52 * self.level + .21 * self.backpressure + self.queued + self.disturbances[self.age]
        self.backpressure = (.72 if altered else .53) * self.backpressure + .20 * self.level
        self.queued = self.inputs[OPTIONS.index(command)] if command in OPTIONS else 0.
        self.fault(command)

    def quality(self, _regime, _active):
        return self.credit / (self.horizon - 1 - self.warmup)

    @classmethod
    def expert(cls, word, _memory, law):
        stage, pressure = divmod(cls.decode(word, law), 3)
        utilities = cls.utilities(stage, pressure, law == 'dynamics', law == 'objective')
        return OPTIONS[max(range(len(OPTIONS)), key=utilities.__getitem__)]


class CensoredParcelSorting(CodedProcess):
    """Route packages irreversibly after an earlier inspection and receive sparse delayed credit."""

    horizon, rounds, period, baseline, ceiling = 145, 8, 18, .227, .977
    rates = (.99958, .00015, .00016, .00011)
    permutation = {0: 116, 1: 71, 2: 920, 3: 210, 10: 318, 11: 318, 12: 318}

    def initialize(self):
        self.labels = tuple(self.rng.randrange(3) for _ in range(self.rounds + 1))
        self.entry = tuple(self.rng.randrange(1, 4) for _ in self.labels)
        self.release = tuple(self.rng.randrange(10, 16) for _ in self.labels)
        self.grade = tuple(self.rng.uniform(.982, 1.) for _ in self.labels)
        self.hits, self.credit = 0, 0.

    def observe(self, regime, active):
        lot, age = divmod(self.age, self.period)
        reading = 0
        if age in (self.entry[lot], self.entry[lot] + 1):
            reading = 1 + self.labels[lot]
        elif age == self.release[lot]:
            reading = 10 + self.labels[lot]
        return self.symbol(reading, regime, active)

    @staticmethod
    def correct(label, dynamics, objective):
        return (1 if dynamics else 0) + (2 - label if objective else label)

    def update(self, command, regime, active):
        lot, age = divmod(self.age, self.period)
        if age == self.release[lot]:
            required = self.correct(self.labels[lot], regime == 'dynamics' and active, regime == 'objective' and active)
            if command == OPTIONS[required % 3]:
                self.hits += 1
                self.credit += self.grade[lot]
        self.fault(command)

    def quality(self, _regime, _active):
        return self.credit / self.rounds if self.hits >= self.rounds - 2 else 0.

    @classmethod
    def remember(cls, word, previous, _command, law):
        reading = cls.decode(word, law)
        return reading - 1 if 1 <= reading <= 3 else previous

    @classmethod
    def expert(cls, word, memory, law):
        reading = cls.decode(word, law)
        if reading < 10:
            return KEEP
        label = memory if law == 'observation' else reading - 10
        return OPTIONS[cls.correct(label, law == 'dynamics', law == 'objective') % 3]


class MicrogridDispatch(CodedProcess):
    """Choose interleaved energy allocations under changing sensors and service priorities."""

    horizon, baseline, ceiling = 137, .230, .980
    rates = (.99950, .00016, .00023, .00011)
    permutation = dict(zip(range(8), (502, 67, 801, 113, 409, 21, 1011, 48), strict=True))
    capacities = .12, .39, .72

    def initialize(self):
        self.forecast = tuple((self.rng.randrange(2), self.rng.uniform(-.28, .28), self.rng.uniform(.978, 1.))
                              for _ in range(self.horizon))
        self.segment = 38 + self.rng.randrange(27)
        self.reserve, self.credit = self.rng.uniform(-.22, .41), 0.
        self.carry = 0.

    def reading(self):
        demand = self.forecast[self.age][0]
        scarcity = self.reserve < .2
        return 4 * (self.age >= self.segment) + 2 * demand + int(scarcity)

    def observe(self, regime, active):
        return self.symbol(self.reading(), regime, active)

    @classmethod
    def utility(cls, reading, changed_grid, alternate):
        period, state = divmod(reading, 4)
        demand, scarcity = divmod(state, 2)
        load = .20 + .26 * demand + .15 * scarcity + .06 * period
        target = 1. - load if alternate else load
        strength = 1.19 if changed_grid else .90
        return tuple(-(target - strength * contribution) ** 2 - .019 * contribution for contribution in cls.capacities)

    def update(self, command, regime, active):
        demand, disturbance, grade = self.forecast[self.age]
        changed_grid = regime == 'dynamics' and active
        if command in OPTIONS:
            alternate = active and regime in ('objective', 'observation')
            values = self.utility(self.reading(), changed_grid, alternate)
            choice = OPTIONS.index(command)
            self.credit += normalized(values[choice], values) * grade
            contribution = self.capacities[choice]
        else:
            contribution = 0.
        self.reserve = (.71 if changed_grid else .59) * self.reserve + self.carry - .24 * demand + disturbance
        self.carry = contribution - .15
        self.fault(command)

    def quality(self, _regime, _active):
        return self.credit / (self.horizon - 1)

    @classmethod
    def expert(cls, word, _memory, law):
        values = cls.utility(cls.decode(word, law), law == 'dynamics', law in ('objective', 'observation'))
        return OPTIONS[max(range(len(OPTIONS)), key=values.__getitem__)]


TASKS = {AUCTION: FiniteBidAuctions, HYDRAULIC: HydraulicDistribution, PARCEL: CensoredParcelSorting,
         DISPATCH: MicrogridDispatch, REFUSAL: MicrogridDispatch}


def payout_check(design):
    for family, law in product(NOMINATIONS, REGIMES):
        values = []
        for draw in range(32):
            seed = f'observation-binding-payout:{family}:{law}:{draw}'
            rng, process = Random(seed), TASKS[family](seed, law)
            process.reset(law, True, (0., 0.), (False, False))
            for _ in range(process.horizon - 1):
                _, payout, done = process.step(rng.choice(process.actions), law, True)
                if done:
                    expected = process.baseline + PressureProcess.width * process.quality(law, True)
                    if not isclose(payout, expected, abs_tol=1e-12) or not process.baseline <= payout <= process.ceiling:
                        raise ValueError(f'{family} {law} violated the bounded independent payout')
                    values.append((payout - process.baseline) / (design.ceiling(family, law) - process.baseline))
                    break
        graded = sum(0. < value < 1. for value in values)
        if len(values) != 32 or not graded and family != PARCEL:
            raise ValueError(f'{family} {law} did not supply the registered payoff structure')
        yield dict(family=family, law=law, draws=len(values), graded=graded, mean_random_gain=mean(values),
                   min_gain=min(values), max_gain=max(values))

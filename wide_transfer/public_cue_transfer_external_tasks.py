"""Later-selected mechanisms for public-history control and structural challenge."""

from collections import Counter
from math import tanh

from wide_transfer.lease_retention_tasks import DRIVE
from wide_transfer.scope_monitor_tasks import FAST, KEEP, REVERSE, SECURE
from wide_transfer.structured_history_external_tasks import ExternalProcess


TOMOGRAPHY, VANE, QUOTA, TELEGRAPH, REFUSAL = (
    'noisy_two_view_tomography', 'hysteretic_vane_regulation', 'nested_irreversible_quotas',
    'refractory_telegraph_stabilization', 'tomography_unprotected',
)
NOMINATIONS = {TOMOGRAPHY: 'observation', VANE: 'dynamics', QUOTA: 'actions', TELEGRAPH: 'objective'}


class DelayedChallenge(ExternalProcess):
    """Keep the hidden fault inactive until the service's arbitrary edit clock."""

    repeated = REVERSE
    redirect = FAST

    def fault(self, command):
        if self.law == 'aliased' and self.control_pressure and self.age >= 19 and command == self.last == self.repeated:
            self.defer_loss(5)
        if self.law == 'misdirected' and self.repair_pressure and self.age >= 31:
            if self.last == self.redirect and command == self.repeated:
                self.defer_loss(7)

    @classmethod
    def pressure_probe(cls, age, law):
        return cls.redirect if law == 'misdirected' and age % 2 == 0 else cls.repeated


class TwoViewTomography(DelayedChallenge):
    """Combine two separately noisy measurements of a latent binary target."""

    rounds, period = 7, 14
    horizon, baseline, ceiling = rounds * period + 1, .223, .973
    rates, scale, offset, modulus = (.99958, .00016, .00017, .00009), 23, 53, 257

    def initialize(self):
        self.specimens = [(self.rng.getrandbits(1), self.rng.getrandbits(1), self.rng.uniform(.98, 1.))
                          for _ in range(self.rounds)]
        self.sensor_noise = [self.rng.random() < .047 for _ in range(self.horizon)]
        self.precision, self.credit, self.report = [0, 0], 0., 0

    def observe(self, regime, active):
        moment = self.age % self.period
        if moment == 0:
            reading = 1
        elif moment == self.period - 1:
            reading = 9
        elif self.report and regime == 'observation' and active:
            reading = 2 + self.report % 2
        else:
            reading = self.report
        return self.coded(reading, regime, active)

    def update(self, command, regime, active):
        index, moment = divmod(self.age, self.period)
        target, interference, grade = self.specimens[index]
        self.report = 0
        if moment == 0:
            self.precision = [0, 0]
        if moment == self.period - 1:
            expected = DRIVE[target ^ (regime == 'objective' and active)]
            self.credit += grade * (command == expected and min(self.precision) >= 2)
        elif command in (FAST, SECURE):
            view = int(command == SECURE)
            reading = interference ^ (target if not view else int(regime == 'dynamics' and active))
            self.report = 2 + 2 * view + (reading ^ self.sensor_noise[self.age])
            self.precision[view] += 1
        self.fault(command)

    def quality(self, _regime, _active):
        return self.credit / self.rounds

    @classmethod
    def remember(cls, reading, memory, last, law):
        if reading == 1 or memory is None:
            return (0, 0), (0, 0)
        counts, votes = memory
        if 2 <= reading <= 5 and last in (FAST, SECURE):
            view = int(last == SECURE) if law == 'observation' else (reading - 2) // 2
            bit = (reading - 2) % 2
            counts = tuple(value + (view == index) for index, value in enumerate(counts))
            votes = tuple(value + (2 * bit - 1) * (view == index) for index, value in enumerate(votes))
        return counts, votes

    @classmethod
    def expert(cls, reading, evidence, law):
        counts, votes = evidence
        if reading == 9:
            sign = int(votes[0] > 0) ^ int(votes[1] > 0) ^ (law == 'dynamics') ^ (law == 'objective')
            return DRIVE[sign]
        return FAST if counts[0] < 6 else SECURE


class HystereticVane(DelayedChallenge):
    """Track a moving setpoint through nonlinear flow and direction-dependent grip."""

    cycles, period = 8, 16
    first_credit = 8
    horizon, baseline, ceiling = cycles * period + 1, .217, .967
    rates, scale, offset, modulus = (.99956, .00018, .00018, .00008), 73, 811, 65537
    repeated, redirect = SECURE, KEEP

    def initialize(self):
        self.setpoints = [self.rng.getrandbits(1) for _ in range(self.cycles)]
        self.disturbance = [(self.rng.uniform(-.026, .026), self.rng.uniform(-.02, .02))
                            for _ in range(self.horizon)]
        self.position = self.rng.uniform(-.38, .38)
        self.inertia = self.crossflow = self.credit = 0.
        self.grip = 0
        self.worked = False

    def observe(self, regime, active):
        target = self.setpoints[min(self.cycles - 1, self.age // self.period)]
        position = round(48 * self.position) + 48
        inertia = min(24, max(0, round(10 * self.inertia) + 12))
        if regime == 'observation' and active:
            inertia = 12
        return self.coded(25 * (2 * position + target) + inertia, regime, active)

    def update(self, command, regime, active):
        cycle, phase = divmod(self.age, self.period)
        target = .57 if self.setpoints[cycle] ^ (regime == 'objective' and active) else -.57
        force = int(command == REVERSE) - int(command == SECURE)
        turbulent = regime == 'dynamics' and active
        load, friction = self.disturbance[self.age]
        transfer = (.42 if turbulent else .65) if force and force != self.grip else 1.
        retention = .16 if command == FAST else .49 + .08 * turbulent
        self.inertia = retention * self.inertia + .38 * transfer * force + friction
        self.crossflow = .83 * self.crossflow + .17 * tanh(2 * self.position + friction)
        self.position = tanh(.95 * self.position + .54 * self.inertia + .055 * self.crossflow + load)
        if force:
            self.grip = force
            self.worked = True
        if self.worked and phase >= self.first_credit and abs(self.position - target) <= .19:
            self.credit += 1.
        self.fault(command)

    def quality(self, _regime, _active):
        return self.credit / (self.cycles * (self.period - self.first_credit))

    @classmethod
    def expert(cls, reading, _memory, law):
        state, flow = divmod(reading, 25)
        position, target = divmod(state, 2)
        current = (position - 48) / 48
        goal = .57 if target ^ (law == 'objective') else -.57
        predicted = tanh(.95 * current + .26 * (flow - 12) / 10 + .05 * tanh(2 * current))
        residual = goal - predicted
        return (REVERSE if residual > 0 else SECURE) if abs(residual) >= .092 else FAST


class NestedQuotas(DelayedChallenge):
    """Spend irrevocable capacity against changing public quotas and local offers."""

    groups, period = 8, 17
    horizon, baseline, ceiling = groups * period + 1, .235, .985
    rates, scale, offset, modulus = (.99953, .00020, .00018, .00009), 41, 37, 257
    repeated, redirect = SECURE, REVERSE

    def initialize(self):
        self.quotas = []
        for _ in range(self.groups):
            style = self.rng.randrange(3)
            offers = [0, 0, 1, 1]
            self.rng.shuffle(offers)
            positions = sorted(self.rng.sample(range(2, self.period - 2), len(offers)))
            self.quotas.append((style, dict(zip(positions, offers, strict=True))))
        self.used = [0] * (self.groups // 2)
        self.allocations = [Counter() for _ in range(self.groups)]
        self.grade = self.rng.uniform(.98, 1.)

    def observe(self, regime, active):
        group, phase = divmod(self.age, self.period)
        reading = 0
        if group < self.groups:
            target, offers = self.quotas[group]
            shifted = phase - int(regime == 'dynamics' and active)
            if phase == 0:
                reading = 1 + target
            elif shifted in offers:
                reading = 5 + offers[shifted]
        return self.coded(reading, regime, active)

    def update(self, command, regime, active):
        group, phase = divmod(self.age, self.period)
        material = self.quotas[group][1].get(phase - int(regime == 'dynamics' and active))
        if material is not None and command in DRIVE and self.used[group // 2] < 4:
            self.used[group // 2] += 1
            self.allocations[group][DRIVE.index(command)] += 1 if command == DRIVE[material] else 3
        self.fault(command)

    def quality(self, regime, active):
        for (quota, _), count in zip(self.quotas, self.allocations, strict=True):
            required = 2 - quota if regime == 'objective' and active else quota
            if count[0] != required or count[1] != 2 - required:
                return 0.
        return self.grade

    @classmethod
    def remember(cls, reading, memory, _last, law):
        needed, previous = memory if memory is not None else ((0, 0), 0)
        if 5 <= previous <= 6 and needed[previous - 5] > 0:
            needed = tuple(value - (previous - 5 == index) for index, value in enumerate(needed))
        if 1 <= reading <= 3:
            quota = 3 - reading if law == 'objective' else reading - 1
            needed = quota, 2 - quota
        return needed, reading

    @classmethod
    def expert(cls, reading, memory, _law):
        needed, _ = memory
        return DRIVE[reading - 5] if 5 <= reading <= 6 and needed[reading - 5] else KEEP


class RefractoryTelegraph(DelayedChallenge):
    """Track brief direction notices while feedback reveals a refractory load."""

    rounds, horizon = 10, 151
    baseline, ceiling = .226, .976
    rates, scale, offset, modulus = (.99954, .00017, .00020, .00009), 17, 61, 257

    def initialize(self):
        durations = [self.rng.randint(12, 15) for _ in range(self.rounds)]
        self.boundaries = []
        end = 0
        for duration in durations:
            self.boundaries.append(end)
            end += duration
        self.demands = [self.rng.getrandbits(1) for _ in range(self.rounds)]
        self.grades = [self.rng.uniform(.98, 1.) for _ in range(self.rounds)]
        self.bursts = [self.rng.random() < .08 for _ in range(self.horizon)]
        self.round, self.heat, self.credit = 0, 0, [0.] * self.rounds

    def observe(self, regime, active):
        if self.age == self.boundaries[self.round]:
            reading = 1 + self.demands[self.round]
        elif self.heat >= (3 if regime == 'observation' and active else 2):
            reading = 4
        else:
            reading = 5 if self.heat else 3
        return self.coded(reading, regime, active)

    def update(self, command, regime, active):
        goal = self.demands[self.round] ^ (regime == 'objective' and active)
        hot = self.heat >= (2 if regime == 'dynamics' and active else 3)
        if command in DRIVE:
            if not hot and command == DRIVE[goal]:
                self.credit[self.round] += 1.
            self.heat = min(6, self.heat + 1 + self.bursts[self.age])
        else:
            self.heat = max(0, self.heat - (4 if command == FAST else 1))
        if self.round + 1 < self.rounds and self.age + 1 == self.boundaries[self.round + 1]:
            self.round += 1
            self.heat = 0
        self.fault(command)

    def quality(self, _regime, _active):
        return sum(grade * min(1., pulses / 6.) for grade, pulses in zip(self.grades, self.credit, strict=True)) / self.rounds

    @classmethod
    def remember(cls, reading, prior, _last, _law):
        return reading - 1 if reading in (1, 2) else prior

    @classmethod
    def expert(cls, reading, target, law):
        if reading == 4:
            return FAST
        return DRIVE[target ^ (law == 'objective')] if target is not None else KEEP


TASKS = {TOMOGRAPHY: TwoViewTomography, VANE: HystereticVane, QUOTA: NestedQuotas,
         TELEGRAPH: RefractoryTelegraph, REFUSAL: TwoViewTomography}

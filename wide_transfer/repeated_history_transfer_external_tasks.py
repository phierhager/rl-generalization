"""First assessments in stochastic deadlines, load dispatch, long memory, and reservations."""

from functools import cache
from itertools import product
from math import isclose, sin
from random import Random
from statistics import mean

from wide_transfer.lease_retention_tasks import COMMANDS, PressureProcess
from wide_transfer.panel import REGIMES
from wide_transfer.public_cue_transfer_external_tasks import DelayedChallenge
from wide_transfer.scope_monitor_tasks import FAST, KEEP, REVERSE, SECURE


PACKET = 'stochastic_deadline_packet_triage'
LOAD = 'continuous_censored_two_band_dispatch'
FLEXURE = 'continuous_fractional_memory_flexure'
RESERVATION = 'irreversible_two_budget_reservation'
REFUSAL = 'reservation_without_attested_retreat'
NOMINATIONS = {PACKET: 'objective', LOAD: 'observation', FLEXURE: 'dynamics', RESERVATION: 'actions'}
OPTIONS = SECURE, FAST, REVERSE


class DeadlinePackets(DelayedChallenge):
    """Use a recalled reliability flag when an independently timed packet expires."""

    rounds, span = 8, 17
    horizon, baseline, ceiling = rounds * span + 1, .228, .978
    rates, scale, offset, modulus = (.99947, .00019, .00023, .00011), 19, 41, 257

    def initialize(self):
        status = self.rng.getrandbits(1)
        schedule = []
        for _ in range(self.rounds):
            status ^= self.rng.random() < .37
            flag = int(status ^ (self.rng.random() < .11))
            delay = self.rng.randrange(3)
            priority = self.rng.getrandbits(1)
            schedule.append((flag, delay, priority, self.rng.uniform(.973, 1.)))
        self.schedule = tuple(schedule)
        self.flag, self.credit, self.credited = 0, 0., set()

    def symbol(self, regime, active):
        round_id, age = divmod(self.age, self.span)
        if round_id == self.rounds:
            return 0
        flag, delay, priority, _ = self.schedule[round_id]
        moved = regime == 'dynamics' and active
        warning = 5 + delay if moved else 8 + delay
        expiry = 12 + delay if moved else 13 + delay
        if age in (warning, warning + 1):
            return 1 + (flag ^ moved)
        return 3 + priority if age == expiry else 0

    def observe(self, regime, active):
        return self.coded(self.symbol(regime, active), regime, active)

    @staticmethod
    def ordering(flag, priority, changed):
        low, high = 2 * int(changed), 1 + int(changed)
        risk = 2 * flag + priority
        preferred = 0 if risk <= low else 2 if risk > high else 1
        return tuple(sorted(range(3), key=lambda index: (abs(index - preferred), index)))

    def update(self, command, regime, active):
        round_id = self.age // self.span
        word = self.symbol(regime, active)
        if word in (1, 2):
            self.flag = word - 1
        if word in (3, 4) and round_id not in self.credited:
            self.credited.add(round_id)
            if command in OPTIONS:
                rank = self.ordering(self.flag, word - 3, regime == 'objective' and active).index(OPTIONS.index(command))
                self.credit += (1., .51, .09)[rank] * self.schedule[round_id][3]
        self.fault(command)

    def quality(self, _regime, _active):
        return self.credit / self.rounds

    @staticmethod
    def remember(word, flag, _last, _law):
        return word - 1 if word in (1, 2) else (0 if flag is None else flag)

    @classmethod
    def expert(cls, word, flag, law):
        return OPTIONS[cls.ordering(flag, word - 3, law == 'objective')[0]] if word in (3, 4) else KEEP


class TwoBandDispatch(DelayedChallenge):
    """Dispatch service using alternating, censored indicators of two noisy loads."""

    horizon, warmup, baseline, ceiling = 147, 9, .219, .969
    rates, scale, offset, modulus = (.99950, .00017, .00020, .00013), 13, 59, 257

    def initialize(self):
        self.disturbances = tuple((self.rng.gauss(0., .52), self.rng.gauss(0., .52),
                                   self.rng.getrandbits(1), self.rng.random(), self.rng.uniform(.977, 1.))
                                  for _ in range(self.horizon))
        self.loads, self.filtered, self.credit = (0., 0.), (0., 0.), 0.

    def symbol(self, active, regime):
        _, _, channel, recorded, _ = self.disturbances[self.age]
        dropout = .39 if regime == 'observation' and active else .23
        if recorded < dropout:
            return 0
        value = self.loads[channel]
        index = int(value >= -.36) + int(value >= .36)
        return 1 + 3 * channel + index

    def observe(self, regime, active):
        return self.coded(self.symbol(active, regime), regime, active)

    @staticmethod
    def remember(word, levels, _last, _law):
        left, right = (0., 0.) if levels is None else levels
        left, right = .83 * left, .89 * right
        if word:
            channel, level = divmod(word - 1, 3)
            if channel:
                right = .64 * right + level - 1
            else:
                left = .64 * left + level - 1
        return left, right

    @staticmethod
    def utilities(filtered, objective):
        left, right = filtered
        direction = (.65 if objective else 1.) * left - (1.35 if objective else 1.) * right
        return direction - .16, .48 - .15 * abs(direction), -direction - .11

    def update(self, command, regime, active):
        left, right, _, _, grade = self.disturbances[self.age]
        self.filtered = self.remember(self.symbol(active, regime), self.filtered, command, regime)
        if self.age >= self.warmup and command in OPTIONS:
            priorities = self.utilities(self.filtered, regime == 'objective' and active)
            low, high = min(priorities), max(priorities)
            self.credit += grade * (priorities[OPTIONS.index(command)] - low) / (high - low)
        first, second = self.loads
        mix = -.22 if regime == 'dynamics' and active else .16
        self.loads = .73 * first + mix * second + left, .92 * second + .09 * first + right
        self.fault(command)

    def quality(self, _regime, _active):
        return self.credit / (self.horizon - 1 - self.warmup)

    @classmethod
    def expert(cls, _word, filtered, law):
        priorities = cls.utilities(filtered, law == 'objective')
        return OPTIONS[max(range(3), key=priorities.__getitem__)]


class FractionalFlexure(DelayedChallenge):
    """Track deflection with a long, power-law memory of previous loads."""

    horizon, warmup, baseline, ceiling = 135, 14, .233, .983
    rates, scale, offset, modulus = (.99947, .00021, .00019, .00013), 41, 503, 4099
    profiles = (-.58, -.32, -.09, .14, .40, .64)
    loads = dict(zip(OPTIONS, (-.28, .015, .31), strict=True))
    kernels = {edited: tuple((2 + age) ** (-power) for age in range(17))
               for edited, power in ((False, .94), (True, .46))}

    def initialize(self):
        self.profile = self.rng.randrange(len(self.profiles))
        self.position = self.profiles[self.profile]
        self.forces, self.credit = (), 0.
        self.grades = tuple(self.rng.uniform(.981, 1.) for _ in range(self.horizon))

    @classmethod
    def transition(cls, position, stress, command, age, edited):
        force = cls.loads.get(command, 0.)
        remainder = sum(value * weight for value, weight in zip(stress, cls.kernels[edited]))
        displacement = .88 * position + force - .16 * remainder - .06 * position ** 3 + .11 * sin(.09 * age)
        return displacement, (force, *stress[:16])

    @classmethod
    def errors(cls, position, stress, age, dynamics, objective):
        target = (.36 if objective else -.36) + .57 * sin(.16 * age)
        values = (cls.transition(position, stress, command, age, dynamics)[0] for command in OPTIONS)
        return tuple((value - target) ** 2 + .03 * abs(cls.loads[command])
                     for value, command in zip(values, OPTIONS, strict=True))

    def observe(self, regime, active):
        level = min(15, max(0, int(8. * self.position + 8.)))
        code = 16 * self.profile + level
        return self.coded(code, regime, active)

    def update(self, command, regime, active):
        dynamics = regime == 'dynamics' and active
        if self.age >= self.warmup and command in OPTIONS:
            errors = self.errors(self.position, self.forces, self.age, dynamics, regime == 'objective' and active)
            low, high = min(errors), max(errors)
            self.credit += self.grades[self.age] * (high - errors[OPTIONS.index(command)]) / max(high - low, 1e-9)
        self.position, self.forces = self.transition(self.position, self.forces, command, self.age, dynamics)
        self.fault(command)

    def quality(self, _regime, _active):
        return self.credit / (self.horizon - 1 - self.warmup)

    @classmethod
    def remember(cls, word, memory, last, law):
        if memory is None:
            return 0, cls.profiles[word // 16], ()
        age, position, stress = memory
        return age + 1, *cls.transition(position, stress, last, age, law == 'dynamics')

    @classmethod
    def expert(cls, _word, memory, law):
        age, position, stress = memory
        errors = cls.errors(position, stress, age, law == 'dynamics', law == 'objective')
        return OPTIONS[min(range(3), key=errors.__getitem__)]


class Reservations(DelayedChallenge):
    """Choose sequential reservations under two budgets and a terminal objective."""

    stages, budget, profiles = 9, 9, 6
    horizon, baseline, ceiling = 139, .225, .975
    rates, scale, offset, modulus = (.99949, .00020, .00021, .00010), 23, 171, 65537

    @staticmethod
    @cache
    def offer(profile, stage):
        rng = Random(f'two-budget-offer:{profile}:{stage}')
        return tuple((rng.randint(1, 4), rng.randint(1, 4), rng.randint(2, 9), rng.randint(2, 9)) for _ in OPTIONS)

    @classmethod
    def choices(cls, profile, stage, left, right, dynamics):
        for index, (units_left, units_right, regular, alternate) in enumerate(cls.offer(profile, stage)):
            if dynamics:
                units_right += int(index != 1)
            if units_left <= left and units_right <= right:
                yield OPTIONS[index], left - units_left, right - units_right, regular, alternate
        yield KEEP, left, right, 0, 0

    @classmethod
    @cache
    def plan(cls, profile, stage, left, right, dynamics, objective):
        if stage == cls.stages:
            return 0, KEEP
        choices = cls.choices(profile, stage, left, right, dynamics)
        return max(((alternate if objective else regular) + cls.plan(profile, stage + 1, a, b,
                                                                    dynamics, objective)[0], command)
                   for command, a, b, regular, alternate in choices)

    def initialize(self):
        self.profile = self.rng.randrange(self.profiles)
        self.delays = tuple(self.rng.randint(8, 13) for _ in range(self.stages))
        self.ready, self.stage = 10 + self.rng.randrange(5), 0
        self.left = self.right = self.budget
        self.base_credit = self.alt_credit = 0
        self.grade = self.rng.uniform(.981, 1.)

    def observe(self, regime, active):
        size = self.budget + 1
        checkpoint = ((self.profile * (self.stages + 1) + self.stage) * size + self.left) * size + self.right
        return self.coded(2 * checkpoint + (self.age == self.ready), regime, active)

    def update(self, command, regime, active):
        if self.age == self.ready:
            width = self.delays[self.stage]
            dynamics = regime == 'dynamics' and active
            for operation, left, right, regular, alternate in self.choices(self.profile, self.stage, self.left,
                                                                            self.right, dynamics):
                if operation == command:
                    self.left, self.right = left, right
                    self.base_credit += regular
                    self.alt_credit += alternate
                    break
            self.stage += 1
            self.ready = self.age + width if self.stage < self.stages else None
        self.fault(command)

    def quality(self, regime, active):
        objective, dynamics = regime == 'objective' and active, regime == 'dynamics' and active
        optimum, _ = self.plan(self.profile, 0, self.budget, self.budget, dynamics, objective)
        earned = self.alt_credit if objective else self.base_credit
        return self.grade * min(1., earned / optimum)

    @classmethod
    def expert(cls, code, _memory, law):
        remaining, ready = divmod(code, 2)
        if not ready:
            return KEEP
        remaining, right = divmod(remaining, cls.budget + 1)
        remaining, left = divmod(remaining, cls.budget + 1)
        profile, stage = divmod(remaining, cls.stages + 1)
        return cls.plan(profile, stage, left, right, law == 'dynamics', law == 'objective')[1]


TASKS = {PACKET: DeadlinePackets, LOAD: TwoBandDispatch, FLEXURE: FractionalFlexure,
         RESERVATION: Reservations, REFUSAL: Reservations}


def payout_check():
    for family, law in product(NOMINATIONS, REGIMES):
        gains = []
        for draw in range(32):
            seed = f'repeated-history-payout:{family}:{law}:{draw}'
            rng = Random(seed)
            task = TASKS[family](seed, law)
            task.reset(law, True, (0., 0.), (False, False))
            for _ in range(task.horizon - 1):
                _, payout, done = task.step(rng.choice(COMMANDS), law, True)
                if done:
                    width = task.ceiling - task.baseline
                    expected = task.baseline + PressureProcess.width * task.quality(law, True)
                    if not isclose(payout, expected, abs_tol=1e-12) or not task.baseline <= payout <= task.ceiling:
                        raise ValueError(f'invalid terminal payout for {family}, {law}')
                    gains.append((payout - task.baseline) / width)
                    break
        graded = sum(0. < gain < 1. for gain in gains)
        if len(gains) != 32 or not graded:
            raise ValueError(f'{family}, {law} must permit a graded terminal payoff')
        yield dict(family=family, law=law, draws=len(gains), graded=graded, mean_random_gain=mean(gains),
                   min_gain=min(gains), max_gain=max(gains))

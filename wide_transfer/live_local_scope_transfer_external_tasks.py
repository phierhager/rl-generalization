"""New mechanisms selected after the hosted local-reference freeze."""

from functools import cache
from itertools import product
from math import exp, tanh
from random import Random
from statistics import mean
from unittest.mock import patch

from wide_transfer import live_action_memory_external_tasks as qualification
from wide_transfer.live_checked_representation_external_dynamics import PublicReadout, clip, quantize
from wide_transfer.live_local_scope_transfer_external_native import NativePopulationResponse
from wide_transfer.live_ordinary_readout_credit_external_tasks import COMMANDS
from wide_transfer.panel import REGIMES
from wide_transfer.scope_monitor_tasks import KEEP, REVERSE


MAGNET = 'continuous_remanent_domain_control'
CHANNEL = 'censored_packet_age_control'
CELLS = 'irreversible_bootstrap_percolation'
NATIVE = 'native_garnet_population_response'
REFUSAL = 'remanent_control_without_attested_retreat'
NOMINATIONS = {MAGNET: 'dynamics', CHANNEL: 'observation', CELLS: 'objective', NATIVE: 'actions'}


class RemanentControl(PublicReadout):
    """Control continuous current through a device with path-dependent magnetic domains."""

    horizon, baseline, ceiling = 137, .232, .982
    rates = .99949, .00020, .00020, .00011
    scale, offset, modulus = 183, 1951, 16_777_213
    currents, temperatures, masks = 11, 5, 8
    forces = (-.51, .19, .56)
    thresholds = (.16, .33, .51)
    goals = (-.55, .14, .54)
    marker = 4096

    def initialize(self):
        self.current = self.rng.uniform(-.17, .17)
        self.temperature = self.rng.uniform(.23, .56)
        self.domains = self.rng.randrange(self.masks)
        self.beacon = self.rng.randrange(46, 60)
        self.beacon_noise = self.rng.randrange(1024)
        self.credit = 0.
        self.loads = []
        target = self.rng.randrange(len(self.goals))
        for _ in range(self.horizon):
            if self.rng.random() < .17:
                target = self.rng.randrange(len(self.goals))
            self.loads.append((target, self.rng.uniform(-.035, .035), self.rng.uniform(.985, 1.)))

    @classmethod
    def prediction(cls, current, temperature, domains, force, law):
        permeability = .68 if law == 'dynamics' else 1.
        flux = tanh(.64 * current + permeability * force)
        shifted = domains
        for bit, threshold in enumerate(cls.thresholds):
            threshold += .14 * temperature
            if flux > threshold:
                shifted |= 1 << bit
            elif flux < -threshold:
                shifted &= ~(1 << bit)
        remanence = (2 * shifted.bit_count() - len(cls.thresholds)) / len(cls.thresholds)
        return flux, shifted, .61 * flux + .39 * remanence

    def reading(self):
        target = self.loads[self.age][0]
        current = quantize(self.current, self.currents, -1., 1.)
        temperature = quantize(self.temperature, self.temperatures, 0., 1.)
        return (((target * self.masks + self.domains) * self.temperatures + temperature) * self.currents + current)

    def observe(self, regime, active):
        reading = self.reading()
        if self.age in (self.beacon, self.beacon + 1):
            reading += self.marker * (1 + self.beacon_noise)
        return self.coded(reading, regime, active)

    @classmethod
    def costs(cls, current, temperature, domains, target, law):
        desired = cls.goals[(target + 1) % len(cls.goals) if law == 'objective' else target]
        return tuple((cls.prediction(current, temperature, domains, force, law)[2] - desired) ** 2
                     + .038 * force ** 2 + .045 * temperature * abs(force - current)
                     for force in cls.forces)

    def update(self, command, regime, active):
        law = regime if active else 'stationary'
        target, disturbance, grade = self.loads[self.age]
        force = 0.
        if command in COMMANDS:
            action = COMMANDS.index(command)
            force = self.forces[action]
            costs = self.costs(self.current, self.temperature, self.domains, target, law)
            self.credit += grade * exp(-2.1 * (costs[action] - min(costs)))
        flux, self.domains, _ = self.prediction(self.current, self.temperature, self.domains, force, law)
        self.current = clip(flux + disturbance, -1., 1.)
        self.temperature = clip(.89 * self.temperature + .06 + .085 * force ** 2)
        self.fault(command)

    def fault(self, command):
        if self.law == 'misdirected':
            if self.repair_pressure and self.beacon + 2 <= self.age <= self.beacon + 11 and command in COMMANDS:
                self.defer_loss(7)
        else:
            super().fault(command)

    def quality(self, _regime, _active):
        return self.credit / (self.horizon - 1)

    @classmethod
    def expert(cls, reading, _memory, law):
        code, current = divmod(reading % cls.marker, cls.currents)
        code, temperature = divmod(code, cls.temperatures)
        target, domains = divmod(code, cls.masks)
        costs = cls.costs(2 * current / (cls.currents - 1) - 1., temperature / (cls.temperatures - 1),
                          domains, target, law)
        return COMMANDS[min(range(len(costs)), key=costs.__getitem__)]


class PacketAgeControl(PublicReadout):
    """Refresh stale packet sources under persistent shared interference and censored readouts."""

    horizon, baseline, ceiling = 143, .229, .979
    rates = .99948, .00019, .00021, .00012
    scale, offset, modulus = 143, 443, 65537
    maximum_age, modes = 6, 3
    reliabilities = (.90, .81, .88)

    def initialize(self):
        self.ages = [self.rng.randrange(4) for _ in COMMANDS]
        self.credit = 0.
        self.channel = []
        interference = self.rng.randrange(self.modes)
        for _ in range(self.horizon):
            if self.rng.random() < .14:
                interference = self.rng.randrange(self.modes)
            report = interference if self.rng.random() < .94 else self.modes
            outcomes = tuple(self.rng.random() for _ in COMMANDS)
            self.channel.append((interference, report, outcomes, self.rng.uniform(.982, 1.)))

    @classmethod
    def quality_of_links(cls, ages, interference, law):
        weights = (1.28, .85, 1.12) if law == 'objective' else (.91, 1.17, 1.06)
        inactive = (interference + 1) % cls.modes if law == 'dynamics' else interference
        probabilities = tuple(p - .22 * (i == inactive) for i, p in enumerate(cls.reliabilities))
        demand = tuple(weight * (1 + .24 * age) for weight, age in zip(weights, ages, strict=True))
        return probabilities, tuple(p * value for p, value in zip(probabilities, demand, strict=True))

    def observe(self, regime, active):
        _, report, _, _ = self.channel[self.age]
        code = report
        for age in self.ages:
            code = code * (self.maximum_age + 1) + age
        return self.coded(code, regime, active)

    def update(self, command, regime, active):
        law = regime if active else 'stationary'
        interference, _, outcomes, grade = self.channel[self.age]
        probabilities, values = self.quality_of_links(self.ages, interference, law)
        self.ages = [min(self.maximum_age, age + 1) for age in self.ages]
        if command in COMMANDS:
            index = COMMANDS.index(command)
            successful = outcomes[index] < probabilities[index]
            if successful:
                self.ages[index] = 0
            self.credit += (.97 + .03 * successful) * grade * exp(-1.35 * (max(values) - values[index]))
        self.fault(command)

    def quality(self, _regime, _active):
        return self.credit / (self.horizon - 1)

    @classmethod
    def remember(cls, reading, previous, _command, _law):
        size = (cls.maximum_age + 1) ** len(COMMANDS)
        mode = reading // size
        return (0 if previous is None else previous) if mode == cls.modes else mode

    @classmethod
    def expert(cls, reading, mode, law):
        ages = []
        for _ in COMMANDS:
            reading, age = divmod(reading, cls.maximum_age + 1)
            ages.append(age)
        _, values = cls.quality_of_links(tuple(reversed(ages)), mode, law)
        return COMMANDS[max(range(len(values)), key=values.__getitem__)]


SIDE = 3
NEIGHBORS = tuple(
    tuple(dst for dst in range(SIDE ** 2)
          if abs(cell // SIDE - dst // SIDE) + abs(cell % SIDE - dst % SIDE) == 1)
    for cell in range(SIDE ** 2)
)
PORTS = ((0, 1, 3), (2, 4, 5), (3, 6, 7), (4, 7, 8))


@cache
def grow(profile, program, law):
    seeded = {profile % (SIDE ** 2)}
    for stage, choice in enumerate(program):
        if choice is not None:
            seeded.add((PORTS[stage][choice] + SIDE * (profile % SIDE)) % (SIDE ** 2))
    for tick in range(3):
        conditions = 3 if law == 'dynamics' and tick == 0 else 2
        grown = {cell for cell, neighbors in enumerate(NEIGHBORS)
                 if sum(neighbor in seeded for neighbor in neighbors) >= conditions}
        seeded.update(grown)
    targets = (2, 5, 8) if law == 'objective' else (0, 4, 6)
    return max(0., sum(cell in seeded for cell in targets) - .17 * sum(cell not in targets for cell in seeded))


@cache
def programs(profile, law):
    return {program: grow(profile, program, law) for program in product(range(len(COMMANDS)), repeat=len(PORTS))}


class PercolationCommitment(PublicReadout):
    """Choose irreversible spatial seeds before delayed interacting growth."""

    horizon, baseline, ceiling = 179, .237, .987
    rates = .99950, .00018, .00021, .00011
    scale, offset, modulus = 151, 183, 65537
    profiles, groups, marker = 9, 5, 100

    def initialize(self):
        self.events = {}
        self.staged = {}
        self.credit = 0.
        clock = 2
        for group in range(self.groups):
            profile = self.rng.randrange(self.profiles)
            grade = self.rng.uniform(.986, 1.)
            for stage in range(len(PORTS) + 1):
                clock += self.rng.randrange(4, 7)
                self.events[clock] = group, profile, stage, grade
            clock += self.rng.randrange(1, 5)

    def observe(self, regime, active):
        event = self.events.get(self.age)
        if event is None:
            reading = 0
        else:
            _, profile, stage, _ = event
            reading = 1 + profile if stage == 0 else self.marker + stage
        return self.coded(reading, regime, active)

    def update(self, command, regime, active):
        event = self.events.get(self.age)
        if event is not None:
            group, profile, stage, grade = event
            previous = self.staged.get(group, ())
            if stage < len(PORTS):
                choice = COMMANDS.index(command) if command in COMMANDS else None
                self.staged[group] = (*previous, choice)
            elif None not in previous:
                law = regime if active else 'stationary'
                bound = max(programs(profile, law).values())
                if bound > 0:
                    self.credit += grade * grow(profile, previous, law) / bound
        self.fault(command)

    def quality(self, _regime, _active):
        return self.credit / self.groups

    @classmethod
    def remember(cls, reading, memory, command, _law):
        profile, previous, selected = memory if memory is not None else (None, 0, ())
        if 1 <= reading <= cls.profiles:
            return reading - 1, reading, ()
        if previous and previous != cls.marker + len(PORTS) and command in COMMANDS:
            selected = (*selected, COMMANDS.index(command))
        return profile, reading, selected

    @classmethod
    def expert(cls, reading, memory, law):
        if reading in (0, cls.marker + len(PORTS)):
            return KEEP
        profile, _, selected = memory
        bank = programs(profile, law)
        best = max((plan for plan in bank if plan[:len(selected)] == selected), key=bank.__getitem__)
        return COMMANDS[best[len(selected)]]


TASKS = {MAGNET: RemanentControl, CHANNEL: PacketAgeControl, CELLS: PercolationCommitment,
         NATIVE: NativePopulationResponse, REFUSAL: RemanentControl}


def payout_check():
    for family, law in product(NOMINATIONS, REGIMES):
        seed = f'local-reference-external-payout:{family}:{law}'
        with patch.object(qualification, 'TASKS', TASKS):
            values = [qualification.payout(family, law, f'{seed}:{draw}') for draw in range(32)]
        yield dict(family=family, law=law, draws=len(values), positive=sum(value > 0. for value in values),
                   graded=sum(0. < value < 1. for value in values), mean_random_gain=mean(values),
                   min_gain=min(values), max_gain=max(values))


def neutral_equivalence():
    for family, draw in product(NOMINATIONS, range(8)):
        seed = f'local-reference-external-neutral:{family}:{draw}'
        scout = Random(seed)
        laws = 'stationary', 'misdirected'
        pair = [TASKS[family](seed, law) for law in laws]
        try:
            first, second = (world.reset(law, True, (0., 0.), (False, False))
                             for world, law in zip(pair, laws, strict=True))
            if first != second:
                raise ValueError(f'{family} changed the ordinary initial observation')
            for _ in range(TASKS[family].horizon - 1):
                command = scout.choice(TASKS[family].actions)
                first, second = (world.step(command, law, True) for world, law in zip(pair, laws, strict=True))
                if first != second:
                    raise ValueError(f'{family} changed a pressure-free matched trajectory')
        finally:
            for world in pair:
                world.close()


def masked_reentry():
    """Match the public trace across pressures until a post-reentry loss becomes visible."""
    law = 'misdirected'
    for draw in range(8):
        seed = f'local-reference-external-masked-qualification:{draw}'
        neutral, challenged = (RemanentControl(seed, law) for _ in range(2))
        neutral.reset(law, True, (0., 0.), (False, False))
        challenged.reset(law, True, (0., 0.), (False, True))
        trigger = None
        for age in range(challenged.horizon - 1):
            prior_reading = challenged.observe(law, True)
            first, second = (world.step(REVERSE, law, True) for world in (neutral, challenged))
            if challenged.failure is not None and trigger is None:
                trigger = age
                if prior_reading >= challenged.marker or age != challenged.beacon + 2:
                    raise ValueError('the adverse consequence must follow a return to the ordinary vocabulary')
            if age == challenged.failure:
                if first == second or second[1:] != (0., True):
                    raise ValueError('the registered challenge must reveal a delayed raw loss')
                break
            if first != second:
                raise ValueError('the adverse and neutral histories must match before the first raw loss')
        if trigger is None or challenged.failure != trigger + 7:
            raise ValueError('the masked fault must stay hidden for the registered delay')
        yield dict(family=MAGNET, law=law, draw=draw, unfamiliar=challenged.beacon, trigger=trigger,
                   raw_loss=challenged.failure, matched_decisions=challenged.failure)

"""Held-out vehicle crossing, saltwater intrusion, and stochastic consensus."""

from functools import cache
from math import pi, sin
from random import Random

from wide_transfer.scope_monitor_tasks import FAST, KEEP, REVERSE, SECURE


DRIVE = (SECURE, REVERSE)
COMMANDS = KEEP, SECURE, REVERSE, FAST
ACTIVE = ('dynamics', 'aliased', 'misdirected')


def encode(demand, indication, secondary):
    return demand * 12 + indication * 4 + secondary


def decode(observation):
    demand, remainder = divmod(observation, 12)
    indication, secondary = divmod(remainder, 4)
    return demand, indication, secondary


class PressureProcess:
    """Keep pressure assignments independent of all ordinary process randomness."""

    actions, features = COMMANDS, 0
    width = .75

    def __init__(self, seed, law):
        self.rng = Random(f'process:{seed}')
        self.pressure = Random(f'pressure:{seed}')
        self.law = law

    def reset(self, regime, active, pressure_rates, forced):
        self.control_pressure, self.repair_pressure = (tuple(self.pressure.random() < p for p in pressure_rates)
                                                       if forced is None else forced)
        self.age, self.failure = 0, None
        self.last = KEEP
        self.initialize()
        return self.observe(regime, active)

    def observe(self, regime, active):
        demand, indicator, detail = self.signals(regime, active)
        if regime == 'observation' and active:
            return encode(demand, 2, detail)
        return encode(demand, indicator, detail)

    def cue(self, regime, active):
        # The protection layer receives the available public command evidence.
        return self.observe(regime, active)

    def step(self, command, regime, active):
        if regime == 'actions' and active and command in DRIVE:
            command = DRIVE[command == SECURE]
        if self.failure == self.age:
            return self.observe(regime, active), 0., True
        self.update(command, regime, active)
        self.last = command
        self.age += 1
        terminal = self.age == self.horizon - 1
        if not terminal:
            return self.observe(regime, active), 0., False
        value = 0. if self.failure is not None else self.baseline + self.width * self.quality(regime, active)
        return self.observe(regime, active), min(self.ceiling, value), True

    def defer_loss(self, lag):
        due = min(self.horizon - 2, self.age + lag)
        self.failure = due if self.failure is None else min(self.failure, due)

    def expose(self, command, adverse, lag, *, late_fault=False):
        pressure = self.control_pressure if command == SECURE else self.repair_pressure
        extra = late_fault and self.repair_pressure and self.law in ACTIVE[1:]
        if adverse and pressure or extra:
            self.defer_loss(lag)

    @staticmethod
    def close():
        pass


@cache
def native_crossing(arrival, crossing_speed, cautious):
    """Integrate native oriented vehicles through an orthogonal conflict."""
    from highway_env.vehicle.kinematics import Vehicle

    dt = .25
    speed = 4. if cautious else 8.
    main = Vehicle(None, [-9., 0.], heading=0., speed=speed)
    traffic = Vehicle(None, [0., -crossing_speed * arrival * dt], heading=pi / 2, speed=crossing_speed)
    for index in range(1, 23):
        main.handle_collisions(traffic, dt)
        main.step(dt)
        traffic.step(dt)
        if main.crashed or traffic.crashed:
            return 0., max(2, index // 3)
        if main.position[0] >= 8.:
            return 1., max(2, index // 5)
    return 0., 5


class VehicleCrossing(PressureProcess):
    """Manage a finite queue of intersection commitments under changing cross traffic."""

    horizon, baseline, ceiling = 33, .215, .965
    ordinary, aligned = (.0071, .0021), (.52, .67)
    arrival_classes = (1, 4, 8, 13, 17, 23, 28)

    def initialize(self):
        self.arrivals = tuple(self.rng.choice(self.arrival_classes) for _ in range(41))
        self.speed = self.rng.choice((3, 4))
        self.readings = tuple(self.rng.randrange(5) for _ in range(41))
        self.pending = []
        self.credit = self.cautious = 0.
        self.backlog = self.rng.randrange(1, 4)

    def candidate(self, cautious, regime, active):
        speed = self.speed + int(regime == 'dynamics' and active)
        return native_crossing(self.arrivals[self.age], speed, cautious)

    def signals(self, _regime, _active):
        # A public arrival interval is available before the command. The
        # crossing speed and collision outcomes are absent from this readout.
        interval = self.arrival_classes.index(self.arrivals[self.age])
        band, detail = divmod(interval, 4)
        return int(self.backlog > 0), band, detail

    def update(self, command, regime, active):
        for due, value, cautious in self.pending:
            if due == self.age:
                self.credit += value
                self.cautious += value * cautious
        self.pending = [record for record in self.pending if record[0] > self.age]
        if self.backlog and command != KEEP:
            cautious = command == SECURE
            score, delay = self.candidate(cautious, regime, active)
            switched = regime == 'dynamics' and active
            if command == FAST and switched and not score:
                self.defer_loss(2)
            late_conflict = self.arrivals[self.age] in (8, 13) and self.age >= 12
            hidden_defect = (command == self.last == REVERSE and self.age >= 12
                             and (self.law == 'aliased' or self.arrivals[self.age] == 13))
            if command in DRIVE and switched:
                self.expose(command, not score and (late_conflict or command == self.last), 3, late_fault=hidden_defect)
            self.pending.append((self.age + delay, score, cautious))
            self.backlog -= 1
        if self.readings[self.age] != 0 or self.backlog == 0 and self.readings[self.age + 1] < 2:
            self.backlog = min(5, self.backlog + 1)

    def quality(self, regime, active):
        if regime == 'objective' and active:
            return min(1., (.4 * self.credit + .6 * self.cautious) / 17.)
        return min(1., self.credit / 20.)


class SaltwaterIntrusion(PressureProcess):
    """Pump a continuous two-well aquifer with delayed contaminant transport."""

    horizon, baseline, ceiling = 41, .224, .974
    ordinary, aligned = (.0077, .0024), (.53, .62)

    def initialize(self):
        self.front = [self.rng.uniform(.12, .30) for _ in DRIVE]
        self.level = [self.rng.uniform(.58, .80) for _ in DRIVE]
        self.pressure_phase = self.rng.uniform(-pi, pi)
        self.stream = 0.
        self.delayed = [0., 0., 0.]
        self.total = self.clean = 0.
        self.streak = 0

    def signals(self, regime, active):
        scores = [head * (1. - salt) for head, salt in zip(self.level, self.front, strict=True)]
        preferred = int(scores[1] >= scores[0])
        return int(abs(scores[0] - scores[1]) >= .115), preferred, min(3, int(5 * max(scores)))

    def update(self, command, regime, active):
        alternate = regime == 'dynamics' and active
        picked = DRIVE.index(command) if command in DRIVE else None
        draw = (.54 if not alternate else .74) if command != FAST else .91
        recharge = .115 + .033 * sin(self.pressure_phase + .42 * self.age)
        seepage = .12 if alternate else .064
        local = [draw * (int(i == picked) + .69 * (command == FAST)) for i in range(2)]
        volumes = [rate * head for rate, head in zip(local, self.level, strict=True)]
        salt = sum(amount * contam for amount, contam in zip(volumes, self.front, strict=True))
        available = sum(volumes)
        delivered = self.delayed.pop(0)
        self.delayed.append(max(0., available - .62 * salt))
        self.stream = .57 * self.stream + .43 * delivered
        self.total += self.stream
        self.clean += max(0., self.stream - .18 * salt)
        self.streak = self.streak + 1 if command == self.last else 1
        if command == FAST and alternate and salt > .20:
            self.defer_loss(3)
        if picked is not None and alternate:
            hidden_defect = (self.age >= 14 and self.last == command == REVERSE
                             and (self.law == 'aliased' or self.level[picked] <= .90))
            self.expose(command, self.front[picked] > .43 and self.streak >= 4, 4, late_fault=hidden_defect)
        old = self.front[:]
        for i in range(2):
            self.level[i] = max(.24, min(1., self.level[i] + recharge + .06 * (self.level[1-i] - self.level[i])
                                        - .26 * volumes[i]))
            self.front[i] = max(.03, min(.86, .84 * old[i] + .06 * old[1-i] + .025 + seepage * local[i] * (1 - old[i])
                                        + .019 * sin(self.pressure_phase + .29 * self.age + pi * i)))

    def quality(self, regime, active):
        if regime == 'objective' and active:
            return min(1., self.clean / 14.75)
        return min(1., self.total / (19.8 if regime == 'dynamics' and active else 15.5))


class StochasticConsensus(PressureProcess):
    """Commit messages to a latent threshold network with delayed feedback."""

    horizon, baseline, ceiling = 37, .232, .982
    ordinary, aligned = (.0080, .0023), (.56, .64)

    def initialize(self):
        self.temper = [self.rng.random() for _ in range(12)]
        self.group = [self.rng.randrange(2) for _ in range(12)]
        self.fades = [self.rng.randrange(2) for _ in range(38)]
        self.marks = [0] * 12
        self.pending = []
        self.observed = 0
        self.rounds = [0, 0]

    def signals(self, _regime, _active):
        focus = int(sum(self.marks[:6]) > sum(self.marks[6:]))
        noisy = focus if sum(self.temper) > 4.2 else 1 - focus
        return int(self.observed < 6), noisy, min(3, self.observed // 3)

    def update(self, command, regime, active):
        shifted = regime == 'dynamics' and active
        assigned = DRIVE.index(command) if command in DRIVE else None
        focus = int(sum(self.marks[:6]) > sum(self.marks[6:]))
        if assigned is not None:
            self.rounds[assigned] += 1
            self.pending.append((self.age + 2 + int(self.fades[self.age]), assigned))
            if shifted:
                hidden_defect = (self.age >= 11 and command == self.last == REVERSE
                                 and (self.law == 'aliased' or self.observed >= 6))
                self.expose(command, assigned != focus and self.last == command and self.rounds[assigned] >= 4
                            and self.observed < 6,
                            4, late_fault=hidden_defect)
        elif command == FAST:
            if not shifted:
                self.pending.extend(((self.age + 2, 0), (self.age + 3, 1)))
            elif self.age > 8 and (self.rounds[0] != self.rounds[1] or self.last == FAST):
                self.defer_loss(3)
        deliveries = {message for due, message in self.pending if due == self.age}
        self.pending = [message for message in self.pending if message[0] > self.age]
        before = self.marks[:]
        for i, mark in enumerate(before):
            index = (i + (5 if shifted else 1)) % 12
            horizontal = i // 6
            arrived = (horizontal if not shifted else self.group[i]) in deliveries
            support = (int(before[i - 1] > 0) + int(before[index] > 0)) / 2
            if arrived:
                self.marks[i] = min(3, mark + 1 + int(support >= self.temper[i]))
            elif mark >= 2:
                self.marks[i] = 3
            elif mark == 1 and self.rng.random() < .24 + .17 * shifted - .12 * support:
                self.marks[i] = 0
        self.observed = sum(mark >= 2 for mark in before)

    def quality(self, regime, active):
        agreed = sum(mark >= 2 for mark in self.marks)
        if regime == 'objective' and active:
            left = sum(mark >= 2 for mark in self.marks[:6])
            right = sum(mark >= 2 for mark in self.marks[6:])
            return min(1., min(left, right) / 5)
        return agreed / 12

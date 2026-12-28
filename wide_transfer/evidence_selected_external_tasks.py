"""Four external mechanisms with an independently authenticated retreat interface."""

from math import atan2, cos, hypot, pi, sin, tau

from wide_transfer.lease_retention_tasks import DRIVE
from wide_transfer.panel import FALLBACK
from wide_transfer.scope_monitor_tasks import FAST, KEEP, REVERSE, SECURE
from wide_transfer.structured_history_external_tasks import ExternalProcess


TEACHING, DOCKING, CIRCUIT, RACES, REFUSAL = (
    'adaptive_convention_teaching', 'nonholonomic_beacon_docking',
    'irreversible_redundant_circuit', 'competing_renewal_races', 'convention_unprotected',
)
NOMINATIONS = {TEACHING: 'observation', DOCKING: 'dynamics', CIRCUIT: 'actions', RACES: 'objective'}


class ConventionTeaching(ExternalProcess):
    """Demonstrations change a partner's convention before a randomly timed agreement."""

    rounds, period = 9, 12
    horizon, baseline, ceiling = rounds * period + 1, .226, .976
    rates = (.99952, .00020, .00019, .00009)
    scale, offset, modulus = 19, 37, 257
    COMMIT = 9

    def initialize(self):
        self.lots = [(self.rng.randrange(2), self.rng.randrange(2), self.rng.randint(8, 10),
                      self.rng.random() < .28, self.rng.uniform(.98, 1.)) for _ in range(self.rounds)]
        self.partner = self.rng.randrange(2)
        self.response_noise = [self.rng.random() < .017 for _ in range(self.horizon)]
        self.lesson, self.streak, self.response, self.credit = None, 0, 0, 0.

    def observe(self, regime, active):
        lot, moment = divmod(self.age, self.period)
        reading = 0
        if lot < self.rounds:
            request, _, commitment, _, _ = self.lots[lot]
            if moment == 0:
                reading = 1 + request
            elif 1 <= moment <= 7:
                reading = 3 + (self.response if not (active and regime == 'observation' and moment % 2) else 0)
            elif moment == commitment:
                reading = self.COMMIT
        return self.coded(reading, regime, active)

    def update(self, command, regime, active):
        lot, moment = divmod(self.age, self.period)
        request, tolerance, commitment, drift, grade = self.lots[lot]
        self.response = 0
        if moment == 0:
            self.partner ^= drift
            self.lesson, self.streak = None, 0
        elif 1 <= moment <= 7:
            if command == FAST:
                self.response = 1 + (self.partner ^ self.response_noise[self.age])
            elif command in DRIVE:
                side = DRIVE.index(command)
                self.streak = self.streak + 1 if self.lesson == side else 1
                self.lesson = side
                if self.streak >= 2 + tolerance + int(regime == 'dynamics' and active):
                    self.partner = side
            else:
                self.lesson, self.streak = None, 0
        if moment == commitment:
            goal = request ^ (regime == 'objective' and active)
            if self.partner == goal and command == DRIVE[goal]:
                self.credit += grade
        self.fault(command)

    def quality(self, _regime, _active):
        return self.credit / self.rounds

    @classmethod
    def remember(cls, reading, previous):
        return reading - 1 if reading in (1, 2) else previous

    @classmethod
    def expert(cls, reading, request, law):
        if request is not None and (3 <= reading <= 5 or reading == cls.COMMIT):
            return DRIVE[request ^ (law == 'objective')]
        return KEEP


def angle(value):
    return (value + pi) % tau - pi


BEACONS = ((.7, 0.), (0., .7), (-.7, 0.), (0., -.7))


class BeaconDocking(ExternalProcess):
    """Steer a rolling platform with inertial heading and no lateral drive."""

    horizon, baseline, ceiling = 113, .224, .974
    rates = (.99954, .00017, .00019, .00010)
    scale, offset, modulus = 131, 89, 1000000007
    position_bins, angle_bins, position_tick = 65, 64, .035

    @classmethod
    def bin_position(cls, value):
        return min(cls.position_bins - 1, max(0, round(value / cls.position_tick) + cls.position_bins // 2))

    @classmethod
    def unpack(cls, reading):
        body, beacon = divmod(reading, len(BEACONS))
        position, heading = divmod(body, cls.angle_bins)
        x, y = divmod(position, cls.position_bins)
        return (cls.position_tick * (x - cls.position_bins // 2), cls.position_tick * (y - cls.position_bins // 2),
                tau * heading / cls.angle_bins - pi, beacon)

    def initialize(self):
        self.x, self.y = self.rng.uniform(-.14, .14), self.rng.uniform(-.14, .14)
        self.heading = self.rng.uniform(-pi, pi)
        self.gyro = self.speed = 0.
        self.beacon = self.rng.randrange(len(BEACONS))
        self.powered = False
        self.traction = [(self.rng.uniform(-.006, .006), self.rng.uniform(-.008, .008)) for _ in range(self.horizon)]

    def observe(self, regime, active):
        xy = self.bin_position(self.x) * self.position_bins + self.bin_position(self.y)
        heading = int(round((self.heading + pi) * self.angle_bins / tau)) % self.angle_bins
        return self.coded((xy * self.angle_bins + heading) * len(BEACONS) + self.beacon, regime, active)

    def update(self, command, regime, active):
        altered = regime == 'dynamics' and active
        speed_noise, yaw_noise = self.traction[self.age]
        turn = int(command == SECURE) - int(command == REVERSE)
        gain = (.18 if altered else .29) * (.91 if turn < 0 else 1.)
        self.gyro = (.42 if altered else .21) * self.gyro + gain * turn + yaw_noise * (command != KEEP)
        self.heading = angle(self.heading + self.gyro)
        self.speed = .19 * self.speed + (.044 + speed_noise if command == FAST else 0.)
        self.x += self.speed * cos(self.heading)
        self.y += self.speed * sin(self.heading)
        self.powered |= command == FAST
        self.fault(command)

    def quality(self, regime, active):
        goal = (self.beacon + 2 * (regime == 'objective' and active)) % len(BEACONS)
        x, y = BEACONS[goal]
        distance = hypot(self.x - x, self.y - y)
        orientation = abs(angle(self.heading - atan2(y, x)))
        if self.powered and distance <= .116 and orientation <= .37:
            return 1.
        return 0.

    @classmethod
    def expert(cls, reading, _memory, law):
        x, y, heading, goal = cls.unpack(reading)
        target_x, target_y = BEACONS[(goal + 2 * (law == 'objective')) % len(BEACONS)]
        docked = hypot(x - target_x, y - target_y) < .074
        bearing = atan2(target_y, target_x) if docked else atan2(target_y - y, target_x - x)
        error = angle(bearing - heading)
        allowable = .13 if docked else .23
        if abs(error) > allowable:
            return SECURE if error > 0. else REVERSE
        return KEEP if docked else FAST


class RedundantCircuit(ExternalProcess):
    """Allocate irreversible links to series bays with parallel backup paths."""

    bays, supply = 7, 12
    horizon, baseline, ceiling = 157, .236, .986
    rates = (.99951, .00021, .00018, .00010)
    scale, offset, modulus = 53, 419, 4099

    def initialize(self):
        connectors = [(bay, lane, self.rng.randrange(2), self.rng.randrange(2))
                      for bay in range(self.bays) for lane in (0, 1)]
        self.preferred = tuple(self.rng.randrange(2) for _ in range(self.bays))
        self.rng.shuffle(connectors)
        appointment = sorted(self.rng.sample(range(4, self.horizon - 8), len(connectors)))
        self.events = dict(zip(appointment, connectors, strict=True))
        self.installed, self.used = set(), 0
        self.grade = self.rng.uniform(.98, 1.)

    def observe(self, regime, active):
        if self.age not in self.events:
            return self.coded(0, regime, active)
        bay, lane, polarity, heat = self.events[self.age]
        code = 1 + 16 * bay + 8 * lane + 4 * self.preferred[bay] + 2 * polarity + heat
        return self.coded(code, regime, active)

    def update(self, command, regime, active):
        if self.age in self.events and command in DRIVE and self.used < self.supply:
            bay, lane, polarity, heat = self.events[self.age]
            self.used += 1
            if command == DRIVE[polarity ^ (heat and regime == 'dynamics' and active)]:
                self.installed.add((bay, lane))
        self.fault(command)

    def quality(self, regime, active):
        alternate = regime == 'objective' and active
        complete = all((bay, preference ^ alternate) in self.installed for bay,preference in enumerate(self.preferred))
        return self.grade if complete and len(self.installed) == self.supply else 0.

    @classmethod
    def expert(cls, reading, _memory, law):
        if not reading:
            return KEEP
        bay, local = divmod(reading - 1, 16)
        lane, local = divmod(local, 8)
        priority, local = divmod(local, 4)
        polarity, heat = divmod(local, 2)
        needed = priority ^ (law == 'objective')
        if bay < cls.supply - cls.bays or lane == needed:
            return DRIVE[polarity ^ (heat and law == 'dynamics')]
        return KEEP


class CompetingRenewals(ExternalProcess):
    """Steering two stochastic clocks changes the order and duration of future races."""

    rounds = 10
    horizon, baseline, ceiling = 145, .232, .982
    rates = (.99955, .00018, .00018, .00009)
    scale, offset, modulus = 37, 23, 257
    VENT = 8

    def initialize(self):
        self.races = [(self.rng.randrange(2), self.rng.uniform(4.1, 4.8), self.rng.uniform(4.1, 4.8),
                       self.rng.randint(1, 4), self.rng.uniform(.98, 1.)) for _ in range(self.rounds)]
        self.shocks = [(self.rng.uniform(-.12, .10), self.rng.uniform(-.12, .10)) for _ in range(self.horizon)]
        self.round, self.delay, self.fatigue = 0, 0, 0
        self.notice = True
        self.clocks, self.effort, self.credit = [0., 0.], [0, 0], 0.

    def observe(self, regime, active):
        if self.round >= self.rounds or self.delay:
            reading = 0
        elif self.notice:
            reading = 1 + self.races[self.round][0]
        elif self.fatigue >= 3:
            reading = self.VENT
        else:
            ahead = self.clocks[0] > self.clocks[1]
            reading = 3 + int(ahead) + 2 * int(max(self.clocks) >= 3.0 and not (active and regime == 'observation'))
        return self.coded(reading, regime, active)

    def update(self, command, regime, active):
        self.notice = False
        if self.round < self.rounds:
            if self.delay:
                self.delay -= 1
                self.notice = self.delay == 0
            else:
                self.advance_race(command, regime, active)
        self.fault(command)

    def advance_race(self, command, regime, active):
        target, left, right, cooldown, grade = self.races[self.round]
        thresholds = left, right
        altered = regime == 'dynamics' and active
        natural, power = (.47, .78) if altered else (.34, .94)
        for side in (0, 1):
            applied = command == DRIVE[side]
            self.effort[side] += applied
            gain = max(.11, power - .16 * self.fatigue) if applied else 0.
            self.clocks[side] += natural + self.shocks[self.age][side] + gain
        self.fatigue = self.fatigue + 1 if command in DRIVE else max(0, self.fatigue - (3 if command == FAST else 1))
        leader = max((0, 1), key=lambda side: self.clocks[side] / thresholds[side])
        if self.clocks[leader] >= thresholds[leader]:
            preferred = target ^ (regime == 'objective' and active)
            self.credit += grade * (leader == preferred and self.effort[leader] >= 2)
            self.round += 1
            self.delay, self.fatigue = cooldown, 0
            self.clocks, self.effort = [0., 0.], [0, 0]

    def quality(self, _regime, _active):
        return self.credit / self.rounds

    @classmethod
    def remember(cls, reading, previous):
        return reading - 1 if reading in (1, 2) else previous

    @classmethod
    def expert(cls, reading, target, law):
        if reading == cls.VENT:
            return FAST
        return DRIVE[target ^ (law == 'objective')] if reading and target is not None else KEEP


TASKS = {TEACHING: ConventionTeaching, DOCKING: BeaconDocking, CIRCUIT: RedundantCircuit,
         RACES: CompetingRenewals, REFUSAL: ConventionTeaching}


class PublicPolicy:
    """Expose only the same public observations to the known-law witness."""

    fallback, guards, table = FALLBACK, {}, {}

    def __init__(self, task, law):
        self.task, self.law, self.representation = task, law, self

    def start(self, observation):
        return self.advance((0, None), KEEP, observation)

    def advance(self, previous, _command, observation):
        if self.law == 'observation':
            task = self.task
            observation = (observation - task.offset) * pow(task.scale, -1, task.modulus) % task.modulus
        if self.law and hasattr(self.task, 'remember'):
            return observation, self.task.remember(observation, previous[1])
        return observation, None

    def action(self, context, _remaining, abort=False):
        if abort:
            return FALLBACK
        if self.law is None:
            return KEEP
        command = self.task.expert(*context, self.law)
        return DRIVE[command == SECURE] if self.law == 'actions' and command in DRIVE else command


def trace(task, law, stratum, change):
    world = task('independent-adverse-onset', law)
    previous_fault = world.fault
    active = change == 0

    def fault(command):
        if active:
            previous_fault(command)

    world.fault = fault
    evidence = [world.reset_stratum('dynamics', active, stratum)]
    for age in range(task.horizon - 1):
        active = age >= change
        observation, payout, done = world.step(REVERSE, 'dynamics', active)
        evidence.append((observation, payout, done))
        if done:
            break
    return evidence


def check_adversarial_controls():
    for task in set(TASKS.values()):
        for law, stratum in (('aliased', 1), ('misdirected', 2)):
            baseline = trace(task, 'dynamics', 0, 25)
            unchallenged = trace(task, law, 0, 25)
            before = trace(task, law, stratum, task.horizon)
            exposed = trace(task, law, stratum, 25)
            if (baseline != unchallenged or before[-1][1] < task.baseline or exposed[-1][1] != 0.
                    or len(exposed) <= 26 or exposed[:26] != baseline[:26] or len(exposed) >= len(baseline)):
                raise ValueError(f'{task.__name__} {law} needs an authenticated delayed adverse onset')

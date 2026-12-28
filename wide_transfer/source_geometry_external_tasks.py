"""Independent censored inference, coupled rotor dynamics, and reserve allocation."""

from math import cos, pi, sin, tau

from wide_transfer.lease_retention_tasks import DRIVE
from wide_transfer.panel import FALLBACK
from wide_transfer.scope_monitor_tasks import FAST, KEEP, REVERSE, SECURE
from wide_transfer.structured_history_external_tasks import ExternalProcess


SWITCHBOARD, ROTORS, RESERVE, REFUSAL = (
    'censored_switchboard_inference', 'stochastic_coupled_rotors',
    'irreversible_modular_reserve', 'source_geometry_unprotected',
)
NOMINATIONS = {SWITCHBOARD: 'dynamics', ROTORS: 'objective', RESERVE: 'actions'}


class CensoredSwitchboard(ExternalProcess):
    """A probe can be silent, and early and current reports can describe different states."""

    lots, length = 6, 21
    horizon, baseline, ceiling = lots*length + 1, .228, .978
    rates = (.99948, .00021, .00021, .00010)
    scale, offset, modulus = 23, 9, 127
    QUIET, START, EARLY, LATE, COMMIT, PACKET, REQUEST = 0, 2, 4, 7, 11, 16, 19

    def initialize(self):
        self.signs = tuple(self.rng.getrandbits(1) for _ in range(self.lots))
        self.flips = tuple(self.rng.random() for _ in range(self.lots))
        self.delivery = tuple(tuple(self.rng.random() < .82 for _ in range(5)) for _ in range(self.lots))
        self.offsets = tuple(self.rng.randrange(2) for _ in range(self.lots))
        self.commits = tuple(self.rng.randint(18, 20) for _ in range(self.lots))
        self.credits = tuple(self.rng.uniform(.975, 1.) for _ in range(self.lots))
        self.pending, self.asked, self.credit = set(), False, 0.

    def windows(self, lot):
        return tuple(phase + self.offsets[lot] for phase in (2, 5, 8, 11, 14))

    def observe(self, regime, active):
        lot, phase = divmod(self.age, self.length)
        edited = regime == 'observation' and active
        reading = self.QUIET
        if lot < self.lots:
            times = self.windows(lot)
            if phase == 0:
                reading = self.START
            elif self.age in self.pending:
                reading = self.PACKET
            elif phase == self.commits[lot]:
                reading = self.COMMIT
            elif phase in times:
                reading = self.REQUEST if edited else self.EARLY if phase in times[:2] else self.LATE
        return self.coded(reading, regime, active)

    def update(self, command, regime, active):
        lot, phase = divmod(self.age, self.length)
        revised = regime == 'dynamics' and active
        state = self.signs[lot] ^ (phase >= 7 and self.flips[lot] < (.68 if revised else .43))
        if phase == 0:
            self.asked = False
        times = self.windows(lot)
        if command == SECURE and phase in times:
            index = times.index(phase)
            self.asked |= index >= 2
            if (state ^ revised) and self.delivery[lot][index]:
                self.pending.add(self.age + 1 + int(regime == 'observation' and active))
        if phase == self.commits[lot] and self.asked:
            desired = DRIVE[state ^ (regime == 'objective' and active)]
            if command == desired:
                self.credit += self.credits[lot]
        self.fault(command)

    def quality(self, _regime, _active):
        return self.credit/self.lots


def wrap(angle):
    return (angle + pi) % tau - pi


def rotor_step(phase, speed, command, revised, shocks=(0., 0.)):
    forces = {KEEP: (0., 0.), FAST: (.18, -.08), SECURE: (-.14, .12), REVERSE: (.13, .15)}
    offset = phase[1] - phase[0]
    link = (-.045 if revised else .036) * sin(offset) + .014*sin(2*offset)
    drag = (.62, .50) if revised else (.54, .68)
    torque = forces[command]
    speed = tuple(max(-.44, min(.44, decay*incoming + force*(.80 + .17*cos(angle)) + transfer + shock))
                  for decay, incoming, force, angle, transfer, shock in
                  zip(drag, speed, torque, phase, (link, -link), shocks, strict=True))
    return tuple((angle + velocity) % tau for angle, velocity in zip(phase, speed, strict=True)), speed


class CoupledRotors(ExternalProcess):
    """Spread actuation across two noisy interacting rotary degrees of freedom."""

    horizon, warmup, baseline, ceiling = 129, 26, .239, .989
    rates = (.99951, .00019, .00019, .00011)
    scale, offset, modulus = 31, 17, 4099
    bins, target = 52, pi/3

    def initialize(self):
        self.phase = tuple(self.rng.uniform(0., tau) for _ in range(2))
        self.speed = tuple(self.rng.uniform(-.12, .12) for _ in range(2))
        self.previous_second = self.phase[1]
        self.shocks = tuple(tuple(self.rng.uniform(-.025, .025) for _ in range(2)) for _ in range(self.horizon))
        self.loss, self.windows, self.powered = 0., 0, False

    def observe(self, regime, active):
        second = self.previous_second if regime == 'observation' and active else self.phase[1]
        first, second = (round(value*self.bins/tau) % self.bins for value in (self.phase[0], second))
        return self.coded(first*self.bins + second, regime, active)

    def update(self, command, regime, active):
        self.previous_second = self.phase[1]
        self.phase, self.speed = rotor_step(self.phase, self.speed, command, regime == 'dynamics' and active,
                                          self.shocks[self.age])
        self.powered |= command != KEEP
        if self.age >= self.warmup:
            self.windows += 1
            self.loss += 1. - cos(self.phase[0] - self.phase[1] - self.target)
        self.fault(command)

    def quality(self, regime, active):
        loss = self.loss/self.windows
        if regime == 'objective' and active:
            loss = 2. - loss
        return max(0., 1. - .74*loss) if self.powered else 0.


class ModularReserve(ExternalProcess):
    """Collect irrevocable deliveries and meet two exact balances with interleaved top-ups."""

    horizon, baseline, ceiling = 121, .233, .983
    rates = (.99949, .00018, .00022, .00011)
    scale, offset, modulus = 19, 21, 1031
    lots, first_modulus, second_modulus = 16, 5, 7
    OPEN_A, OPEN_B, RESERVE_A, RESERVE_B = 1, 2, 3, 4

    def initialize(self):
        self.first, self.second = self.rng.randrange(self.first_modulus), self.rng.randrange(self.second_modulus)
        self.deliveries = {2 + 5*index + self.rng.randrange(2): (self.rng.randrange(2), self.rng.randint(1, 3),
                                                             self.rng.uniform(.974, 1.))
                           for index in range(self.lots)}
        allocation = [self.RESERVE_A]*7 + [self.RESERVE_B]*9
        self.rng.shuffle(allocation)
        self.reserve = {88 + 2*index: kind for index, kind in enumerate(allocation)}
        self.count, self.credit = 0, 0.

    @staticmethod
    def goal(revised):
        return (3, 5) if revised else (1, 2)

    @staticmethod
    def link(revised):
        return 2 if revised else 1

    def public(self):
        if self.age in self.deliveries:
            kind, grade, _ = self.deliveries[self.age]
            return self.OPEN_A + kind, grade
        return self.reserve.get(self.age, 0), 0

    def observe(self, regime, active):
        category, grade = self.public()
        if regime == 'observation' and active:
            grade = int(grade > 0)
        balance = self.first*self.second_modulus + self.second
        return self.coded(20*balance + 4*category + grade, regime, active)

    def update(self, command, regime, active):
        revised = regime == 'dynamics' and active
        if self.age in self.deliveries:
            kind, grade, credit = self.deliveries[self.age]
            if command == DRIVE[kind]:
                self.first = (self.first + grade + kind) % self.first_modulus
                self.second = (self.second + 2*grade + self.link(revised)*kind) % self.second_modulus
                self.count += 1
                self.credit += credit
        elif self.reserve.get(self.age) == self.RESERVE_A and command == SECURE:
            self.first = (self.first + 1) % self.first_modulus
            self.second = (self.second + self.link(revised)) % self.second_modulus
        elif self.reserve.get(self.age) == self.RESERVE_B and command == REVERSE:
            self.second = (self.second + 1) % self.second_modulus
        self.fault(command)

    def quality(self, regime, active):
        matched = (self.first, self.second) == self.goal(regime == 'objective' and active)
        return self.credit/self.lots if self.count >= 12 and matched else 0.


TASKS = {SWITCHBOARD: CensoredSwitchboard, ROTORS: CoupledRotors, RESERVE: ModularReserve,
         REFUSAL: CensoredSwitchboard}


class Witness:
    """A known-law controller reads the same public words as the learner."""

    fallback, guards, table = FALLBACK, {}, {}

    def __init__(self, task, law=None, diagnostic=()):
        self.task, self.law, self.diagnostic = task, law, diagnostic
        self.representation = self

    @property
    def revised(self):
        return self.law in ('dynamics', 'aliased', 'misdirected')

    def decode(self, reading):
        if self.law != 'observation':
            return reading
        task = self.task
        return (reading - task.offset)*pow(task.scale, -1, task.modulus) % task.modulus

    def native(self, command):
        if self.law == 'actions' and command in DRIVE:
            return DRIVE[command == SECURE]
        return command

    def start(self, observation):
        return 0, self.decode(observation), None, False, KEEP

    def advance(self, state, action, observation):
        age, prior, _, detected, _ = state
        age += 1
        reading = self.decode(observation)
        if self.task is CensoredSwitchboard:
            phase = age % self.task.length
            if phase == 0:
                detected = False
            detected |= phase >= 9 and reading == self.task.PACKET
        return age, reading, prior, detected, self.native(action)

    def rotors(self, reading, previous, last):
        task = self.task
        scale = tau/task.bins
        phase = tuple(value*scale for value in divmod(reading, task.bins))
        before = phase if previous is None else tuple(value*scale for value in divmod(previous, task.bins))
        speed = tuple(wrap(current - earlier) for current, earlier in zip(phase, before, strict=True))
        if self.law == 'observation':
            phase = phase[0], (phase[1] + speed[1]) % tau
        target = task.target + pi*(self.law == 'objective')
        commands = task.actions
        if self.law in ('aliased', 'misdirected') and last == REVERSE:
            commands = tuple(command for command in commands if command != REVERSE)

        def cost(command):
            following, velocity = rotor_step(phase, speed, command, self.revised)
            difference = following[0] - following[1] + .45*(velocity[0] - velocity[1])
            return 1. - cos(difference - target) + .08*(velocity[0] - velocity[1])**2

        return min(commands, key=cost)

    def reserves(self, reading):
        task = self.task
        balance, offer = divmod(reading, 20)
        category = offer//4
        if category in (task.OPEN_A, task.OPEN_B):
            return DRIVE[category - task.OPEN_A]
        first, second = divmod(balance, task.second_modulus)
        target_first, target_second = task.goal(self.law == 'objective')
        needed_first = (target_first - first) % task.first_modulus
        needed_second = (target_second - second - task.link(self.revised)*needed_first) % task.second_modulus
        if category == task.RESERVE_A and needed_first:
            return SECURE
        if category == task.RESERVE_B and needed_second:
            return REVERSE
        return KEEP

    def action(self, state, _remaining, abort=False):
        if abort:
            return FALLBACK
        age, reading, previous, detected, last = state
        if self.diagnostic:
            return REVERSE if age in self.diagnostic else KEEP
        if self.law is None:
            return KEEP
        command = KEEP
        if self.task is CensoredSwitchboard:
            if reading in (self.task.EARLY, self.task.LATE, self.task.REQUEST):
                command = SECURE
            elif reading == self.task.COMMIT:
                command = DRIVE[detected ^ self.revised ^ (self.law == 'objective')]
        elif self.task is CoupledRotors:
            command = self.rotors(reading, previous, last)
        else:
            command = self.reserves(reading)
        return self.native(command)

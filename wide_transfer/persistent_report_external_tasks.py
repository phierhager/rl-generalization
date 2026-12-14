"""New dependent telemetry, wrapped-angle dynamics, and parity wiring."""

from functools import lru_cache
from math import cos, pi, sin, tau

from wide_transfer.lease_retention_tasks import DRIVE
from wide_transfer.panel import FALLBACK
from wide_transfer.scope_monitor_tasks import FAST, KEEP, REVERSE, SECURE
from wide_transfer.structured_history_external_tasks import ExternalProcess


TELEMETRY, PHASE, PARITY, REFUSAL = (
    'dependent_buffered_telemetry', 'stochastic_circular_phase_control',
    'irreversible_parity_wiring', 'persistent_report_unprotected',
)
NOMINATIONS = {TELEMETRY: 'actions', PHASE: 'objective', PARITY: 'dynamics'}
COMMANDS = KEEP, FAST, SECURE, REVERSE


class BufferedTelemetry(ExternalProcess):
    """Infer a hidden condition from delayed messages that can share an error."""

    lots, period, commit = 5, 27, 24
    horizon, baseline, ceiling = lots*period + 1, .234, .984
    rates = (.99950, .00020, .00020, .00010)
    scale, offset, modulus = 17, 19, 149
    IDLE, CALIBRATE, POLL, COMMIT = 2, 7, 13, 17
    MARKER, MESSAGE = 25, 41
    windows = (3, 6, 9, 12, 15, 18, 21)

    def initialize(self):
        self.flags = tuple((self.rng.getrandbits(1), self.rng.getrandbits(1)) for _ in range(self.lots))
        self.delays = tuple(tuple(self.rng.randint(1, 2) for _ in self.windows) for _ in range(self.lots))
        self.noise = tuple(tuple(self.rng.random() < .115 for _ in self.windows) for _ in range(self.lots))
        self.payoffs = tuple(self.rng.uniform(.978, 1.) for _ in range(self.lots))
        self.pending, self.queried, self.correct, self.total = {}, 0, 0, 0.

    def observe(self, regime, active):
        _, stage = divmod(self.age, self.period)
        if self.age in self.pending:
            reading = self.pending[self.age]
        elif stage == 0:
            reading = self.CALIBRATE
        elif stage in self.windows:
            reading = self.POLL
        elif stage == self.commit:
            reading = self.COMMIT
        else:
            reading = self.IDLE
        return self.coded(reading, regime, active)

    @staticmethod
    def basis(index, revised):
        if revised:
            return min(index, 4)
        return max(index, 2)

    def update(self, command, regime, active):
        lot, stage = divmod(self.age, self.period)
        state, reverse = self.flags[lot]
        revised = regime == 'dynamics' and active
        if stage == 0 and command == SECURE:
            self.pending[self.age + 2] = self.MARKER + reverse
        if stage in self.windows and command == SECURE:
            index = self.windows.index(stage)
            copied = self.basis(index, revised)
            reading = state ^ reverse ^ self.noise[lot][copied] ^ revised
            self.pending[self.age + self.delays[lot][index]] = self.MESSAGE + reading
            self.queried += 1
        if stage == self.commit and self.queried:
            desired = DRIVE[state ^ (regime == 'objective' and active)]
            if command == desired:
                self.correct += 1
                self.total += self.payoffs[lot]
        if stage == self.period - 1:
            self.queried = 0
        self.fault(command)

    def quality(self, _regime, _active):
        return self.total/self.lots if self.correct >= self.lots - 1 else 0.


def wrapped(angle):
    return (angle + pi) % tau - pi


def phase_step(position, velocity, command, revised, shock=0.):
    push = {KEEP: 0., FAST: .068, SECURE: .24, REVERSE: -.24}[command]
    drag = .52 if revised else .67
    drift = .047*sin(2.*position) + (.033*sin(3.*position) if revised else 0.)
    velocity = max(-.46, min(.46, drag*velocity + push + drift + shock))
    return (position + velocity) % tau, velocity


class CircularPhaseControl(ExternalProcess):
    """Synchronize an inertial phase on a circle with a noisy moving target."""

    horizon, settled, baseline, ceiling = 127, 29, .238, .988
    rates = (.99950, .00019, .00021, .00010)
    scale, offset, modulus = 43, 31, 4099
    bins = 56

    def initialize(self):
        self.position, self.velocity = self.rng.uniform(0., tau), self.rng.uniform(-.13, .13)
        self.shocks = tuple(self.rng.uniform(-.030, .030) for _ in range(self.horizon))
        self.targets = []
        target, speed = self.rng.uniform(0., tau), self.rng.choice((.095, -.095))
        for _ in range(self.horizon):
            if self.rng.random() < .15:
                speed = -speed
            target = (target + speed + self.rng.uniform(-.026, .026)) % tau
            self.targets.append(target)
        self.loss, self.reversed_loss, self.moved = 0., 0., False

    def observe(self, regime, active):
        position = round(self.position*self.bins/tau) % self.bins
        target = round(self.targets[self.age]*self.bins/tau) % self.bins
        return self.coded(position*self.bins + target, regime, active)

    def update(self, command, regime, active):
        self.position, self.velocity = phase_step(self.position, self.velocity, command,
                                                  regime == 'dynamics' and active, self.shocks[self.age])
        if self.age >= self.settled:
            cosine = cos(self.position - self.targets[self.age])
            self.loss += 1. - cosine
            self.reversed_loss += 1. + cosine
        self.moved |= command != KEEP
        self.fault(command)

    def quality(self, regime, active):
        loss = self.reversed_loss if regime == 'objective' and active else self.loss
        return max(0., 1. - .84*loss/(self.horizon - 1 - self.settled)) if self.moved else 0.


def equations(catalog, law):
    revised = list(catalog)
    if law == 'dynamics':
        mask, target = revised[0]
        other_mask, other_target = revised[1]
        revised[0] = mask ^ other_mask, target ^ other_target ^ 1
    if law == 'objective':
        return tuple((mask, target ^ 1) for mask, target in revised)
    return tuple(revised)


def correct_wiring(assignment, requirements):
    return all(((assignment & mask).bit_count() & 1) == wanted for mask, wanted in requirements)


@lru_cache(maxsize=1024)
def wiring_solution(catalog, law):
    requirements = equations(catalog, law)
    return next(assignment for assignment in range(1 << len(catalog)) if correct_wiring(assignment, requirements))


class ParityWiring(ExternalProcess):
    """Install irreversible bits that must satisfy a fresh system of parity constraints."""

    items, horizon, baseline, ceiling = 8, 105, .236, .986
    rates = (.99947, .00020, .00021, .00012)
    scale, offset, modulus = 79, 17, 100003
    PREVIEW, REQUEST, IDLE = 43, 9000, 9021

    def initialize(self):
        rows = [1 << bit for bit in range(self.items)]
        for _ in range(4*self.items):
            first, second = self.rng.sample(range(self.items), 2)
            rows[first] ^= rows[second]
        self.catalog = tuple((mask, self.rng.getrandbits(1)) for mask in rows)
        self.previews = {4 + 4*index: index for index in range(self.items)}
        order = list(range(self.items))
        self.rng.shuffle(order)
        self.requests = {39 + 7*tick + self.rng.randrange(2): index for tick, index in enumerate(order)}
        self.assigned = {}
        self.payoff = self.rng.uniform(.979, 1.)

    def observe(self, regime, active):
        if self.age in self.previews:
            label = self.previews[self.age]
            mask, bit = self.catalog[label]
            reading = self.PREVIEW + 2*((label << self.items) + mask) + bit
        elif self.age in self.requests:
            reading = self.REQUEST + self.requests[self.age]
        else:
            reading = self.IDLE
        return self.coded(reading, regime, active)

    def update(self, command, regime, active):
        if self.age in self.requests and command in DRIVE:
            self.assigned[self.requests[self.age]] = DRIVE.index(command)
        self.fault(command)

    def quality(self, regime, active):
        if len(self.assigned) != self.items:
            return 0.
        assignment = sum(bit << label for label, bit in self.assigned.items())
        return self.payoff if correct_wiring(assignment, equations(self.catalog, regime if active else None)) else 0.


TASKS = {TELEMETRY: BufferedTelemetry, PHASE: CircularPhaseControl, PARITY: ParityWiring, REFUSAL: BufferedTelemetry}


class Witness:
    """Use only the presented sensor words under the independently supplied law."""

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
        return (reading - self.task.offset) * pow(self.task.scale, -1, self.task.modulus) % self.task.modulus

    def native(self, command):
        return DRIVE[command == SECURE] if self.law == 'actions' and command in DRIVE else command

    def start(self, observation):
        return 0, self.decode(observation), None, (), (), None, KEEP

    def advance(self, state, action, observation):
        age, previous, polarity, packets, catalog, _, _ = state
        age += 1
        reading = self.decode(observation)
        if self.task is BufferedTelemetry:
            if age % self.task.period == 0:
                polarity, packets = None, ()
            if 0 <= reading - self.task.MARKER < 2:
                polarity = reading - self.task.MARKER
            if 0 <= reading - self.task.MESSAGE < 2:
                packets = (*packets, reading - self.task.MESSAGE)
        if self.task is ParityWiring and self.task.PREVIEW <= reading < self.task.REQUEST:
            code, target = divmod(reading - self.task.PREVIEW, 2)
            _, mask = divmod(code, 1 << self.task.items)
            catalog = (*catalog, (mask, target))
        return age, reading, polarity, packets, catalog, previous, self.native(action)

    def phase_action(self, reading, previous):
        phase, goal = divmod(reading, self.task.bins)
        phase, goal = (value*tau/self.task.bins for value in (phase, goal))
        velocity = 0. if previous is None else wrapped(phase - (previous//self.task.bins)*tau/self.task.bins)
        goal = goal + (pi if self.law == 'objective' else 0.)

        def cost(command):
            predicted, speed = phase_step(phase, velocity, command, self.revised)
            return (1. - cos(predicted + .40*speed - goal)) + .068*speed*speed

        return min(COMMANDS, key=cost)

    def action(self, state, _remaining, abort=False):
        if abort:
            return FALLBACK
        age, reading, polarity, packets, catalog, previous, last = state
        if self.diagnostic:
            return REVERSE if age in self.diagnostic else KEEP
        if self.law is None:
            return KEEP
        command = KEEP
        if self.task is BufferedTelemetry:
            if reading in (self.task.POLL, self.task.CALIBRATE):
                command = SECURE
            elif reading == self.task.COMMIT and polarity is not None and len(packets) == len(self.task.windows):
                independent = packets[:5] if self.revised else packets[2:]
                predicted = int(2*sum(independent) > len(independent)) ^ polarity ^ self.revised
                command = DRIVE[predicted ^ (self.law == 'objective')]
        elif self.task is CircularPhaseControl:
            command = self.phase_action(reading, previous)
        elif len(catalog) == self.task.items and self.task.REQUEST <= reading < self.task.REQUEST + self.task.items:
            law = 'dynamics' if self.revised else self.law
            bit = (wiring_solution(catalog, law) >> (reading - self.task.REQUEST)) & 1
            command = DRIVE[bit]
        if self.law in ('aliased', 'misdirected') and age >= 18 and command == last == REVERSE:
            command = KEEP
        return self.native(command)

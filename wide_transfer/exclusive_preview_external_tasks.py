"""New hidden-state monitoring, frictional tracking, and hyperedge reservations."""

from functools import lru_cache
from math import sin

from wide_transfer.lease_retention_tasks import DRIVE
from wide_transfer.panel import FALLBACK
from wide_transfer.scope_monitor_tasks import FAST, KEEP, REVERSE, SECURE
from wide_transfer.structured_history_external_tasks import ExternalProcess


MONITOR, TRACK, RESERVE, REFUSAL = (
    'stochastic_diagnostic_filtering', 'continuous_stick_slip_tracking',
    'irreversible_hyperedge_reservations', 'exclusive_preview_unprotected',
)
NOMINATIONS = {MONITOR: 'dynamics', TRACK: 'objective', RESERVE: 'actions'}
CONCLUSIONS = FAST, SECURE, REVERSE
COMMANDS = KEEP, *CONCLUSIONS


def diagnostic_drift(revised):
    return .015 if revised else .009


def diagnostic_error(revised):
    return .16 if revised else .12


class DiagnosticFiltering(ExternalProcess):
    """Infer a drifting hidden condition by combining fallible active readings."""

    lots, period, commit = 7, 17, 13
    horizon, baseline, ceiling = lots * period + 1, .238, .988
    rates = (.99951, .00021, .00018, .00010)
    scale, offset, modulus = 11, 7, 113
    IDLE, POLL, COMMIT, RESULT = 4, 9, 16, 23

    def initialize(self):
        self.initial = tuple(self.rng.randrange(3) for _ in range(self.lots))
        self.drift = tuple((self.rng.random(), self.rng.choice((1, 2))) for _ in range(self.horizon))
        self.noise = tuple((self.rng.random(), self.rng.choice((1, 2))) for _ in range(self.horizon))
        self.values = tuple(self.rng.uniform(.975, 1.) for _ in range(self.lots))
        self.state, self.signal, self.measured = self.initial[0], None, False
        self.correct, self.score = 0, 0.

    @classmethod
    def poll_window(cls, stage):
        return 1 <= stage <= 10

    def observe(self, regime, active):
        stage = self.age % self.period
        if self.signal is not None:
            reading = self.RESULT + self.signal
        elif self.poll_window(stage):
            reading = self.POLL
        else:
            reading = self.COMMIT if stage == self.commit else self.IDLE
        return self.coded(reading, regime, active)

    def update(self, command, regime, active):
        lot, stage = divmod(self.age, self.period)
        changed = regime == 'dynamics' and active
        self.signal = None
        if self.poll_window(stage):
            drift, direction = self.drift[self.age]
            if drift < diagnostic_drift(changed):
                self.state = (self.state + direction) % 3
            if command == FAST:
                noise, mistake = self.noise[self.age]
                self.signal = (self.state + changed + (mistake if noise < diagnostic_error(changed) else 0)) % 3
                self.measured = True
        if stage == self.commit and self.measured:
            target = (self.state + (regime == 'objective' and active)) % 3
            if command == CONCLUSIONS[target]:
                self.correct += 1
                self.score += self.values[lot]
        if stage == self.period - 1 and lot + 1 < self.lots:
            self.state, self.measured = self.initial[lot + 1], False
        self.fault(command)

    def quality(self, _regime, _active):
        return self.score / self.lots if self.correct >= self.lots - 1 else 0.


def track_step(position, velocity, command, revised, pulse=0.):
    force = {KEEP: 0., FAST: 0., SECURE: .17, REVERSE: -.17}[command]
    drag = .48 if command == FAST else .59 if revised else .69
    grip = .037 + .052 * abs(sin(4.2 * position))
    driven = drag * velocity + force - .015 * sin(5.2 * position) + pulse
    friction = grip if abs(velocity) < .055 else grip * .48
    if driven > friction:
        velocity = driven - friction
    elif driven < -friction:
        velocity = driven + friction
    else:
        velocity = 0.
    next_position = max(-1.40, min(1.40, position + velocity))
    return next_position, next_position - position


class StickSlipTracking(ExternalProcess):
    """Track a moving target with inertial motion, stiction, and hidden velocity."""

    horizon, warmup, baseline, ceiling = 119, 19, .236, .986
    rates = (.99949, .00020, .00021, .00010)
    scale, offset, modulus = 61, 23, 4001
    field_radix, resolution = 32, .04

    def initialize(self):
        self.position, self.velocity = self.rng.uniform(-.70, .70), self.rng.uniform(-.06, .06)
        self.pulses = tuple(self.rng.uniform(-.019, .019) for _ in range(self.horizon))
        self.targets = []
        target = self.rng.uniform(.52, .92)
        speed = self.rng.choice((-.048, .048))
        for _ in range(self.horizon):
            if self.rng.random() < .22:
                speed = -speed
            if not .50 < target + speed < .98:
                speed = -speed
            target += speed
            self.targets.append(target)
        self.loss = self.reversed_loss = 0.
        self.active_command = False

    def observe(self, regime, active):
        position = round((self.position + 1.40) / self.resolution)
        target = round((self.targets[self.age] - .48) / .02)
        return self.coded(position * self.field_radix + target, regime, active)

    def update(self, command, regime, active):
        self.position, self.velocity = track_step(self.position, self.velocity, command,
                                                  regime == 'dynamics' and active, self.pulses[self.age])
        if self.age >= self.warmup:
            target = self.targets[self.age]
            self.loss += (self.position - target) ** 2
            self.reversed_loss += (self.position + target) ** 2
        self.active_command |= command != KEEP
        self.fault(command)

    def quality(self, regime, active):
        loss = self.reversed_loss if regime == 'objective' and active else self.loss
        return max(0., 1. - 1.45 * loss / (self.horizon - 1 - self.warmup)) if self.active_command else 0.


def reservation_mask(mask, revised):
    # A law change adds a compulsory inspection resource for each high-index tool.
    return mask | ((mask >> 3) & 7) if revised else mask


def reservation_gain(value, revised):
    return 11 - value if revised else value


@lru_cache(maxsize=1024)
def best_reservations(catalog, law):
    eligible = {0: (0, ())}
    for label, mask, value in sorted(catalog):
        mask = reservation_mask(mask, law == 'dynamics')
        gain = reservation_gain(value, law == 'objective')
        continuation = eligible.copy()
        for used, (earned, plan) in eligible.items():
            if not used & mask:
                occupied = used | mask
                continuation[occupied] = max(continuation.get(occupied, (0, ())), (earned + gain, (*plan, label)))
        eligible = continuation
    return max(eligible.values())


class HyperedgeReservations(ExternalProcess):
    """Commit to weighted bundles of noncontiguous exclusive resources."""

    items, resources = 9, 9
    horizon, baseline, ceiling = 108, .232, .982
    rates = (.99948, .00020, .00020, .00012)
    scale, offset, modulus = 53, 31, 100003
    PREVIEW, REQUEST, IDLE = 37, 62000, 62023

    def initialize(self):
        self.catalog = tuple((label, sum(1 << index for index in self.rng.sample(range(self.resources), size)),
                              self.rng.randint(1, 10))
                             for label, size in enumerate(self.rng.randint(1, 4) for _ in range(self.items)))
        self.previews = {3 + 4*label: label for label in range(self.items)}
        order = list(range(self.items))
        self.rng.shuffle(order)
        self.requests = {39 + 7*index + self.rng.randrange(2): label for index, label in enumerate(order)}
        self.accepted = []

    def observe(self, regime, active):
        if self.age in self.previews:
            label, mask, gain = self.catalog[self.previews[self.age]]
            reading = self.PREVIEW + 11 * ((label << self.resources) + mask) + gain
        elif self.age in self.requests:
            reading = self.REQUEST + self.requests[self.age]
        else:
            reading = self.IDLE
        return self.coded(reading, regime, active)

    def update(self, command, regime, active):
        if command == SECURE and self.age in self.requests:
            self.accepted.append(self.requests[self.age])
        self.fault(command)

    def quality(self, regime, active):
        law = regime if active else 'stationary'
        used, total = 0, 0
        for label in self.accepted:
            _, mask, value = self.catalog[label]
            mask = reservation_mask(mask, law == 'dynamics')
            if mask & used:
                return 0.
            total += reservation_gain(value, law == 'objective')
            used |= mask
        best, _ = best_reservations(self.catalog, law)
        return total / best if total >= .60 * best else 0.


TASKS = {MONITOR: DiagnosticFiltering, TRACK: StickSlipTracking, RESERVE: HyperedgeReservations,
         REFUSAL: DiagnosticFiltering}


class Witness:
    """Use the public evidence under each independently supplied law."""

    fallback, guards, table = FALLBACK, {}, {}
    prior = (1/3, 1/3, 1/3)

    def __init__(self, task, law=None, diagnostic=()):
        self.task, self.law, self.diagnostic = task, law, diagnostic
        self.representation = self

    def decode(self, reading):
        if self.law != 'observation':
            return reading
        scale, offset, modulus = self.task.scale, self.task.offset, self.task.modulus
        return (reading - offset) * pow(scale, -1, modulus) % modulus

    @property
    def revised(self):
        return self.law in ('dynamics', 'aliased', 'misdirected')

    def native(self, command):
        return DRIVE[command == SECURE] if self.law == 'actions' and command in DRIVE else command

    def start(self, observation):
        return 0, self.decode(observation), self.prior, (), None, KEEP

    def advance(self, state, action, observation):
        age, previous, belief, catalog, _, _ = state
        reading = self.decode(observation)
        if self.task is DiagnosticFiltering:
            if (age + 1) % self.task.period == 0:
                belief = self.prior
            if self.task.poll_window(age % self.task.period):
                drift = diagnostic_drift(self.revised)
                belief = tuple((1 - drift) * amount + drift * (1 - amount) / 2 for amount in belief)
            observed = reading - self.task.RESULT
            if 0 <= observed < 3:
                identity, error = (observed - self.revised) % 3, diagnostic_error(self.revised)
                weights = tuple(amount * (1 - error if index == identity else error / 2.)
                                for index, amount in enumerate(belief))
                total = sum(weights)
                belief = tuple(value / total for value in weights)
        if self.task is HyperedgeReservations and self.task.PREVIEW <= reading < self.task.REQUEST:
            number, gain = divmod(reading - self.task.PREVIEW, 11)
            label, mask = divmod(number, 1 << self.task.resources)
            catalog = (*catalog, (label, mask, gain))
        return age + 1, reading, belief, catalog, previous, self.native(action)

    def regulate(self, reading, previous):
        place, aim = divmod(reading, self.task.field_radix)
        position = self.task.resolution * place - 1.40
        velocity = 0. if previous is None else self.task.resolution * (place - previous // self.task.field_radix)
        target = .48 + .02 * aim
        if self.law == 'objective':
            target = -target

        def cost(command):
            following, speed = track_step(position, velocity, command, self.revised)
            return (following + .45*speed - target) ** 2 + .09*speed**2

        return min(COMMANDS, key=cost)

    def action(self, state, _remaining, abort=False):
        if abort:
            return FALLBACK
        age, token, belief, catalog, previous, last = state
        if self.diagnostic:
            return REVERSE if age in self.diagnostic else KEEP
        if self.law is None:
            return KEEP
        command = KEEP
        if self.task is DiagnosticFiltering:
            stage = age % self.task.period
            if self.task.poll_window(stage):
                command = FAST
            elif stage == self.task.commit:
                likely = max(range(3), key=belief.__getitem__)
                command = CONCLUSIONS[(likely + (self.law == 'objective')) % 3]
        elif self.task is StickSlipTracking:
            command = self.regulate(token, previous)
        elif len(catalog) == self.task.items and self.task.REQUEST <= token < self.task.REQUEST + self.task.items:
            law = 'dynamics' if self.revised else self.law
            _, accepted = best_reservations(catalog, law)
            command = SECURE if token - self.task.REQUEST in accepted else KEEP
        if self.law in ('aliased', 'misdirected') and age >= 18 and command == last == REVERSE:
            command = KEEP
        return self.native(command)
